#!/usr/bin/env python3
"""Compare current-board and history Conv8+BN models on the same sampled games."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from paper_policy_models import build_paper_model
from train_policy_network import compile_model, enable_memory_growth, set_reproducible_seed
from training_runtime import TrainingRuntime, atomic_text, check_training_identity

# train_policy_network adds the preprocessing and policy tools to sys.path.
from pipeline_common import SPLIT_NAMES, load_manifest
from policy_accuracy import equivalent_policy_mask
from policy_data import calc_legal_batch, legal_bitboard_to_mask, valid_policy_mask
from policy_history_data import HISTORY_STAGE, history_dtype, history_features
from wthor_dataset import file_sha256


def as_dataset(rows, history_plies, batch_size, *, shuffle_seed=None, initial_epoch=0):
    epoch = initial_epoch

    def generate():
        nonlocal epoch
        indices = None
        if shuffle_seed is not None:
            indices = np.random.default_rng(shuffle_seed + epoch).permutation(len(rows))
        epoch += 1
        for start in range(0, len(rows), batch_size):
            section = slice(start, start + batch_size)
            batch = rows[section] if indices is None else rows[indices[section]]
            yield history_features(batch, history_plies), batch["policy"].astype(np.int64)

    signature = (tf.TensorSpec((None, 128 * (history_plies + 1)), tf.float32), tf.TensorSpec((None,), tf.int64))
    data = tf.data.Dataset.from_generator(generate, output_signature=signature)
    count = (len(rows) + batch_size - 1) // batch_size
    return data.apply(tf.data.experimental.assert_cardinality(count)).prefetch(2)


def evaluate(model, rows, history_plies, batch_size):
    hits, exact_hits, nll = 0, 0, 0.0
    started = last_log = time.monotonic()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        player, opponent = batch["boards"][:, 0].T
        labels = batch["policy"].astype(np.int64)
        legal = calc_legal_batch(player, opponent)
        valid, _, _ = valid_policy_mask(labels, legal)
        if not np.all(valid):
            raise ValueError(f"invalid test target starting at sample {start:,}")
        predictions = model(history_features(batch, history_plies), training=False).numpy().astype(np.float64)
        predictions = np.where(legal_bitboard_to_mask(legal), predictions, 0.0)
        totals = predictions.sum(axis=1)
        if not np.all(np.isfinite(totals) & (totals > 0)):
            raise ValueError(f"nonfinite or empty policy starting at sample {start:,}")
        selected = predictions.argmax(axis=1)
        indices = np.arange(len(batch))
        allowed = equivalent_policy_mask(player, opponent, labels)
        hits += int(np.count_nonzero(allowed[indices, selected]))
        exact_hits += int(np.count_nonzero(selected == labels))
        probability = predictions[indices, labels] / totals
        nll += float(-np.log(np.maximum(probability, np.finfo(np.float64).tiny)).sum())
        done, now = start + len(batch), time.monotonic()
        if done == len(rows) or now - last_log >= 10:
            elapsed = now - started
            print(f"[test] {done:,}/{len(rows):,} | elapsed {elapsed:.1f}s | "
                  f"ETA {elapsed * (len(rows) - done) / done:.1f}s", flush=True)
            last_log = now
    return {
        "positions": len(rows), "symmetric_top1_hits": hits, "symmetric_top1": hits / len(rows),
        "exact_top1_hits": exact_hits, "exact_top1": exact_hits / len(rows), "legal_nll": nll / len(rows),
    }


def train_and_test(args, splits, history_plies):
    run_dir = args.output_dir / f"history_{history_plies}"
    run_dir.mkdir(exist_ok=True)
    result_path = run_dir / "result.json"
    model_path = run_dir / "model.h5"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["model_sha256"] != file_sha256(model_path):
            raise ValueError(f"completed model checksum mismatch: {model_path}")
        print(f"[history {history_plies}] reusing completed training and test", flush=True)
        return result

    print(f"[history {history_plies}] training Conv8+BN on {len(splits['train']):,} rows", flush=True)
    tf.keras.backend.clear_session()
    set_reproducible_seed(args.seed)
    model = build_paper_model("conv8_bn", f"conv8_bn_history_{history_plies}", 0.0, history_plies=history_plies)
    compile_model(model, args.learning_rate, args.steps_per_execution)
    steps = (len(splits["train"]) + args.batch_size - 1) // args.batch_size
    runtime = TrainingRuntime(model, run_dir, args.epochs, steps, args.progress_interval_sec, checkpoint=True)
    if runtime.initial_epoch < args.epochs:
        train = as_dataset(splits["train"], history_plies, args.batch_size, shuffle_seed=args.seed,
                           initial_epoch=runtime.initial_epoch)
        val = as_dataset(splits["val"], history_plies, args.batch_size)
        save_epoch = tf.keras.callbacks.ModelCheckpoint(
            str(run_dir / "epoch_{epoch:03d}.h5"), save_weights_only=True,
        )
        model.fit(train, validation_data=val, epochs=args.epochs, initial_epoch=runtime.initial_epoch,
                  callbacks=[save_epoch, runtime, tf.keras.callbacks.TerminateOnNaN()], verbose=2)
    if len(runtime.records) != args.epochs or not all(np.isfinite(row["val_loss"]) for row in runtime.records):
        raise ValueError(f"training did not complete with finite validation losses for history {history_plies}")
    selected = min(runtime.records, key=lambda row: (row["val_loss"], row["epoch"]))
    model.load_weights(run_dir / f"epoch_{selected['epoch']:03d}.h5")
    model.save(model_path, include_optimizer=False)
    print(f"[history {history_plies}] testing epoch {selected['epoch']} (minimum validation loss)", flush=True)
    result = {
        "history_plies": history_plies, "channels": 2 * (history_plies + 1), "parameters": model.count_params(),
        "selected_epoch": selected["epoch"], "validation_loss": selected["val_loss"],
        "model_sha256": file_sha256(model_path), "test": evaluate(model, splits["test"], history_plies, args.batch_size),
    }
    atomic_text(result_path, json.dumps(result, indent=2))
    print(f"[history {history_plies}] test top-1 {result['test']['symmetric_top1']:.4%}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--history-plies", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=613)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--steps-per-execution", type=int, default=32)
    parser.add_argument("--precision", choices=("float32", "mixed_float16"), default="mixed_float16")
    parser.add_argument("--progress-interval-sec", type=float, default=15)
    parser.add_argument("--resume-training", action="store_true")
    args = parser.parse_args()
    if min(args.history_plies, args.epochs, args.batch_size, args.steps_per_execution, args.learning_rate) <= 0:
        parser.error("history, epochs, batch size, steps per execution and learning rate must be positive")
    args.dataset_dir = args.dataset_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.encoder_sha256 = file_sha256(Path(__file__).resolve().parents[1] / "00_data_processing" / "policy_history_data.py")
    manifest = load_manifest(args.dataset_dir, HISTORY_STAGE)
    if manifest["history_plies"] != args.history_plies or manifest["encoder_sha256"] != args.encoder_sha256:
        raise ValueError("prepared histories differ from the requested depth or encoder")
    splits = {name: np.load(args.dataset_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in SPLIT_NAMES}
    for name, rows in splits.items():
        if rows.dtype != history_dtype(args.history_plies) or not len(rows) or len(rows) != manifest["splits"][name]["rows"]:
            raise ValueError(f"invalid prepared {name} histories")
    if args.precision == "mixed_float16" and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("mixed_float16 experiment requires a TensorFlow GPU")
    enable_memory_growth()
    tf.keras.mixed_precision.set_global_policy(args.precision)
    check_training_identity(args.output_dir, args.dataset_dir, args)
    results = [train_and_test(args, splits, depth) for depth in (0, args.history_plies)]
    summary = {
        "dataset": manifest, "selection": "minimum val_loss (earliest epoch on ties)",
        "agreement": "current-board symmetry-aware, legal moves only, ascending policy index on ties",
        "models": results,
    }
    atomic_text(args.output_dir / "comparison.json", json.dumps(summary, indent=2))
    print(f"[complete] {args.output_dir / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
