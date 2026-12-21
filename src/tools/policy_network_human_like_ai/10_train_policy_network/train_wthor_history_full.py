#!/usr/bin/env python3
"""Run the historical WTHOR training protocols with five prior placements."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from paper_policy_models import build_paper_model
from train_policy_history import evaluate
from train_policy_network import compile_model, enable_memory_growth, set_reproducible_seed
from training_runtime import TrainingRuntime, atomic_text, check_training_identity

from pipeline_common import load_manifest
from policy_history_data import history_dtype, history_features
from wthor_dataset import file_sha256


preparation = import_module("06_prepare_wthor_history_full")
STAGE, DEPTH = preparation.STAGE, preparation.DEPTH
SET_NAMES = ("common_test", "loss_ge_2")
BATCH_SIZE = 512
SEED = 613
EXECUTION_STEPS = 32


def ordered_batches(rows, batch_size, seed):
    # Match PreparedSplit.batches: first permute 65,536-row blocks, then rows in each block.
    block_size = max(1, 65536 // batch_size) * batch_size
    starts = np.arange(0, len(rows), block_size)
    rng = np.random.default_rng(seed)
    if seed is not None:
        rng.shuffle(starts)
    for start in starts:
        block = rows[start:start + block_size]
        if seed is not None:
            block = block[rng.permutation(len(block))]
        for offset in range(0, len(block), batch_size):
            yield block[offset:offset + batch_size]


def as_dataset(rows, *, shuffle=False, initial_epoch=0):
    epoch = initial_epoch

    def generate():
        nonlocal epoch
        seed = SEED + epoch if shuffle else None
        epoch += 1
        for batch in ordered_batches(rows, BATCH_SIZE, seed):
            yield history_features(batch, DEPTH), batch["policy"].astype(np.int64)

    signature = (tf.TensorSpec((None, 128 * (DEPTH + 1)), tf.float32), tf.TensorSpec((None,), tf.int64))
    dataset = tf.data.Dataset.from_generator(generate, output_signature=signature)
    return dataset.apply(tf.data.experimental.assert_cardinality(steps(rows))).prefetch(2)


def steps(rows):
    return (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE


def write_result(path, result):
    atomic_text(path, json.dumps(result, indent=2, ensure_ascii=False) + "\n")


def evaluate_sets(model_path, depth, splits):
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape[-1] != (depth + 1) * 128:
        raise ValueError(f"model inputs differ from history depth {depth}: {model_path}")
    results = {}
    for name in SET_NAMES:
        print(f"[evaluate {model_path.parent.name}] {name}", flush=True)
        results[name] = evaluate(model, splits[name], depth, BATCH_SIZE)
    return results


def reference_result(key, info, splits, directory):
    path = Path(info["path"])
    result_path = directory / (key + ".json")
    if file_sha256(path) != info["sha256"]:
        raise ValueError(f"reference model checksum changed: {path}")
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["model_sha256"] != info["sha256"]:
            raise ValueError(f"cached reference model checksum changed: {path}")
        return result
    result = dict(input_channels=2, adopted_epoch=10 if key == "old_normal" else 6,
                  model_path=info["path"], model_sha256=info["sha256"], evaluation=evaluate_sets(path, 0, splits))
    write_result(result_path, result)
    return result


class TimedTrainingRuntime(TrainingRuntime):
    def on_epoch_end(self, epoch, logs=None):
        now = time.monotonic()
        super().on_epoch_end(epoch, {**(logs or {}), "epoch_seconds": now - self.epoch_started})


def train_stage(name, directory, splits, epochs, precision, base=None):
    directory.mkdir(exist_ok=True)
    path, result_path = directory / "selected_model.h5", directory / "result.json"
    base_sha256 = file_sha256(base) if base is not None else None
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["model_sha256"] != file_sha256(path) or result["base_model_sha256"] != base_sha256:
            raise ValueError(f"completed training identity changed: {directory}")
        print(f"[{name}] verified completed model and test results", flush=True)
        return result
    train, val = (splits[f"{name}_{split}"] for split in ("train", "val"))
    tf.keras.backend.clear_session()
    set_reproducible_seed(SEED)
    if base is None:
        model = build_paper_model("conv8_bn", "conv8_bn_history_5", 0.0, history_plies=DEPTH)
        rate = 0.001
    else:
        model = tf.keras.models.load_model(base, compile=False)
        if model.input_shape[-1] != 768 or not all(layer.trainable for layer in model.layers):
            raise ValueError("fine-tuning requires the trained 12-channel model with all layers trainable")
        rate = 0.0001
    if precision == "mixed_float16" and not any(layer.dtype_policy.name == precision for layer in model.layers):
        raise ValueError("expected mixed_float16 layers")
    compile_model(model, rate, EXECUTION_STEPS)
    runtime = TimedTrainingRuntime(model, directory, epochs, steps(train), 30, checkpoint=True)
    print(f"[{name}] train {len(train):,}, val {len(val):,}, epochs {runtime.initial_epoch}/{epochs}, "
          f"Adam lr={rate}, inputs={model.input_shape[-1]}", flush=True)
    if runtime.initial_epoch < epochs:
        checkpoint = tf.keras.callbacks.ModelCheckpoint(str(directory / "epoch_{epoch:03d}.h5"), save_weights_only=True)
        model.fit(as_dataset(train, shuffle=True, initial_epoch=runtime.initial_epoch), validation_data=as_dataset(val),
                  epochs=epochs, initial_epoch=runtime.initial_epoch, verbose=2,
                  callbacks=[checkpoint, runtime, tf.keras.callbacks.TerminateOnNaN()])
    if len(runtime.records) != epochs or not all(np.isfinite(row[k]) for row in runtime.records for k in ("loss", "val_loss")):
        raise ValueError(f"{name} did not finish every epoch with finite losses")
    adopted = runtime.records[-1] if base is None else min(runtime.records, key=lambda row: (row["val_loss"], row["epoch"]))
    model.load_weights(directory / f"epoch_{adopted['epoch']:03d}.h5")
    temp = directory / "selected_model.tmp.h5"
    model.save(temp, include_optimizer=False)
    temp.replace(path)
    result = dict(input_channels=12, adopted_epoch=adopted["epoch"], validation_loss=adopted["val_loss"],
                  adoption_rule="last epoch" if base is None else "minimum validation cross entropy, earliest tie",
                  epochs_ran=epochs, train_rows=len(train), val_rows=len(val), learning_rate=rate,
                  training_seconds=sum(row["epoch_seconds"] for row in runtime.records),
                  base_model_sha256=base_sha256, model_path=str(path), model_sha256=file_sha256(path),
                  evaluation=evaluate_sets(path, DEPTH, splits))
    write_result(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("all", "references"), default="all")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume-training", action="store_true")
    args = parser.parse_args()
    args.dataset_dir, args.output_dir = args.dataset_dir.resolve(), args.output_dir.resolve()
    args.preparation_sha256 = file_sha256(Path(preparation.__file__))
    args.precision = "mixed_float16"
    args.epochs = 1 if args.smoke else 10
    phase = args.phase
    del args.phase
    manifest = load_manifest(args.dataset_dir, STAGE)
    if (manifest["identity"]["smoke"] != args.smoke or manifest["identity"]["depth"] != DEPTH
            or manifest["identity"]["preparation_sha256"] != args.preparation_sha256):
        raise ValueError("prepared history data and training mode differ")
    expected = {"normal_train": 57_856_696, "normal_val": 3_213_200, "mistakes_train": 13_350_752,
                "mistakes_val": 93_447, "common_test": 100_000, "loss_ge_2": 94_189}
    if args.smoke:
        expected = {name: 32 * manifest["splits"][name]["augmentation"] for name in expected}
    splits = {name: np.load(args.dataset_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in expected}
    for name, rows in splits.items():
        if rows.dtype != history_dtype(DEPTH) or len(rows) != expected[name] or len(rows) != manifest["splits"][name]["rows"]:
            raise ValueError(f"invalid prepared {name} data")
    if tf.__version__ != "2.10.0" or not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("historical mixed-precision training requires TensorFlow 2.10.0 with GPU")
    enable_memory_growth()
    tf.keras.mixed_precision.set_global_policy(args.precision)
    check_training_identity(args.output_dir, args.dataset_dir, args)
    results = {key: reference_result(key, info, splits, args.output_dir)
               for key, info in manifest["identity"]["reference_models"].items()}
    if phase == "references":
        return
    results["history_normal"] = train_stage("normal", args.output_dir / "normal", splits, args.epochs, args.precision)
    results["history_mistakes"] = train_stage("mistakes", args.output_dir / "mistakes", splits, args.epochs,
                                              args.precision, Path(results["history_normal"]["model_path"]))
    comparison = dict(prepared_manifest_sha256=file_sha256(args.dataset_dir / "manifest.json"),
                      evaluation_sets={name: manifest["splits"][name] for name in SET_NAMES},
                      top1="legal argmax; ascending policy index breaks ties; equivalence under current board symmetry",
                      models=results)
    write_result(args.output_dir / "comparison.json", comparison)
    for key, result in results.items():
        for name, metrics in result["evaluation"].items():
            print(f"[result] {key} / {name}: {metrics['positions']:,} | "
                  f"top-1 {metrics['symmetric_top1']:.4%} | exact {metrics['exact_top1']:.4%} | "
                  f"legal NLL {metrics['legal_nll']:.6f}", flush=True)


if __name__ == "__main__":
    main()
