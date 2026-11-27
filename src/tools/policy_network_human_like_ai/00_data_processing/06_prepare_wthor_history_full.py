#!/usr/bin/env python3
"""Attach five prior placements to verified historical WTHOR experiment datasets."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import shutil
import time

import numpy as np

from board_symmetry import augment_positions
from pipeline_common import BOARD_DTYPE, SPLIT_NAMES, WEIGHT_DTYPE, load_manifest, output_directory, source_info, write_manifest
from policy_history_data import augment_histories, history_dtype, pack_histories
from prepare_loss_filtered_finetuning import decode_losses
from wthor_dataset import file_sha256


STAGE = "wthor_history_full"
DEPTH = 5
BLOCK = 16_384
read_ordered_games = import_module("05_prepare_policy_history").read_ordered_games


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(value, expected, description):
    if value != expected:
        raise ValueError(f"{description} changed: {value!r} != {expected!r}")


def experiment_sources(normal, mistakes, loss_test):
    normal_train = normal / "train"
    fine_train = mistakes / "model"
    normal_id = read_json(normal_train / "training_identity.json")
    fine_id = read_json(fine_train / "training_identity.json")
    normal_selected = read_json(normal_train / "selected_summary.json")
    fine_selected = read_json(fine_train / "selected_summary.json")
    expect_normal = dict(configs="conv8_bn", epochs=10, batch_size=512, seed=613, learning_rate=0.001,
                         precision="mixed_float16", steps_per_execution=32, l2=0.0,
                         max_train_samples=None, max_val_samples=None, max_test_samples=None)
    expect_fine = dict(min_loss=2, epochs=10, batch_size=512, seed=613, learning_rate=0.0001, steps_per_execution=32)
    for identity, expected in ((normal_id, expect_normal), (fine_id, expect_fine)):
        verify({k: identity["settings"][k] for k in expected}, expected, "reference training settings")
        verify(identity["tensorflow"], "2.10.0", "reference TensorFlow version")
    verify(normal_selected["adoption_rule"], "use_model_after_requested_epoch_count", "normal adoption rule")
    verify(normal_selected["adopted_epoch"], 10, "normal adopted epoch")
    verify(fine_selected["adoption_rule"], "minimum validation cross entropy; earliest tie; epochs 1..N",
           "fine-tuning adoption rule")
    verify(fine_id["optimizer"], "fresh Adam; dynamic loss scaling for mixed_float16 layers", "fine-tuning optimizer")
    verify(fine_id["sample_weights"], "uniform", "fine-tuning weighting")
    paths = {
        "normal": Path(normal_id["settings"]["board_split_dir"]), "mistakes": mistakes / "data", "loss_test": loss_test,
    }
    for key, bundle, digest in (
        ("normal", normal_train, normal_id["manifest_sha256"]),
        ("mistakes", fine_train, fine_id["source_manifest_sha256"]),
    ):
        verify(file_sha256(paths[key] / "manifest.json"), digest, f"{key} trained dataset")
        verify(read_json(bundle / "prepared_dataset.json")["manifest_sha256"], digest, f"{key} exposed dataset")
    mistake_manifest = read_json(paths["mistakes"] / "manifest.json")
    for key, field in (("original", "source"), ("weighted", "loss_source")):
        paths[key] = Path(mistake_manifest[field]["directory"])
        verify(file_sha256(paths[key] / "manifest.json"), mistake_manifest[field]["manifest_sha256"], key)
    models = {"old_normal": normal_train / "selected_model.h5", "old_mistakes": fine_train / "selected_model.h5"}
    verify(file_sha256(models["old_normal"]), fine_id["base_model"]["sha256"], "reference normal weights")
    verify(file_sha256(models["old_mistakes"]), fine_selected["model_sha256"], "reference fine-tuned weights")
    return paths, models


def shard_paths(directory, manifest, split, suffix):
    return sorted(directory / entry["path"] for entry in manifest["files"]
                  if entry["path"].startswith(split + "/") and entry["path"].endswith(suffix))


def reference_hash(directory, manifest, split, suffix, record_bytes, limit):
    digest = sha256()
    remaining = limit * record_bytes
    for path in shard_paths(directory, manifest, split, suffix):
        with path.open("rb") as stream:
            while remaining and (block := stream.read(min(4 * 1024 * 1024, remaining))):
                digest.update(block)
                remaining -= len(block)
        if not remaining:
            break
    verify(remaining, 0, f"reference record bytes for {split}{suffix}")
    return digest.hexdigest()


def mistake_indices(directory, manifest, split, rows):
    weights = np.concatenate([np.fromfile(path, dtype=WEIGHT_DTYPE)
                              for path in shard_paths(directory, manifest, split, ".weights")])
    verify(len(weights), rows, f"{split} loss-weight count")
    return np.flatnonzero(decode_losses(weights) >= 2)


def index_hash(indices):
    return sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()


def checked_evaluation_indices(boards, ids, indices, overall, reference, manifest):
    verify((overall["positions"], overall["sample_seed"], overall["data_split"]), (100_000, 613, "all"), "overall test")
    sampled = np.sort(np.random.default_rng(613).choice(len(boards), 100_000, replace=False))
    verify(index_hash(sampled), overall["sample_global_indices_sha256"], "overall test indices")
    records = boards[sampled]
    black_turn = records["color"] == 0
    packed = np.empty(len(records), dtype=[("black", "<u8"), ("white", "<u8"), ("side", "u1"), ("policy", "<i2")])
    packed["black"] = np.where(black_turn, records["player"], records["opponent"])
    packed["white"] = np.where(black_turn, records["opponent"], records["player"])
    packed["side"], packed["policy"] = records["color"], records["policy"]
    verify(sha256(packed.tobytes()).hexdigest(), overall["sample_records_sha256"], "overall test positions and labels")
    actual = np.concatenate([np.fromfile(path, dtype="<u8")
                             for path in shard_paths(reference, manifest, "test", ".source_indices")])
    np.testing.assert_array_equal(indices, actual, err_msg="loss >=2 test indices")
    for suffix, expected in ((".dat", boards[indices]), (".game_ids", ids[indices])):
        verify(sha256(expected.tobytes()).hexdigest(),
               reference_hash(reference, manifest, "test", suffix, expected.dtype.itemsize, len(indices)),
               f"loss >=2 evaluation {suffix}")
    return {"common_test": sampled, "loss_ge_2": indices}


def dump_history(destination, boards, ids, indices, factor, *, reference=None):
    count = len(indices) * factor
    mapped = np.lib.format.open_memmap(destination, mode="w+", dtype=history_dtype(DEPTH), shape=(count,))
    board_digest, id_digest = sha256(), sha256()
    started = last_log = time.monotonic()
    for start in range(0, len(indices), BLOCK):
        selected = indices[start:start + BLOCK]
        rows = pack_histories(boards, ids, selected, DEPTH)
        mapped_rows = augment_histories(rows) if factor == 8 else rows
        mapped[start * factor:(start + len(selected)) * factor] = mapped_rows
        if reference:
            current, game_ids = boards[selected], ids[selected]
            if factor == 8:
                current, game_ids = augment_positions(current, game_ids)
            np.testing.assert_array_equal(mapped_rows["boards"][:, 0, 0], current["player"])
            np.testing.assert_array_equal(mapped_rows["boards"][:, 0, 1], current["opponent"])
            np.testing.assert_array_equal(mapped_rows["policy"], current["policy"])
            board_digest.update(current.tobytes())
            id_digest.update(game_ids.tobytes())
        now = time.monotonic()
        done = (start + len(selected)) * factor
        if done == count or now - last_log >= 10:
            elapsed = now - started
            print(f"[prepare {destination.stem}] {done:,}/{count:,} | elapsed {elapsed:.1f}s | "
                  f"ETA {elapsed * (count - done) / done:.1f}s", flush=True)
            last_log = now
    mapped.flush()
    del mapped
    if reference:
        directory, manifest, split = reference
        for suffix, width, actual in ((".dat", BOARD_DTYPE.itemsize, board_digest), (".game_ids", 8, id_digest)):
            verify(actual.hexdigest(), reference_hash(directory, manifest, split, suffix, width, count),
                   f"{destination.stem} ordered current records {suffix}")
    np.save(destination.with_suffix(".indices.npy"), indices.astype("<i8", copy=False), allow_pickle=False)
    return {"rows": count, "source_positions": len(indices), "augmentation": factor, "indices_sha256": index_hash(indices)}


def prepare(args):
    paths, models = experiment_sources(args.normal_run, args.mistake_run, args.loss_test)
    metadata = {k: source_info(v) for k, v in paths.items()}
    model_info = {k: {"path": str(v.resolve()), "sha256": file_sha256(v)} for k, v in models.items()}
    overall_path = args.normal_run / "human" / "experiment_identity.json"
    identity = dict(sources=metadata, reference_models=model_info, overall_identity_sha256=file_sha256(overall_path),
                    depth=DEPTH, smoke=args.smoke, preparation_sha256=file_sha256(Path(__file__)),
                    encoder_sha256=file_sha256(Path(__file__).with_name("policy_history_data.py")))
    if args.output_dir.exists():
        verify(load_manifest(args.output_dir, STAGE)["identity"], identity, "prepared data identity")
        print("[prepare] verified existing history data", flush=True)
        return
    free = shutil.disk_usage(args.output_dir.resolve().parent).free
    if not args.smoke and free < 10 * 1024**3:
        raise OSError(f"history datasets and checkpoints require 10 GiB free on output volume; available {free / 1024**3:.1f} GiB")
    print("[prepare] checking historical dataset checksums", flush=True)
    manifests = {name: load_manifest(path, "board_split_increased" if name in ("normal", "mistakes") else "board_split")
                 for name, path in paths.items()}
    original, weighted = (manifests[key] for key in ("original", "weighted"))
    verify(manifests["normal"]["source"]["manifest_sha256"], metadata["original"]["manifest_sha256"], "normal source")
    verify(manifests["loss_test"]["source"]["manifest_sha256"], metadata["original"]["manifest_sha256"], "loss test source")
    verify(manifests["mistakes"]["selection"]["minimum_loss"], 2, "mistake threshold")
    verify(manifests["mistakes"]["augmentation_factor"], {"train": 8, "val": 1, "test": 1}, "mistake augmentation")
    weighted_files = {entry["path"]: entry for entry in weighted["files"]}
    for entry in original["files"]:
        if entry["path"].endswith((".dat", ".game_ids")):
            verify(weighted_files[entry["path"]], entry, "weighted record order and identity")
    with output_directory(args.output_dir) as output:
        splits, seen = {}, set()
        for split in SPLIT_NAMES:
            boards, ids, games = read_ordered_games(paths["original"], original, split)
            if seen & games:
                raise ValueError("source game IDs cross dataset splits")
            seen.update(games)
            filtered = mistake_indices(paths["weighted"], weighted, split, len(boards))
            verify(len(filtered), manifests["mistakes"]["splits"][split]["selected_source_positions"], f"{split} mistake count")
            verify(8 * len(boards), manifests["normal"]["splits"][split]["positions"], f"{split} normal augmentation")
            if split == "test":
                evaluation = checked_evaluation_indices(boards, ids, filtered, read_json(overall_path),
                                                        paths["loss_test"], manifests["loss_test"])
                for name, indices in evaluation.items():
                    splits[name] = dump_history(output / f"{name}.npy", boards, ids, indices[:32] if args.smoke else indices,
                                                1, reference=(paths["mistakes"], manifests["mistakes"], split)
                                                if name == "loss_ge_2" else None)
                    splits[name]["verified_full_indices_sha256"] = index_hash(indices)
                continue
            for name, indices, factor in (("normal", np.arange(len(boards)), 8),
                                          ("mistakes", filtered, 8 if split == "train" else 1)):
                key = f"{name}_{split}"
                splits[key] = dump_history(output / f"{key}.npy", boards, ids, indices[:32] if args.smoke else indices,
                                           factor, reference=(paths[name], manifests[name], split))
        write_manifest(output, STAGE, original["dataset"], identity=identity, splits=splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-run", type=Path, required=True)
    parser.add_argument("--mistake-run", type=Path, required=True)
    parser.add_argument("--loss-test", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    prepare(parser.parse_args())
