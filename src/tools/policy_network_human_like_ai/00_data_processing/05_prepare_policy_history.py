#!/usr/bin/env python3
"""Prepare compact policy histories from complete, unaugmented stage-03 games."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np

from board_replay import bit_counts
from pipeline_common import BOARD_DTYPE, SPLIT_NAMES, load_manifest, output_directory, source_info, write_manifest
from policy_history_data import HISTORY_STAGE, augment_histories, pack_histories
from wthor_dataset import file_sha256


AUGMENTATION = 8


def read_ordered_games(directory, manifest, split):
    listed = {item["path"] for item in manifest["files"]}
    shards = sorted(name for name in listed if name.startswith(f"{split}/") and name.endswith(".dat"))
    expected = manifest["splits"][split]
    if not shards or any(name[:-4] + ".game_ids" not in listed for name in shards):
        raise ValueError(f"missing board shards or game IDs in {split}")
    boards, ids = [], []
    for name in shards:
        board_path = directory / name
        board = np.fromfile(board_path, dtype=BOARD_DTYPE)
        game_ids = np.fromfile(board_path.with_suffix(".game_ids"), dtype="<u8")
        if len(board) != len(game_ids) or board_path.stat().st_size != len(board) * BOARD_DTYPE.itemsize:
            raise ValueError(f"invalid board/ID shard: {name}")
        boards.append(board)
        ids.append(game_ids)
    boards, ids = np.concatenate(boards), np.concatenate(ids)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    games = set(map(int, ids[starts]))
    if len(boards) != expected["positions"] or len(starts) != expected["games"] or len(games) != len(starts):
        raise ValueError(f"records must contain contiguous, original games in {split}")
    lengths = np.diff(starts, append=len(boards))
    # Every placement increases occupancy by one. Passes create no record.
    expected_counts = (np.arange(len(boards)) - np.repeat(starts, lengths) + 4).astype(np.int16)
    actual_counts = bit_counts(boards["player"] | boards["opponent"])
    if np.any(actual_counts != expected_counts):
        raise ValueError(f"missing or out-of-order positions within games in {split}")
    return boards, ids, games


def prepare(args):
    if not 0 <= args.history_plies <= 59:
        raise ValueError("history must be between 0 and 59 placements")
    if args.train_samples <= 0 or args.train_samples % AUGMENTATION:
        raise ValueError("training sample count must be a positive multiple of eight")
    if min(args.val_samples, args.test_samples) <= 0:
        raise ValueError("validation and test sample counts must be positive")
    source = args.board_split_dir.resolve()
    started = time.monotonic()
    print("[prepare] verifying the original board-split manifest and checksums", flush=True)
    manifest = load_manifest(source, "board_split")
    caps = dict(train=args.train_samples // AUGMENTATION, val=args.val_samples, test=args.test_samples)
    source_metadata = source_info(source)
    encoder_sha256 = file_sha256(Path(__file__).with_name("policy_history_data.py"))
    if args.output_dir.is_dir():
        prepared = load_manifest(args.output_dir, HISTORY_STAGE)
        if (prepared["source"] != source_metadata or prepared["history_plies"] != args.history_plies
                or prepared["sample_seed"] != args.seed or prepared["encoder_sha256"] != encoder_sha256
                or prepared["train_augmentation"] != AUGMENTATION
                or any(prepared["splits"][name]["sampled_positions"] != caps[name] for name in SPLIT_NAMES)):
            raise ValueError("prepared dataset settings or source changed; choose a new output directory")
        print(f"[prepare] reusing verified histories in {args.output_dir}", flush=True)
        return
    summaries, previous_games = {}, set()
    available = sum(manifest["splits"][name]["positions"] for name in SPLIT_NAMES)
    processed = 0
    with output_directory(args.output_dir) as output:
        for name in SPLIT_NAMES:
            boards, ids, games = read_ordered_games(source, manifest, name)
            if previous_games & games:
                raise ValueError(f"games cross the train/validation/test boundary in {name}")
            previous_games.update(games)
            if caps[name] > len(boards):
                raise ValueError(f"requested {caps[name]:,} rows from only {len(boards):,} in {name}")
            indices = np.sort(np.random.default_rng(args.seed).choice(len(boards), caps[name], replace=False))
            rows = pack_histories(boards, ids, indices, args.history_plies)
            if name == "train":
                rows = augment_histories(rows)
            np.save(output / f"{name}.npy", rows, allow_pickle=False)
            summaries[name] = {
                "available_positions": len(boards), "sampled_positions": len(indices), "rows": len(rows),
                "sampled_games": int(len(np.unique(ids[indices]))),
                "indices_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
            }
            processed += len(boards)
            elapsed = time.monotonic() - started
            eta = elapsed * (available - processed) / processed
            print(f"[prepare] {name}: {len(rows):,} rows | {processed:,}/{available:,} source positions | "
                  f"elapsed {elapsed:.1f}s | ETA {eta:.1f}s", flush=True)
        write_manifest(output, HISTORY_STAGE, manifest["dataset"], source=source_metadata,
                       history_plies=args.history_plies, sample_seed=args.seed, train_augmentation=AUGMENTATION,
                       encoder_sha256=encoder_sha256, splits=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history-plies", type=int, default=5)
    parser.add_argument("--train-samples", type=int, default=1_000_000, help="Row count after eight symmetries.")
    parser.add_argument("--val-samples", type=int, default=50_000)
    parser.add_argument("--test-samples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=613)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
