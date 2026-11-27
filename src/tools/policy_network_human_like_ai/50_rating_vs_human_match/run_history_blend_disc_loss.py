#!/usr/bin/env python3
"""Measure history-aware paper blends on the frozen agreement and mean-loss cohorts."""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import psutil

from history_blend_data import (BANDS, BITS, LEVELS, LOSS, PAPER, QUEST, TRAINING, check_file, digest, file_sha256,
                                loss_sample, map_states, native_columns, paper_proof, prediction_path, quest_cohorts,
                                read, require, states_of, wthor_cohorts)
from history_blend_engine import ENGINE, engine_proof, fill_hints, legal_for, query_engine
from paper_policy_models import PAPER_POLICIES
from policy_accuracy import equivalent_policy_mask
from policy_history_data import history_features
from training_runtime import atomic_text


ENDPOINTS = ["L21", "normal_h5", "L1", "loss_h5"]
SERIES = {"A": ("L21", "normal_h5"), "B": ("normal_h5", "L1"),
          "C": ("normal_h5", "loss_h5"), "D": ("L1", "loss_h5")}
ALPHAS = (.2, .4, .6, .8)
PLAYERS = ENDPOINTS + [f"{series}{alpha:.1f}" for series in SERIES for alpha in ALPHAS] + ["L2", "L3", "L5", "L9", "L13", "L17"]


def save_json(path, content):
    atomic_text(path, json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def wilson(hits, count):
    p = hits / count
    z = 1.959963984540054
    scale = 1 + z * z / count
    center = (p + z * z / (2 * count)) / scale
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count**2)) / scale
    return max(0.0, center - half), min(1.0, center + half)


def choose(native, normal, loss, hint21, hint1, legal):
    """Logarithm of the geometric blend, up to a candidate-independent constant."""
    valid = (legal[:, None] & BITS) != 0
    sources = {"L21": hint21, "normal_h5": normal, "L1": hint1, "loss_h5": loss}
    for name, scores in sources.items():
        require(np.isfinite(scores[valid]).all(), f"incomplete legal values for {name}")
    columns = [native[:, LEVELS.index(21)], np.argmax(np.where(valid, normal, -np.inf), axis=1),
               native[:, LEVELS.index(1)], np.argmax(np.where(valid, loss, -np.inf), axis=1)]
    # Cast legal logits/scores before the arithmetic, as in the paper executor.
    values = {name: np.where(valid, scores, 0).astype(np.float64) for name, scores in sources.items()}
    for p0, p1 in SERIES.values():
        for alpha in ALPHAS:
            mixed = (1 - alpha) * values[p0] + alpha * values[p1]
            columns.append(np.argmax(np.where(valid, mixed, -np.inf), axis=1))
    columns.extend(native[:, LEVELS.index(level)] for level in (2, 3, 5, 9, 13, 17))
    result = np.column_stack(columns).astype(np.int8)
    require(np.all((result >= 0) & (result < 64)) and np.all((legal[:, None] & BITS[result]) != 0),
            "a blend or native endpoint chose an illegal move")
    return result


def model_paths():
    experiment = read(TRAINING / "models/comparison.json")
    models = []
    for name in ("history_normal", "history_mistakes"):
        meta = experiment["models"][name]
        require(meta["input_channels"] == 12, f"wrong history model: {name}")
        models.append(check_file(Path(meta["model_path"]), meta["model_sha256"]))
    return models


def logits_for(source, paths, out):
    import tensorflow as tf

    tf.keras.backend.clear_session()
    models = []
    for path in paths:
        base = tf.keras.models.load_model(path, compile=False)
        require(base.input_shape[-1] == 768, f"expected six ordered positions: {path}")
        models.append(tf.keras.Model(base.input, base.get_layer("policy_logits60").output))
    started = time.monotonic()
    scores = np.full((2, len(source.history), 64), -np.inf, dtype=np.float32)
    batch_size = 512
    for start in range(0, len(source.history), batch_size):
        end = min(len(source.history), start + batch_size)
        features = history_features(source.history[start:end], 5)
        for j, model in enumerate(models):
            scores[j, start:end][:, PAPER_POLICIES] = model(features, training=False).numpy()
    # Raw logits are only reused with the same ordered history rows and weights.
    cache = out / (source.name + "_history_logits.npy")
    np.save(cache, scores, allow_pickle=False)
    save_json(cache.with_suffix(".json"), {"sha256": file_sha256(cache), "history_sha256": digest(source.history),
                                         "models_sha256": [file_sha256(path) for path in paths]})
    print(f"[NN] {source.name}: {len(source.history):,} × 2 | {time.monotonic() - started:.1f}s", flush=True)
    return scores


def cached_logits(source, paths, out):
    cache = out / (source.name + "_history_logits.npy")
    receipt = cache.with_suffix(".json")
    if receipt.is_file():
        spec = read(receipt)
        require(spec["history_sha256"] == digest(source.history) and spec["models_sha256"] == [file_sha256(p) for p in paths],
                f"history or NN cache changed: {source.name}")
        return np.load(check_file(cache, spec["sha256"]), mmap_mode="r", allow_pickle=False)
    return logits_for(source, paths, out)


def fill_native_candidates(pool, native):
    """The validation campaign lacks six controls; reuse matching paper states first."""
    for folder in (PAPER, QUEST):
        proof, _ = paper_proof(folder)
        for entry in proof["prediction_files"]:
            path = check_file(folder / entry["path"], entry["sha256"])
            with np.load(path, allow_pickle=False) as z:
                ix, found = map_states(states_of(z["records"]), pool)
                ix = ix[found]
                if not len(ix):
                    continue
                columns = native_columns(z["model_names"], z["predicted_policies"][found])
                native[ix] = np.where(native[ix] >= 0, native[ix], columns)


def publish_agreement(out, source, predictions):
    moves = predictions.astype(np.uint64)
    allowed = (source.masks[:, None] & (np.uint64(1) << moves)) != 0
    exact = predictions == source.records["policy"][:, None]
    require(np.all(allowed | ~exact), f"symmetry mask excludes human move: {source.name}")
    require(np.array_equal((equivalent_policy_mask(source.records["player"], source.records["opponent"],
                                                   source.records["policy"]) * BITS).sum(axis=1), source.masks),
            f"symmetry masks differ from existing evaluation: {source.name}")
    result = {}
    for j, name in enumerate(PLAYERS):
        hits, hits_exact = int(allowed[:, j].sum()), int(exact[:, j].sum())
        n = len(predictions)
        result[name] = {"positions": n, "hits": hits, "top1": hits / n, "wilson95": wilson(hits, n),
                        "exact_hits": hits_exact, "exact_top1": hits_exact / n}
    np.savez_compressed(out / (source.name + "_choices.npz"), predictions=predictions,
                        hits=allowed, exact_hits=exact, indices=source.source_indices, game_ids=source.game_ids)
    return result


def publish_loss(results, source, predictions, hint21):
    legal_max = np.max(np.where(np.isfinite(hint21), hint21, -np.inf), axis=1)
    losses = legal_max[:, None] - np.take_along_axis(hint21, predictions, axis=1)
    require(np.isfinite(losses).all() and (losses >= 0).all() and not losses[:, 0].any(), "invalid losses or nonzero native L21 loss")
    results.append(losses)
    return losses


def summarize_loss(losses):
    cube = np.stack(losses)
    n = cube.shape[1]
    require(n > 1, "mean loss standard errors require at least two rows per band")
    means = cube.mean(axis=(0, 1), dtype=np.float64)
    covariance = sum(np.cov(band, rowvar=False, ddof=1) / n for band in cube) / len(BANDS)**2
    return {name: {"positions": n * len(BANDS), "mean_disc_loss": float(means[j]),
                   "standard_error": float(np.sqrt(covariance[j, j])),
                   "by_band": {band: float(cube[i, :, j].mean(dtype=np.float64)) for i, band in enumerate(BANDS)}}
            for j, name in enumerate(PLAYERS)}


def write_csvs(out, result):
    with (out / "agreement.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "player", "positions", "top1", "wilson95_low", "wilson95_high", "exact_top1"))
        for name, results in result["agreement"].items():
            for player, r in results.items():
                writer.writerow((name, player, r["positions"], r["top1"], *r["wilson95"], r["exact_top1"]))
    if "mean_loss" in result:
        with (out / "mean_loss.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("player", "positions", "mean_disc_loss", "standard_error", *BANDS))
            for player, r in result["mean_loss"].items():
                writer.writerow((player, r["positions"], r["mean_disc_loss"], r["standard_error"], *r["by_band"].values()))


def run(args):
    import tensorflow as tf

    require(shutil.disk_usage(args.output).free >= 2 * 1024**3, "insufficient workspace space for predictions and plots")
    gpus = tf.config.list_physical_devices("GPU")
    require(gpus, "TensorFlow GPU unavailable")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    known = engine_proof()
    paths = model_paths()
    loss_id, loss_proof, sample_loss = loss_sample()
    require(loss_id["ega_sha256"] == known[ENGINE.name], "mean-loss reference used a different engine binary")
    cohorts, loss_maps = list(wthor_cohorts(args.limit)), {}
    for c, indices in quest_cohorts(args.limit, loss_id, sample_loss):
        if indices is not None:
            loss_maps[c.name] = indices
        cohorts.append(c)
        print(f"[source] {c.name}: verified {c.source['count']:,}", flush=True)
    target = np.unique(np.concatenate([states_of(c.records) for c in cohorts]))
    legal = legal_for(target)
    require(np.all(legal != 0), "source cohort contains a pass")
    cohort_ix = {c.name: map_states(states_of(c.records), target)[0] for c in cohorts}
    source = np.full(len(target), -1, np.int8)
    native = np.full((len(target), len(LEVELS)), -1, dtype=np.int8)
    for c in reversed(cohorts):
        ix = cohort_ix[c.name]
        if c.name.startswith("wthor_val"):
            source[ix] = 1
        elif c.name.startswith("wthor_"):
            source[ix] = 0
        elif c.name.startswith("quest_"):
            source[ix] = 2
        native[ix] = np.where(c.native >= 0, c.native, native[ix])
    forced = (legal & (legal - np.uint64(1))) == 0
    native[forced] = np.fromiter((int(v).bit_length() - 1 for v in legal[forced]), dtype=np.int8)[:, None]
    fill_native_candidates(target, native)
    scores, ready, receipt = fill_hints(target, legal, source, known, loss_proof)
    ident = {"source": {c.name: c.source for c in cohorts}, "engine": known, "state_pool_sha256": digest(target),
             "model_sha256": [file_sha256(path) for path in paths], "limit": args.limit,
             "program_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in (
                 Path(__file__).name, "history_blend_data.py", "history_blend_engine.py")},
             "engine_settings": "7.8.1, -nobook, 1 thread, hint 100, persistent TT by level"}
    save_json(args.output / "cache_reuse.json", receipt)
    if (args.output / "identity.json").exists():
        require(read(args.output / "identity.json") == ident, "run identity differs; choose a new output directory")
    else:
        save_json(args.output / "identity.json", ident)

    def consume(kind, ix, result):
        if kind.startswith("hint"):
            col = (21, 1).index(int(kind[4:]))
            vector = np.frombuffer(result, dtype="<f4")
            require(np.array_equal(np.isfinite(vector), (legal[ix] & BITS) != 0), "new or resumed hint differs from legal mask")
            scores[ix, col] = vector
        else:
            col = LEVELS.index(int(kind[6:]))
            require(len(result) == 1 and int(legal[ix]) & (1 << result[0]), "new or resumed native move is illegal")
            native[ix, col] = result[0]

    query_engine(args.output, target, legal, [(f"hint{level}", np.flatnonzero(~ready[:, col]))
                                             for col, level in enumerate((21, 1))], ident, args.workers, consume)
    # Score candidates and publish the other cohorts before searching missing validation controls.
    result = {"player_order": PLAYERS, "series": SERIES, "alphas": [0., *ALPHAS, 1.], "identity": ident,
              "agreement": {}}
    losses = []
    frozen_loss = np.load(LOSS / "scores.npy", mmap_mode="r", allow_pickle=False)
    pending = []
    for c in cohorts:
        ix = cohort_ix[c.name]
        if np.any((c.native < 0) & (native[ix] < 0)):
            pending.append(c)
            continue
        logits = cached_logits(c, paths, args.output)
        moves = np.where(c.native >= 0, c.native, native[ix])
        used_scores = frozen_loss[loss_maps[c.name]] if c.name in loss_maps else scores[ix]
        prediction = choose(moves, logits[0], logits[1], used_scores[:, 0], used_scores[:, 1], legal[ix])
        if c.name in loss_maps:
            old_reference = used_scores[:, 0]
            arr = publish_loss(losses, c, prediction, old_reference)
            np.savez_compressed(args.output / (c.name + "_choices.npz"), predictions=prediction, losses=arr,
                                indices=c.source_indices, game_ids=c.game_ids)
        else:
            result["agreement"][c.name] = publish_agreement(args.output, c, prediction)
    result["mean_loss"] = summarize_loss(losses)
    save_json(args.output / "results.json", result)
    write_csvs(args.output, result)
    from plot_history_blend_disc_loss import render
    render(args.output, result, smoke=args.limit is not None)
    if pending:
        query_engine(args.output, target, legal,
                     [(f"native{level}", np.flatnonzero(native[:, LEVELS.index(level)] < 0))
                      for level in reversed(LEVELS)], ident, args.workers, consume)
        for c in pending:
            ix = cohort_ix[c.name]
            logits = cached_logits(c, paths, args.output)
            moves = np.where(c.native >= 0, c.native, native[ix])
            prediction = choose(moves, logits[0], logits[1], scores[ix, 0], scores[ix, 1], legal[ix])
            result["agreement"][c.name] = publish_agreement(args.output, c, prediction)
        save_json(args.output / "results.json", result)
        write_csvs(args.output, result)
        render(args.output, result, smoke=args.limit is not None, only=[c.name for c in pending])
    require(len(result["agreement"]) == 10 and len(result["mean_loss"]) == 26, "incomplete experiment results")
    print(f"[complete] {args.output / 'results.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Small smoke prefix of the verified rows in each cohort")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.workers = args.workers or len(psutil.Process().cpu_affinity())
    require(args.workers > 0 and (args.limit is None or args.limit >= 2), "invalid worker count or smoke size")
    run(args)
