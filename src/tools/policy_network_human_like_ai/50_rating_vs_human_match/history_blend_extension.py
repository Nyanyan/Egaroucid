"""Add two D-series points to the frozen Phase A evaluation using saved scores."""

import argparse
import os
from pathlib import Path
import shutil
import sqlite3
import threading
import time

import numpy as np
import psutil

from history_blend_data import (BANDS, BITS, LOSS, ROOT, check_file, digest, loss_sample, map_states,
                                quest_cohorts, read, require, states_of, wthor_cohorts)
from history_blend_engine import engine_proof, fill_hints, legal_for, signature
from plot_history_blend_disc_loss import LABELS, render
from run_history_blend_disc_loss import ALPHAS, PLAYERS, save_json, wilson, write_csvs
from training_runtime import atomic_text

PHASE_A = ROOT / "experiment_bat/20261127_wthor_history_5_blend_disc_loss"
BASE_SHA256 = "934628feb024c0fe2fec160705cf2d6527dbfa534d9800f07859c8c2b4a4de8e"
EXTRA_ALPHAS = {"D0.9": .9, "D0.95": .95}
PLAYERS_28 = [*PLAYERS, *EXTRA_ALPHAS]
CHOICES_SUBDIR = "d_alpha_090_095"
MIN_AVAILABLE = 12 * 1024**3
DATASETS = ["wthor_val_100k", "wthor_100k", "wthor_loss_ge_2", *["quest_" + band for band in BANDS]]


def compare_scores(l1, loss, valid, alpha):
    l1 = np.where(valid, l1, 0).astype(np.float64)
    loss = np.where(valid, loss, 0).astype(np.float64)
    return np.argmax(np.where(valid, (1 - alpha) * l1 + alpha * loss, -np.inf), axis=1)


def phase_a_scores(base, cohorts, identity, loss_proof):
    target = np.unique(np.concatenate([states_of(c.records) for c in cohorts]))
    require(digest(target) == identity["state_pool_sha256"], "Phase A state pool differs")
    legal = legal_for(target)
    source = np.full(len(target), -1, np.int8)
    cohort_ix = {}
    for c in reversed(cohorts):
        ix, found = map_states(states_of(c.records), target)
        require(found.all(), f"missing states for {c.name}")
        cohort_ix[c.name] = ix
        if c.name.startswith("wthor_val"):
            source[ix] = 1
        elif c.name.startswith("wthor_"):
            source[ix] = 0
        elif c.name.startswith("quest_"):
            source[ix] = 2
    known = engine_proof()
    require(known == identity["engine"], "Phase A engine identity differs")
    scores, ready, _ = fill_hints(target, legal, source, known, loss_proof)
    database = base / "new_engine.sqlite3"
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        require(db.execute("SELECT signature FROM identity").fetchone() == (signature(identity),),
                "Phase A search cache identity differs")
        for ix, value in db.execute("SELECT state,result FROM search WHERE kind='hint1'"):
            vector = np.frombuffer(value, dtype="<f4")
            require(np.array_equal(np.isfinite(vector), (legal[ix] & BITS) != 0), "cached legal mask differs")
            scores[ix, 1] = vector
            ready[ix, 1] = True
    require(ready[:, 1].all(), "L1 cache is incomplete; no new searches started")
    return scores[:, 1], legal, cohort_ix


def store_choices(base, stage, cohort, identity, l1, legal, loss_ref):
    key = cohort.name
    base_path = base / (key + "_choices.npz")
    logits_path = base / (key + "_history_logits.npy")
    receipt = read(logits_path.with_suffix(".json"))
    require(receipt["history_sha256"] == digest(cohort.history)
            and receipt["models_sha256"] == identity["model_sha256"], f"neural cache identity differs: {key}")
    with np.load(base_path, allow_pickle=False) as saved:
        old = dict(saved)
    np.testing.assert_array_equal(old["indices"], cohort.source_indices)
    np.testing.assert_array_equal(old["game_ids"], cohort.game_ids)
    require(old["predictions"].shape == (len(cohort.records), len(PLAYERS)), f"wrong base shape: {key}")
    logits = np.load(check_file(logits_path, receipt["sha256"]), mmap_mode="r", allow_pickle=False)[1]
    valid = (legal[:, None] & BITS) != 0
    require(np.isfinite(l1[valid]).all() and np.isfinite(logits[valid]).all() and valid.any(axis=1).all(),
            f"non-finite legal logits or L1 values: {key}")
    for alpha in ALPHAS:
        expected = old["predictions"][:, PLAYERS.index(f"D{alpha:.1f}")]
        actual = compare_scores(l1, logits, valid, alpha)
        np.testing.assert_array_equal(actual, expected, err_msg=f"Phase A series D reproduction: {key}, {alpha}")
    extra = np.column_stack([compare_scores(l1, logits, valid, alpha) for alpha in EXTRA_ALPHAS.values()]).astype(np.int8)
    old["predictions"] = np.column_stack((old["predictions"], extra))
    if loss_ref is not None:
        best = np.nanmax(loss_ref, axis=1)
        losses = best[:, None] - np.take_along_axis(loss_ref, extra, axis=1)
        require(np.isfinite(losses).all() and (losses >= 0).all(), f"invalid L21 disc loss: {key}")
        old["losses"] = np.column_stack((old["losses"], losses))
        stats = losses
    else:
        allowed = (cohort.masks[:, None] & BITS[extra]) != 0
        exact = extra == cohort.records["policy"][:, None]
        require((allowed | ~exact).all(), f"invalid symmetry hits: {key}")
        old["hits"] = np.column_stack((old["hits"], allowed))
        old["exact_hits"] = np.column_stack((old["exact_hits"], exact))
        stats = {}
        n = len(extra)
        for j, name in enumerate(EXTRA_ALPHAS):
            hits, exact_hits = int(allowed[:, j].sum()), int(exact[:, j].sum())
            stats[name] = dict(positions=n, hits=hits, top1=hits/n, wilson95=wilson(hits, n),
                               exact_hits=exact_hits, exact_top1=exact_hits/n)
    np.savez_compressed(stage / CHOICES_SUBDIR / base_path.name, **old)
    return stats


def write_tables(path, result):
    names = result["player_order"]
    groups = result["agreement"]
    losses = result["mean_loss"]
    aliases = ["WTHOR検証", "WTHORテスト", "WTHOR石損2+", *[f"Q{low}" for low in range(800, 2200, 200)]]

    def row(values):
        return "| " + " | ".join(map(str, values)) + " |"

    lines = [
        "# 過去5着手つき方策の着手一致率と平均石損", "",
        "2026年11月28日のユーザー承認に基づき、D系列にα=0.9と0.95を追加しました。",
        "AはL21→通常h5、Bは通常h5→L1、Cは通常h5→石損h5、DはL1→石損h5です。",
        "左側の方策を1−α乗、右側をα乗して掛け合わせます。",
        "[評価集合・再現手順](../../Egaroucid/src/tools/policy_network_human_like_ai/50_rating_vs_human_match/README.md)", "",
        "## 着手一致率（%）", "",
        "各セルは対称性込みTop-1／完全一致Top-1です。WTHOR石損2+は94,189局面、ほかは各100,000局面です。",
        "Qの数字はクエストのレート帯の下限です。帯の幅は200で上限は含みません。", "",
        row(["方策", *aliases]), "|---" + "|---:" * len(aliases) + "|",
    ]
    for n in names:
        lines.append(row([n, *[f"{100*groups[k][n]['top1']:.2f}/{100*groups[k][n]['exact_top1']:.2f}" for k in DATASETS]]))
    lines.extend(["", "## L21基準の平均石損（石／着手）", "",
                  "固定のクエスト7帯各10,000局面で、L21の最善手と各方策の選択手の評価値の差を平均しました。", "",
                  row(["方策", "平均石損", "標準誤差"]), "|---|---:|---:|"])
    for n in names:
        lines.append(row([n, f"{losses[n]['mean_disc_loss']:.5f}", f"{losses[n]['standard_error']:.5f}"]))
    lines.extend(["", "同じ70,000局面で旧通常モデルは1.54560石、旧石損モデルは3.03254石です。", "",
                  "## 図", "", "横軸の右端は石損0です。対称対数軸では0.01石以下を線形にしています。",
                  "帯は平均石損と一致率の共分散を用いた系列内の近似95%同時区間です。", "",
                  row(["集合", "線形軸", "対称対数軸"]), "|---|---|---|"])
    for key in DATASETS:
        links = [f"[PNG](figures/{key}_{scale}.png) · [PDF](figures/{key}_{scale}.pdf)" for scale in ("linear", "symlog")]
        lines.append(row([LABELS[key], *links]))
    lines.extend(["", "## 集合別の一致率とWilson 95%区間（%）", ""])
    for key in DATASETS:
        lines.extend([f"### {LABELS[key]}（{groups[key][names[0]]['positions']:,}局面）", "",
                      row(["方策", "対称性込みTop-1", "Wilson 95%区間", "完全一致Top-1"]), "|---|---:|---:|---:|"])
        for n in names:
            r = groups[key][n]
            interval = "–".join(f"{100*v:.2f}" for v in r["wilson95"])
            lines.append(row([n, f"{100*r['top1']:.2f}", interval, f"{100*r['exact_top1']:.2f}"]))
        lines.append("")
    lines.append("[結果JSON](results.json) · [着手一致率CSV](agreement.csv) · [平均石損CSV](mean_loss.csv) · [26方策版JSON](results_26.json)")
    atomic_text(path, "\n".join(lines) + "\n")


def run(base):
    pristine = base / "results_26.json"
    pristine = check_file(pristine if pristine.is_file() else base / "results.json", BASE_SHA256)
    result = read(pristine)
    identity = result["identity"]
    require(result["player_order"] == PLAYERS and identity["limit"] is None, "wrong Phase A result")
    stage = base / "_d_alpha_staging"
    (stage / CHOICES_SUBDIR).mkdir(parents=True, exist_ok=True)
    loss_id, proof, frozen_sample = loss_sample()
    cohorts = {c.name: c for c in wthor_cohorts(None)}
    loss_maps = {}
    for c, loss_indices in quest_cohorts(None, loss_id, frozen_sample):
        cohorts[c.name] = c
        if loss_indices is not None:
            loss_maps[c.name] = loss_indices
        print(f"[source] {c.name}: {len(c.records):,} verified rows", flush=True)
    require({n: c.source for n, c in cohorts.items()} == identity["source"], "Phase A cohort proofs differ")
    l1, legal, keys = phase_a_scores(base, cohorts.values(), identity, proof)
    frozen = np.load(LOSS / "scores.npy", mmap_mode="r", allow_pickle=False)
    losses = {}
    started = time.monotonic()
    for i, (key, c) in enumerate(cohorts.items(), 1):
        ix = keys[key]
        frozen_scores = frozen[loss_maps[key]] if key in loss_maps else None
        hint = l1[ix] if frozen_scores is None else frozen_scores[:, 1]
        data = store_choices(base, stage, c, identity, hint, legal[ix],
                             None if frozen_scores is None else frozen_scores[:, 0])
        if frozen_scores is None:
            result["agreement"][key].update(data)
        else:
            losses[key.removeprefix("mean_loss_")] = data
        eta = (time.monotonic() - started) * (len(cohorts) - i) / i
        print(f"[score] {i}/{len(cohorts)} {key} | ETA {eta:.0f}s", flush=True)
    del l1, legal, cohorts, frozen_sample
    cube = np.stack([losses[b] for b in BANDS]).astype(np.float64)
    n = cube.shape[1]
    for j, player in enumerate(EXTRA_ALPHAS):
        values = cube[:, :, j]
        result["mean_loss"][player] = dict(positions=values.size, mean_disc_loss=float(values.mean()),
                                          standard_error=float(np.sqrt(values.var(axis=1, ddof=1).sum() / n) / len(BANDS)),
                                          by_band={band: float(values[i].mean()) for i, band in enumerate(BANDS)})
    result.update(player_order=PLAYERS_28, series_additions={"D": list(EXTRA_ALPHAS)},
                  choices_subdir=CHOICES_SUBDIR,
                  extension={"approved_date": "2026-11-28", "alphas": EXTRA_ALPHAS,
                             "base_results_sha256": BASE_SHA256, "new_engine_searches": 0, "new_nn_inferences": 0})
    save_json(stage / "results.json", result)
    write_csvs(stage, result)
    write_tables(stage / "results_tables.md", result)
    render(stage, result)
    if not (base / "results_26.json").is_file():
        archive = base / "results_26.json"
        temporary = archive.with_suffix(".json.tmp")
        shutil.copyfile(pristine, temporary)
        os.replace(temporary, archive)
    if not (base / "figures_26").exists():
        shutil.copytree(base / "figures", base / "figures_26")
    for directory in ("figures", CHOICES_SUBDIR):
        (base / directory).mkdir(exist_ok=True)
        for path in (stage / directory).iterdir():
            os.replace(path, base / directory / path.name)
    for name in ("agreement.csv", "mean_loss.csv", "results_tables.md", "results.json"):
        os.replace(stage / name, base / name)
    print(f"[complete] {base / 'results.json'}", flush=True)


def guard_memory():
    while True:
        if psutil.virtual_memory().available < MIN_AVAILABLE + 512 * 1024**2:
            print("Stopped supplemental evaluation to preserve at least 12 GiB RAM for the tournament.", flush=True)
            os._exit(3)
        time.sleep(.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PHASE_A)
    args = parser.parse_args()
    require(psutil.virtual_memory().available >= MIN_AVAILABLE + 4 * 1024**3,
            "less than 16 GiB currently free for cached evaluation")
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    threading.Thread(target=guard_memory, daemon=True).start()
    print("[source] Checking frozen cohorts and cached scores, no new searches or inference; ETA after cache load.", flush=True)
    run(args.output)
