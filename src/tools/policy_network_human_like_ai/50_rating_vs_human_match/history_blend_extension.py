"""Extend the frozen Phase A evaluation using saved scores."""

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
from history_blend_display import policy_name
from history_blend_engine import engine_proof, fill_hints, legal_for, signature
from plot_history_blend_disc_loss import LABELS, render
from run_history_blend_disc_loss import ALPHAS, PLAYERS, save_json, wilson, write_csvs
from training_runtime import atomic_text

PHASE_A = ROOT / "experiment_bat/20261127_wthor_history_5_blend_disc_loss"
BASE_SHA256 = "934628feb024c0fe2fec160705cf2d6527dbfa534d9800f07859c8c2b4a4de8e"
EXTRA_ALPHAS = {"D0.9": .9, "D0.95": .95}
PLAYERS_28 = [*PLAYERS, *EXTRA_ALPHAS]
CHOICES_SUBDIR = "d_alpha_090_095"
RESULTS_28_SHA256 = "102b39c71c25869d16b7ebaeaf17f927c07ba976cdf835e2fcac0d0955421214"
A_ALPHA = {"A0.7": .7, "A0.9": .9}
EXCLUDED_PLAYER = "D0.95"
SELECTED_ADDITIONS = {"D0.9": .9, **A_ALPHA}
SELECTED_PLAYERS = [*PLAYERS, *SELECTED_ADDITIONS]
SELECTED_CHOICES = "a_alpha_070_090"
MIN_AVAILABLE = 12 * 1024**3
DATASETS = ["wthor_val_100k", "wthor_100k", "wthor_loss_ge_2", *["quest_" + band for band in BANDS]]


def compare_scores(engine, logits, valid, alpha):
    engine = np.where(valid, engine, 0).astype(np.float64)
    logits = np.where(valid, logits, 0).astype(np.float64)
    return np.argmax(np.where(valid, (1 - alpha) * engine + alpha * logits, -np.inf), axis=1)


def phase_a_scores(base, cohorts, identity, loss_proof, level):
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
    column = (21, 1).index(level)
    database = base / "new_engine.sqlite3"
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        require(db.execute("SELECT signature FROM identity").fetchone() == (signature(identity),),
                "Phase A search cache identity differs")
        for ix, value in db.execute("SELECT state,result FROM search WHERE kind=?", (f"hint{level}",)):
            vector = np.frombuffer(value, dtype="<f4")
            require(np.array_equal(np.isfinite(vector), (legal[ix] & BITS) != 0), "cached legal mask differs")
            scores[ix, column] = vector
            ready[ix, column] = True
    require(ready[:, column].all(), f"L{level} cache is incomplete; no new searches started")
    return scores[:, column], legal, cohort_ix


def store_choices(base, stage, cohort, result, engine, legal, loss_ref, series, additions, choices_subdir):
    key = cohort.name
    base_path = base / result.get("choices_subdir", "") / (key + "_choices.npz")
    logits_path = base / (key + "_history_logits.npy")
    receipt = read(logits_path.with_suffix(".json"))
    require(receipt["history_sha256"] == digest(cohort.history)
            and receipt["models_sha256"] == result["identity"]["model_sha256"], f"neural cache identity differs: {key}")
    with np.load(base_path, allow_pickle=False) as saved:
        old = dict(saved)
    np.testing.assert_array_equal(old["indices"], cohort.source_indices)
    np.testing.assert_array_equal(old["game_ids"], cohort.game_ids)
    names = result["player_order"]
    require(old["predictions"].shape == (len(cohort.records), len(names)), f"wrong base shape: {key}")
    logits_index = {"A": 0, "D": 1}[series]
    logits = np.load(check_file(logits_path, receipt["sha256"]), mmap_mode="r", allow_pickle=False)[logits_index]
    valid = (legal[:, None] & BITS) != 0
    require(np.isfinite(engine[valid]).all() and np.isfinite(logits[valid]).all() and valid.any(axis=1).all(),
            f"non-finite legal logits or engine values: {key}")
    endpoint = result["series"][series][1]
    checks = {**{f"{series}{alpha:.1f}": alpha for alpha in ALPHAS}, endpoint: 1.}
    for name, alpha in checks.items():
        j = names.index(name)
        actual = compare_scores(engine, logits, valid, alpha)
        np.testing.assert_array_equal(actual, old["predictions"][:, j], err_msg=f"Phase A reproduction: {key}, {name}")
        if loss_ref is not None:
            np.testing.assert_array_equal(np.nanmax(loss_ref, axis=1) - loss_ref[np.arange(len(actual)), actual],
                                          old["losses"][:, j], err_msg=f"Phase A loss reproduction: {key}, {name}")
    extra = np.column_stack([compare_scores(engine, logits, valid, alpha) for alpha in additions.values()]).astype(np.int8)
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
        for j, name in enumerate(additions):
            hits, exact_hits = int(allowed[:, j].sum()), int(exact[:, j].sum())
            stats[name] = dict(positions=n, hits=hits, top1=hits/n, wilson95=wilson(hits, n),
                               exact_hits=exact_hits, exact_top1=exact_hits/n)
    if series == "A":
        archived = base / "a_alpha_090" / base_path.name
        columns_in_archive = [*range(len(names)), len(names) + list(additions).index("A0.9")]
        if archived.is_file():
            with np.load(archived, allow_pickle=False) as saved:
                for field, values in old.items():
                    comparable = values[:, columns_in_archive] if values.ndim == 2 else values
                    np.testing.assert_array_equal(comparable, saved[field],
                                                  err_msg=f"original A0.9 evaluation differs: {key}/{field}")
        excluded = names.index(EXCLUDED_PLAYER)
        for field in ("predictions", "losses", "hits", "exact_hits"):
            if field in old:
                old[field] = np.delete(old[field], excluded, axis=1)
    np.savez_compressed(stage / choices_subdir / base_path.name, **old)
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
        *(["2026年11月30日のユーザー指示に基づき、レベル21-通常モデルのα=0.7と0.9を追加し、レベル1-石損モデルのα=0.95を集計対象から外しました。"]
          if "A" in result["series_additions"] else []),
        "左側の方策を1−α乗、右側をα乗して掛け合わせます。",
        "[評価集合・再現手順](../../Egaroucid/src/tools/policy_network_human_like_ai/50_rating_vs_human_match/README.md)", "",
        "## 着手一致率（%）", "",
        "各セルは対称性込みTop-1／完全一致Top-1です。WTHOR石損2+は94,189局面、ほかは各100,000局面です。",
        "Qの数字はクエストのレート帯の下限です。帯の幅は200で上限は含みません。", "",
        row(["方策", *aliases]), "|---" + "|---:" * len(aliases) + "|",
    ]
    for n in names:
        lines.append(row([policy_name(n), *[f"{100*groups[k][n]['top1']:.2f}/{100*groups[k][n]['exact_top1']:.2f}" for k in DATASETS]]))
    lines.extend(["", "## L21基準の平均石損（石／着手）", "",
                  "固定のクエスト7帯各10,000局面で、L21の最善手と各方策の選択手の評価値の差を平均しました。", "",
                  row(["方策", "平均石損", "標準誤差"]), "|---|---:|---:|"])
    for n in names:
        lines.append(row([policy_name(n), f"{losses[n]['mean_disc_loss']:.5f}", f"{losses[n]['standard_error']:.5f}"]))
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
            lines.append(row([policy_name(n), f"{100*r['top1']:.2f}", interval, f"{100*r['exact_top1']:.2f}"]))
        lines.append("")
    lines.append("[結果JSON](results.json) · [着手一致率CSV](agreement.csv) · [平均石損CSV](mean_loss.csv) · [26方策版JSON](results_26.json)")
    if "A" in result["series_additions"]:
        lines.append("[28方策版JSON](results_28.json) · [28方策版の図](figures_28/)")
    atomic_text(path, "\n".join(lines) + "\n")


def run(base, *, add_a=False):
    series = "A" if add_a else "D"
    additions = A_ALPHA if add_a else EXTRA_ALPHAS
    names = PLAYERS_28 if add_a else PLAYERS
    level = 21 if add_a else 1
    choices_subdir = SELECTED_CHOICES if add_a else CHOICES_SUBDIR
    prior_count = len(names)
    prior_hash = RESULTS_28_SHA256 if add_a else BASE_SHA256
    published = base / "results.json"
    archive = base / f"results_{prior_count}.json"
    pristine = check_file(archive if archive.is_file() else published, prior_hash)
    if not add_a and published.is_file():
        require(read(published)["player_order"] in (PLAYERS, PLAYERS_28),
                "write the historical reproduction to a separate Phase A copy")
    result = read(pristine)
    identity = result["identity"]
    require(result["player_order"] == names and identity["limit"] is None, "wrong Phase A result")
    stage = base / f"_{series.lower()}_alpha_staging"
    (stage / choices_subdir).mkdir(parents=True, exist_ok=True)
    loss_id, proof, frozen_sample = loss_sample()
    cohorts = {c.name: c for c in wthor_cohorts(None)}
    loss_maps = {}
    for c, loss_indices in quest_cohorts(None, loss_id, frozen_sample):
        cohorts[c.name] = c
        if loss_indices is not None:
            loss_maps[c.name] = loss_indices
        print(f"[source] {c.name}: {len(c.records):,} verified rows", flush=True)
    require({n: c.source for n, c in cohorts.items()} == identity["source"], "Phase A cohort proofs differ")
    engine, legal, keys = phase_a_scores(base, cohorts.values(), identity, proof, level)
    frozen = np.load(LOSS / "scores.npy", mmap_mode="r", allow_pickle=False)
    losses = {}
    started = time.monotonic()
    for i, (key, c) in enumerate(cohorts.items(), 1):
        ix = keys[key]
        frozen_scores = frozen[loss_maps[key]] if key in loss_maps else None
        hint = engine[ix] if frozen_scores is None else frozen_scores[:, (21, 1).index(level)]
        data = store_choices(base, stage, c, result, hint, legal[ix],
                             None if frozen_scores is None else frozen_scores[:, 0],
                             series, additions, choices_subdir)
        if frozen_scores is None:
            result["agreement"][key].update(data)
        else:
            losses[key.removeprefix("mean_loss_")] = data
        eta = (time.monotonic() - started) * (len(cohorts) - i) / i
        print(f"[score] {i}/{len(cohorts)} {key} | ETA {eta:.0f}s", flush=True)
    del engine, legal, cohorts, frozen_sample
    cube = np.stack([losses[b] for b in BANDS]).astype(np.float64)
    n = cube.shape[1]
    for j, player in enumerate(additions):
        values = cube[:, :, j]
        result["mean_loss"][player] = dict(positions=values.size, mean_disc_loss=float(values.mean()),
                                          standard_error=float(np.sqrt(values.var(axis=1, ddof=1).sum() / n) / len(BANDS)),
                                          by_band={band: float(values[i].mean()) for i, band in enumerate(BANDS)})
    if add_a:
        for roster in (*result["agreement"].values(), result["mean_loss"]):
            del roster[EXCLUDED_PLAYER]
    series_additions = {"D": ["D0.9"], "A": list(A_ALPHA)} if add_a else {"D": list(EXTRA_ALPHAS)}
    result.update(player_order=SELECTED_PLAYERS if add_a else PLAYERS_28,
                  series_additions=series_additions,
                  choices_subdir=choices_subdir)
    result["a_extension" if add_a else "extension"] = {
        "approved_date": "2026-11-30" if add_a else "2026-11-28", "alphas": additions,
        "base_results_sha256": prior_hash, "new_engine_searches": 0, "new_nn_inferences": 0}
    if add_a:
        result["a_extension"]["excluded_player"] = EXCLUDED_PLAYER
    save_json(stage / "results.json", result)
    write_csvs(stage, result)
    write_tables(stage / "results_tables.md", result)
    render(stage, result)
    if not archive.is_file():
        temporary = archive.with_suffix(".json.tmp")
        shutil.copyfile(pristine, temporary)
        os.replace(temporary, archive)
    figures_archive = base / f"figures_{prior_count}"
    if not figures_archive.exists():
        temporary_figures = stage / figures_archive.name
        shutil.copytree(base / "figures", temporary_figures, dirs_exist_ok=True)
        os.replace(temporary_figures, figures_archive)
    for directory in ("figures", choices_subdir):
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
    parser.add_argument("--update-a-series", action="store_true", help="Add A0.7 and A0.9, and exclude D0.95")
    args = parser.parse_args()
    require(psutil.virtual_memory().available >= MIN_AVAILABLE + 4 * 1024**3,
            "less than 16 GiB currently free for cached evaluation")
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    threading.Thread(target=guard_memory, daemon=True).start()
    print("[source] Checking frozen cohorts and cached scores, no new searches or inference; ETA after cache load.", flush=True)
    run(args.output, add_a=args.update_a_series)
