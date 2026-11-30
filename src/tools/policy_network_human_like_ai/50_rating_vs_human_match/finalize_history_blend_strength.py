"""Finalize a history-policy XOT tournament and reproduce the paper's Elo figures."""

import argparse
import csv
import io
from pathlib import Path
import sys
import time

import numpy as np

from history_blend_data import BANDS, LEVELS, ROOT, digest, read
from history_blend_display import MODEL_LABELS, SERIES_LABELS, policy_name
from history_blend_extension import (
    A_ALPHA, BASE_SHA256, CHOICES_SUBDIR, EXCLUDED_PLAYER, EXTRA_ALPHAS, PHASE_A, PLAYERS_28,
    RESULTS_28_SHA256, SELECTED_ADDITIONS, SELECTED_CHOICES, SELECTED_PLAYERS,
)
from paper_campaign import DATASETS as PAPER_DATASETS, OUTPUT_STEMS, PAPER_CURVES, create_paper_figure
from disc_loss_label_layout import arrange_labels, inspect_layout, route_leaders
from label_editor import update_leader_line
from plot_rating_vs_human_match import save_figure
from run_history_blend_disc_loss import ALPHAS, PLAYERS, SERIES
from simultaneous_bands import METHOD, bootstrap_agreement, calibrate_tube

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "40_test_strength"))
from strength_elo_confidence import (
    DEFAULT_BOOTSTRAP_REPLICATES, DEFAULT_BOOTSTRAP_SEED, DEFAULT_CONFIDENCE,
    analyze_clustered_elos, default_worker_count, load_clustered_elo_data,
    write_clustered_elo_outputs,
)
from strength_tournament import atomic_write_json, atomic_write_text, sha256_file

DEFAULT_TOURNAMENT = ROOT / "experiment_bat/20261128_history_5_xot_round_robin"
AGREEMENT_DIR = PHASE_A
AGREEMENT_SHA256 = BASE_SHA256
DATASETS = {
    **PAPER_DATASETS,
    "wthor_val_100k": ("WTHOR 検証全体", 100_000),
    **{f"quest_{b}": (f"オセロクエスト [{b.replace('-', ', ')})", 100_000) for b in BANDS
       if f"quest_{b}" not in PAPER_DATASETS},
}
README_BEGIN = "<!-- history-5-xot-elo:begin -->"
README_END = "<!-- history-5-xot-elo:end -->"


def load_agreement(expanded, *, selected=False):
    published = AGREEMENT_DIR / "results.json"
    archive = AGREEMENT_DIR / "results_26.json"
    original = archive if archive.is_file() else published
    if sha256_file(original) != AGREEMENT_SHA256:
        raise ValueError("Saved agreement result differs from the verified 26-policy campaign")
    base = read(original)
    if not (expanded or selected):
        return base, original
    archived_28 = AGREEMENT_DIR / "results_28.json"
    previous = archived_28 if archived_28.is_file() else published
    if sha256_file(previous) != RESULTS_28_SHA256:
        raise ValueError("Saved agreement result differs from the verified 28-policy evaluation")
    agreement = read(previous)
    if (agreement.get("player_order") != PLAYERS_28 or agreement.get("series_additions") != {"D": list(EXTRA_ALPHAS)}
            or agreement.get("choices_subdir") != CHOICES_SUBDIR or agreement["identity"] != base["identity"]
            or agreement.get("extension", {}).get("alphas") != EXTRA_ALPHAS
            or agreement["extension"]["base_results_sha256"] != AGREEMENT_SHA256
            or any(agreement["mean_loss"][n] != base["mean_loss"][n] for n in PLAYERS)
            or any(agreement["agreement"][key][n] != base["agreement"][key][n] for key in DATASETS for n in PLAYERS)):
        raise ValueError("The expanded agreement result does not preserve the frozen 26-policy result")
    if not selected:
        return agreement, previous
    current = read(published)
    retained = set(SELECTED_PLAYERS) - A_ALPHA.keys()
    if (current["player_order"] != SELECTED_PLAYERS
            or current["series_additions"] != {"A": list(A_ALPHA), "D": ["D0.9"]}
            or current["choices_subdir"] != SELECTED_CHOICES or current["identity"] != agreement["identity"]
            or current["a_extension"] != {"approved_date": "2026-11-30", "alphas": A_ALPHA,
                                          "base_results_sha256": RESULTS_28_SHA256, "excluded_player": EXCLUDED_PLAYER,
                                          "new_engine_searches": 0, "new_nn_inferences": 0}
            or set(current["mean_loss"]) != set(SELECTED_PLAYERS)
            or set(current["agreement"]) != set(DATASETS)
            or any(set(current["agreement"][key]) != set(SELECTED_PLAYERS) for key in DATASETS)
            or any(current["mean_loss"][n] != agreement["mean_loss"][n] for n in retained)
            or any(current["agreement"][key][n] != agreement["agreement"][key][n] for key in DATASETS for n in retained)):
        raise ValueError("The selected agreement result differs from the approved policy list or frozen measurements")
    return current, published


def read_sources(output, expanded=False, *, selected=False):
    agreement, agreement_path = load_agreement(expanded, selected=selected)
    names = SELECTED_PLAYERS if selected else PLAYERS_28 if expanded else PLAYERS
    additions = SELECTED_ADDITIONS if selected else EXTRA_ALPHAS if expanded else {}
    reused = 17_550 if selected else 16_250 if expanded else 0
    pairs = len(names) * (len(names) - 1) // 2
    games = pairs * 50 * 2
    manifest = read(output / "strength_manifest.json")
    cfg = manifest["configuration"]
    roster = cfg["participants"]["history_roster"]
    expected_series = {key: list(ends) for key, ends in SERIES.items()}
    inputs = cfg["inputs"]
    engine = cfg["engine"]
    if (roster["names"] != names or roster["series"] != expected_series
            or roster.get("series_additions", {}) != additions
            or (reused and inputs.get("reused_reference", {}).get("reused_sets") != reused)
            or (selected and (inputs["reused_reference"].get("excluded_player") != EXCLUDED_PLAYER
                              or inputs.get("agreement_results_sha256") != sha256_file(agreement_path)))
            or roster["alphas"] != list(ALPHAS) or roster["formula"] != "pi0^(1-alpha)*pi1^alpha"
            or agreement["player_order"] != names or agreement["series"] != expected_series
            or agreement["alphas"] != [0., *ALPHAS, 1.]
            or set(agreement["agreement"]) != set(DATASETS)
            or cfg["policy_inference"]["history_plies"] != 5
            or engine["tt_reset"] != "after_every_game_clear_or_discard_process"
            or engine["hint_cache"] or engine["memory_hint_cache"]
            or engine["score_temperature"] != 1 or not engine["logit_blend"]
            or cfg["schedule"]["xot_seed"] != 57):
        raise ValueError("Tournament and agreement results use different policy conditions")
    model_hashes = [inputs[key]["sha256"] for key in ("policy_model", "history_mistakes_model")]
    engine_hash = agreement["identity"]["engine"]["Egaroucid_for_Console_7_8_1_SIMD.exe"]
    if (model_hashes != agreement["identity"]["model_sha256"]
            or inputs["egaroucid_executable"]["sha256"] != engine_hash):
        raise ValueError("Tournament and agreement results use different models or engine binary")
    progress_path = output / "strength_progress.json"
    if not progress_path.is_file():
        raise ValueError("No final tournament status yet; check console.log for the current progress")
    progress = read(progress_path)
    if (progress["experiment_id"] != manifest["experiment_id"] or progress["remaining_match_sets"] != 0
            or progress["completed_actual_games"] != games):
        raise ValueError(f"The {len(names)}-policy tournament must finish all {games:,} games first")
    data = load_clustered_elo_data(output)
    if (data.names != tuple(names) or not data.independent_pairs
            or len(data.pairs) != pairs or len(data.set_indices) != 50):
        raise ValueError(f"Expected {pairs} independent XOT pairs with 50 color-swapped sets each")
    return agreement, agreement_path, data


def curve_specs(additions=None):
    additions = additions or {}
    paths = {key: [left, *sorted([*[f"{key}{alpha:.1f}" for alpha in ALPHAS], *additions.get(key, ())],
                                key=lambda name: float(name[1:])), right]
             for key, (left, right) in SERIES.items()}
    paths["E"] = [f"L{level}" for level in LEVELS]
    shared = len(paths["A"]) - 1
    return {
        "A": dict(PAPER_CURVES["level21_normal"], names=paths["A"], label=SERIES_LABELS["A"],
                  indices=list(range(len(paths["A"])))),
        "B": dict(PAPER_CURVES["normal_level1"], names=paths["B"], label=SERIES_LABELS["B"]),
        "C": dict(PAPER_CURVES["normal_loss"], names=paths["C"], label=SERIES_LABELS["C"],
                  indices=list(range(shared, shared + len(paths["C"])))),
        "D": dict(names=paths["D"], label=SERIES_LABELS["D"], color="#6545A4", linestyle="--",
                  marker="v", source="level1_loss_h5", indices=list(range(len(paths["D"])))),
        "E": dict(PAPER_CURVES["egaroucid"], names=paths["E"]),
    }


def model_group(name):
    return {"L21": "A", "L1": "B", "normal_h5": "A", "loss_h5": "C"}.get(
        name, "E" if name.startswith("L") else name[0]
    )


def model_label(name):
    endpoints = {"L21": "α=0.0（Lv. 21）", "L1": "α=1.0\n（Lv. 1）",
                 **{name: f"α=1.0（{label}）" for name, label in MODEL_LABELS.items()}}
    if name in endpoints:
        return endpoints[name]
    return ("Lv. " if name.startswith("L") else "α=") + name[1:]


def decorate(dataset, annotations):
    if dataset["rows"][0]["dataset"] == "wthor_100k":
        best = max(r["hits"] for r in dataset["rows"])
        for row in dataset["rows"]:
            name = row["model"]
            if row["hits"] == best or name in {"L21", "normal_h5", "A0.8", *A_ALPHA}:
                annotation = annotations["wthor_100k/" + name]
                annotation.set_text(f"{annotation.get_text()}, {100 * row['accuracy']:.2f}%")


def build_plot_data(agreement, data, analysis):
    additions = agreement.get("series_additions", {})
    specs = curve_specs(additions)
    indices = {name: i for i, name in enumerate(data.names)}
    paths = {spec["source"]: spec["names"] for key, spec in specs.items() if key not in {"A", "C"}}
    paths["proposed"] = specs["A"]["names"] + specs["C"]["names"][1:]
    elo = analysis.bootstrap_elos
    rng = np.random.default_rng(DEFAULT_BOOTSTRAP_SEED)
    plot_data = {"models": list(data.names), "datasets": {}, "sources": {}, "series_additions": additions,
                 "confidence_bands": {"method": METHOD, "replicates": len(elo),
                                      "agreement_seed": DEFAULT_BOOTSTRAP_SEED,
                                      "scope": "per cohort and curve, jointly over Elo and position agreement; "
                                               "A and C calibrated together; independent study samples"}}
    started = time.monotonic()
    for i, (key, (label, count)) in enumerate(DATASETS.items(), 1):
        cohort = agreement["agreement"][key]
        choice_path = AGREEMENT_DIR / agreement.get("choices_subdir", "") / f"{key}_choices.npz"
        proof = agreement["identity"]["source"][key]
        with np.load(choice_path, allow_pickle=False) as z:
            hits = z["hits"]
            if (hits.shape != (count, len(data.names)) or hits.dtype != np.bool_
                    or digest(z["indices"]) != proof["index_sha256"]
                    or digest(z["game_ids"]) != proof["game_ids_sha256"]):
                raise ValueError(f"Agreement evaluation rows differ for {key}")
        rows = [{"dataset": key, "model": n, "positions": cohort[n]["positions"], "hits": cohort[n]["hits"],
                 "accuracy": cohort[n]["top1"], "elo": float(analysis.point_elos[j])}
                for j, n in enumerate(data.names)]
        counts = np.array([row["hits"] for row in rows])
        if (any(row["positions"] != count for row in rows) or not np.array_equal(counts, hits.sum(axis=0))
                or not np.array_equal(counts / count, [row["accuracy"] for row in rows])):
            raise ValueError(f"Agreement totals differ for {key}")
        agreement_draws = bootstrap_agreement(hits, len(elo), rng)
        point = np.column_stack((analysis.point_elos, counts / count))
        draws = np.stack((elo, agreement_draws), axis=2)
        bands = {}
        for family, names in paths.items():
            ix = [indices[n] for n in names]
            bands[family] = calibrate_tube(point[ix], draws[:, ix])
        plot_data["datasets"][key] = {"label": label, "rows": rows, "bands": bands}
        plot_data["sources"][choice_path.name] = sha256_file(choice_path)
        eta = (time.monotonic() - started) * (len(DATASETS) - i) / i
        print(f"[bands] {i}/{len(DATASETS)} {key} | ETA {eta:.0f}s", flush=True)
    return plot_data


def clear_single_leader_overlap(figure, annotations, issues):
    """Try nearby offsets for either label when one leader crosses text."""
    if len(issues["leader"]) != 1:
        return issues
    for name in issues["leader"][0]:
        label = annotations[name]
        x, y = label.xyann
        for step in (8, 16, 28):
            for dx, dy in ((0, 1), (0, -1), (-1, 0), (1, 0)):
                label.xyann = (x + dx * step, y + dy * step)
                update_leader_line(label)
                route_leaders(figure, annotations)
                candidate = inspect_layout(figure, annotations)
                if not any(candidate.values()):
                    return candidate
        label.xyann = (x, y)
        update_leader_line(label)
    route_leaders(figure, annotations)
    return inspect_layout(figure, annotations)


def render(output, plot_data):
    import matplotlib.pyplot as plt

    figures = output / "elo_figures"
    figures.mkdir(exist_ok=True)
    specs = curve_specs(plot_data.get("series_additions"))
    started = time.monotonic()
    for i, key in enumerate(plot_data["datasets"], 1):
        fig, annotations = create_paper_figure(plot_data, key, curves=specs, model_group=model_group,
                                              model_label=model_label, decorate=decorate, legend_loc="best")
        issues = arrange_labels(fig, annotations)
        for _ in range(2):
            if not issues["leader"]:
                break
            crossed = {name for name, _ in issues["leader"]}
            issues = arrange_labels(fig, annotations, fixed_keys=annotations.keys() - crossed)
        if issues["leader"]:
            movable = {name for pairing in issues["leader"] for name in pairing}
            issues = arrange_labels(fig, annotations, fixed_keys=annotations.keys() - movable)
        issues = clear_single_leader_overlap(fig, annotations, issues)
        stem = OUTPUT_STEMS.get(key, f"result-{key}")
        save_figure(fig, figures, stem, ("png", "pdf"), 300)
        plt.close(fig)
        atomic_write_json(figures / f"{stem}_layout.json", issues)
        total = len(plot_data["datasets"])
        eta = (time.monotonic() - started) * (total - i) / i
        print(f"[plot] {i}/{total} {key} | ETA {eta:.0f}s", flush=True)


def save_comparison(output, agreement, data, analysis, readme, markers):
    stats = {row["name"]: row for row in read(output / "strength_results.json")["summary"]}
    rows = []
    for n, elo, ci in zip(data.names, analysis.point_elos, analysis.intervals):
        loss = agreement["mean_loss"][n]
        rows.append(dict(policy=n, paired_wins=stats[n]["paired_set_win"],
                         paired_draws=stats[n]["paired_set_draw"], paired_losses=stats[n]["paired_set_loss"],
                         elo=float(elo), elo_ci95_low=ci.low, elo_ci95_high=ci.high,
                         mean_disc_loss=loss["mean_disc_loss"], disc_loss_se=loss["standard_error"]))
    rows.sort(key=lambda row: row["elo"], reverse=True)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(output / "elo_and_mean_disc_loss.csv", buffer.getvalue())
    table = [
        "| 方策 | 勝–分–敗（先後交換セット） | 推定 Elo | Elo 95%区間 | 平均石損 | 石損の標準誤差 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        name = policy_name(r["policy"])
        outcome = f"{r['paired_wins']}–{r['paired_draws']}–{r['paired_losses']}"
        table.append(f"| {name} | {outcome} | {r['elo']:.1f} | {r['elo_ci95_low']:.1f}–{r['elo_ci95_high']:.1f} | "
                     f"{r['mean_disc_loss']:.5f} | {r['disc_loss_se']:.5f} |")
    sets = len(data.pairs) * len(data.set_indices)
    description = [
        f"完了した{sets:,}セット（{2*sets:,}局）の実験IDは `{data.experiment_id}` です。",
        f"対局記録のSHA-256は `{data.raw_results_sha256}` です。",
        "平均石損と標準誤差は、前回のL21基準のクエスト70,000局面から集計した値です。",
    ]
    content = "\n".join([" ".join(description), "", *table])
    atomic_write_text(output / "elo_and_mean_disc_loss.md", content + "\n")
    if readme is not None:
        start, end = markers
        before, remainder = readme.read_text(encoding="utf-8").split(start)
        _, after = remainder.split(end)
        if start == "<!-- history-5-xot-elo-28:begin -->":
            historical = [line for line in table if not line.startswith(f"| {policy_name(EXCLUDED_PLAYER)} |")]
            content = "\n".join([" ".join(description), "", *historical])
        atomic_write_text(readme, f"{before}{start}\n\n{content}\n\n{end}{after}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_TOURNAMENT)
    parser.add_argument("--workers", type=int, default=default_worker_count())
    parser.add_argument("--update-readme", action="store_true")
    roster = parser.add_mutually_exclusive_group()
    roster.add_argument("--expanded", action="store_true", help="Analyze the historical 28-policy tournament")
    roster.add_argument("--selected", action="store_true", help="Analyze the 29 selected policies")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output_dir.resolve()
    readme = HERE / "README.md" if args.update_readme else None
    if (args.expanded or args.selected) and output == DEFAULT_TOURNAMENT.resolve():
        parser.error("Use the output directory for the selected tournament")
    agreement, agreement_path, data = read_sources(output, args.expanded, selected=args.selected)
    suffix = "-29" if args.selected else "-28" if args.expanded else ""
    markers = tuple(marker.replace("xot-elo", "xot-elo" + suffix) for marker in (README_BEGIN, README_END))
    if readme is not None:
        doc = readme.read_text(encoding="utf-8")
        start, end = markers
        if not (doc.count(start) == doc.count(end) == 1 and doc.index(start) < doc.index(end)):
            raise ValueError("README does not have a single Elo results section")
    print(f"[Elo] {len(data.names)} policies, {len(data.pairs)} pairs, {DEFAULT_BOOTSTRAP_REPLICATES:,} draws", flush=True)
    analysis = analyze_clustered_elos(data, bootstrap_replicates=DEFAULT_BOOTSTRAP_REPLICATES,
                                     bootstrap_seed=DEFAULT_BOOTSTRAP_SEED, confidence=DEFAULT_CONFIDENCE,
                                     workers=args.workers, progress=True)
    if not np.isclose(np.mean(analysis.point_elos), 1500, rtol=0, atol=1e-9):
        raise ValueError("Estimated Elo is not centered at 1500")
    write_clustered_elo_outputs(output, data, analysis, DEFAULT_BOOTSTRAP_REPLICATES,
                                DEFAULT_BOOTSTRAP_SEED, DEFAULT_CONFIDENCE)
    plot_data = build_plot_data(agreement, data, analysis)
    plot_data["experiment_id"] = data.experiment_id
    plot_data["sources"].update({"agreement_results.json": sha256_file(agreement_path),
                                 "strength_games.jsonl": data.raw_results_sha256,
                                 "strength_elo_bootstrap_replicates.csv":
                                     sha256_file(output / "strength_elo_bootstrap_replicates.csv")})
    render(output, plot_data)
    atomic_write_json(output / "elo_plot_data.json", plot_data)
    save_comparison(output, agreement, data, analysis, readme, markers)
    print(f"[complete] {output / 'elo_and_mean_disc_loss.md'}", flush=True)


if __name__ == "__main__":
    main()
