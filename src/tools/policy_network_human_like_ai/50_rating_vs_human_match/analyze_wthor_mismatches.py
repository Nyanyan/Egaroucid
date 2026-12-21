"""Reproduce WTHOR agreement and describe misses in the seed-613 sample."""
import argparse
from collections import Counter, defaultdict
import csv
from importlib import import_module
import json
from pathlib import Path

import numpy as np

from history_blend_data import EXPERIMENTS, check_file, digest, read, require
from policy_accuracy import TRANSFORM_MAPS, equivalent_policy_mask, transform_bitboards
from policy_data import calc_legal_batch
from prepare_mistake_test_data import read_test_records
from board_replay import bit_counts
from wthor_dataset import file_sha256

HERE = Path(__file__).resolve().parent
OUTPUT = EXPERIMENTS / "20261202_wthor_mismatch_analysis"
BLEND = EXPERIMENTS / "20261127_wthor_history_5_blend_disc_loss"
PREPARED = EXPERIMENTS / "20261127_wthor_policy_history_5_full/prepared"
OLD = EXPERIMENTS / "20261020_wthor_move_variation"
OLD_PREDICTIONS = (EXPERIMENTS / "20261016_gpw_add_zebra/selected14/human_agreement"
                   / "wthor_100k_predictions.npz")
LOSSES = HERE.parent / "20_test_with_wthor/output/mistake_test_20261005/datasets"
SAMPLE_SIZE = 100_000
BINS = [(0, 0), (1, 1), (2, 3), (4, 5), (6, 9), (10, 19), (20, 128)]
PHASES = [("opening", 1, 20), ("midgame", 21, 40), ("endgame", 41, 60)]
MOVE_BITS = np.uint64(1) << np.arange(64, dtype=np.uint64)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def verified_test(manifest_source):
    directory = Path(manifest_source["directory"])
    manifest = read(check_file(directory / "manifest.json", manifest_source["manifest_sha256"]))
    for entry in manifest["files"]:
        if entry["path"].startswith("test/"):
            check_file(directory / entry["path"], entry["sha256"])
    return read_test_records(directory / "test")


def load_agreement(records, game_ids, indices):
    original = np.load(BLEND / "wthor_100k_choices.npz", allow_pickle=False)
    results = read(BLEND / "results.json")
    identity = read(BLEND / "identity.json")
    require(results["identity"] == identity, "29-policy provenance differs")
    choice_path = BLEND / results["choices_subdir"] / "wthor_100k_choices.npz"
    with original, np.load(choice_path, allow_pickle=False) as extended:
        for saved in (original, extended):
            np.testing.assert_array_equal(saved["indices"], indices)
            np.testing.assert_array_equal(saved["game_ids"], game_ids)
        for key, values in (("index", indices), ("records", records), ("game_ids", game_ids)):
            require(digest(values) == identity["source"]["wthor_100k"][key + "_sha256"],
                    f"WTHOR sample identity differs for {key}")
        legal = calc_legal_batch(records["player"], records["opponent"])
        mask = equivalent_policy_mask(records["player"], records["opponent"], records["policy"])
        pred = extended["predictions"]
        require(pred.shape == (len(records), len(results["player_order"])), "invalid shape")
        require(np.all((pred >= 0) & (pred < 64)), "invalid model policy")
        require(np.all((legal[:, None] & MOVE_BITS[pred]) != 0), "illegal model policy")
        hits = mask[np.arange(len(records))[:, None], pred]
        exact = pred == records["policy"][:, None]
        np.testing.assert_array_equal(hits, extended["hits"])
        np.testing.assert_array_equal(exact, extended["exact_hits"])
        names = results["player_order"]
        original_names = read(BLEND / "results_26.json")["player_order"]
        columns = [names.index(name) for name in original_names]
        for field in ("predictions", "hits", "exact_hits"):
            np.testing.assert_array_equal(original[field], extended[field][:, columns])
        candidates = []
        for col, name in enumerate(names):
            count, exact_count = int(hits[:, col].sum()), int(exact[:, col].sum())
            saved = results["agreement"]["wthor_100k"][name]
            require((saved["positions"], saved["hits"], saved["exact_hits"])
                    == (len(records), count, exact_count), f"agreement differs for {name}")
            if name.startswith("A") or name in ("L21", "normal_h5"):
                alpha = {"L21": 0., "normal_h5": 1.}.get(name)
                candidates.append(dict(alpha=float(name[1:]) if alpha is None else alpha,
                                       policy=name, rows=len(records), hits=count,
                                       fraction=count / len(records), exact_hits=exact_count))
        best = max(candidates, key=lambda row: row["hits"])
        col = names.index(best["policy"])
        return pred[:, col].copy(), hits[:, col], best, sorted(candidates, key=lambda r: r["alpha"])


def grouping_keys(records, predicted, rotate):
    """Map both moves through every transform attaining the same minimum board."""
    player, opponent = records["player"], records["opponent"]
    human = records["policy"].copy()
    model = predicted.copy()
    cp, co = player.copy(), opponent.copy()
    for transform in TRANSFORM_MAPS[1:]:
        tp, to = transform_bitboards(player, transform), transform_bitboards(opponent, transform)
        tied = (tp == cp) & (to == co)
        if rotate:
            better = (tp < cp) | ((tp == cp) & (to < co))
        else:
            better = np.zeros(len(records), dtype=bool)
        th, tm = transform[records["policy"]], transform[predicted]
        human = np.where(better, th, np.where(tied, np.minimum(human, th), human))
        model = np.where(better, tm, np.where(tied, np.minimum(model, tm), model))
        cp, co = np.where(better, tp, cp), np.where(better, to, co)
    return zip(cp.tolist(), co.tolist(), records["color"].tolist()), human, model


def move_variation(records, predicted, rotate=False):
    keys, human, model = grouping_keys(records, predicted, rotate)
    groups = defaultdict(list)
    for row, key in enumerate(keys):
        groups[key].append(row)
    observed = np.empty(len(records), dtype=np.int32)
    distinct = np.empty(len(records), dtype=np.int8)
    modal = np.zeros(len(records), dtype=bool)
    varied_model = np.zeros(len(records), dtype=bool)
    groups_first = []
    for rows in groups.values():
        groups_first.append(rows[0])
        counts = Counter(human[rows])
        most = max(counts.values())
        observed[rows] = len(rows)
        distinct[rows] = len(counts)
        modal[rows] = [counts[choice] == most for choice in model[rows]]
        varied_model[rows] = len(set(model[rows])) >= 2
    return dict(observed=observed, distinct=distinct, modal=modal, varied_model=varied_model,
                first=np.array(groups_first, dtype=int))


def variation_summary(analysis, misses, require_varied):
    eligible = analysis["observed"] >= 3
    if require_varied:
        eligible = eligible & (analysis["distinct"] >= 2)
    selected = eligible & misses
    n_miss, n_selected = int(misses.sum()), int(selected.sum())
    n_modal = int((analysis["modal"] & selected).sum())
    first = analysis["first"]
    return dict(rows=len(misses), misses=n_miss, eligible_rows=int(eligible.sum()),
                eligible_boards=int(eligible[first].sum()), miss_eligible=n_selected,
                modal_miss_eligible=n_modal, eligible_fraction_of_misses=ratio(n_selected, n_miss),
                modal_fraction_of_eligible_misses=ratio(n_modal, n_selected),
                modal_fraction_of_misses=ratio(n_modal, n_miss),
                eligible_boards_with_multiple_model_choices=int(
                    (eligible & analysis["varied_model"])[first].sum()))


def record_multiset(records):
    fields = ["player", "opponent", "color", "policy"]
    compact = np.empty(len(records), dtype=[(name, records.dtype[name]) for name in fields])
    for name in fields:
        compact[name] = records[name]
    return np.sort(compact)


def legacy_variation(records):
    old_summary = read(OLD / "summary.json")
    expected = read(OLD / "alpha08_misses_boards_seen_at_least3_modal_choice.json")
    with np.load(check_file(OLD_PREDICTIONS, old_summary["source_sha256"]),
                 allow_pickle=False) as saved:
        old_records = saved["records"]
        np.testing.assert_array_equal(record_multiset(old_records), record_multiset(records))
        col = saved["model_names"].tolist().index("alpha_0.8")
        pred = saved["predicted_policies"][:, col]
        misses = (saved["symmetry_target_masks"] & MOVE_BITS[pred]) == 0
        recomputed = equivalent_policy_mask(old_records["player"], old_records["opponent"], old_records["policy"])
        np.testing.assert_array_equal(misses, ~recomputed[np.arange(len(pred)), pred])
        require(int(misses.sum()) == old_summary["alpha08_miss_rows"], "legacy missed count differs")
        exact = move_variation(old_records, pred)
        dihedral = move_variation(old_records, pred, rotate=True)
        prior = variation_metrics(exact, dihedral, misses)
        require(prior["legacy_definition"]["miss_eligible"] == expected["total"]["mismatch_rows"]
                and prior["legacy_definition"]["modal_miss_eligible"] == expected["total"]["top1_rows"],
                "legacy modal counts differ")
        return prior


def variation_metrics(exact, dihedral, misses):
    return dict(legacy_definition=variation_summary(exact, misses, require_varied=False),
                exact_varied=variation_summary(exact, misses, require_varied=True),
                dihedral_varied=variation_summary(dihedral, misses, require_varied=True))


def human_loss_data(population, ids, source):
    counts = read(LOSSES / "dataset_counts.json")
    require(counts["source"] == source and counts["analysis"]["identity"]["level"] == 10,
            "human loss data source differs")
    losses = np.fromfile(check_file(LOSSES / "source_test.losses", counts["source_loss_sha256"]), dtype="u1")
    require(len(losses) == len(population) == counts["source_positions"], "loss alignment differs")
    np.testing.assert_array_equal(np.bincount(losses, minlength=129), counts["loss_histogram"])
    path = LOSSES / "WTHOR_1977_2024_MISS_2/test/0000000.dat"
    indices = np.flatnonzero(losses >= 2)
    require(len(indices) == 94_189, "historical >=2 subset count differs")
    np.testing.assert_array_equal(indices, np.fromfile(path.with_suffix(".source_indices"), dtype="<u8"))
    np.testing.assert_array_equal(population[indices], np.fromfile(path, dtype=population.dtype))
    np.testing.assert_array_equal(ids[indices], np.fromfile(path.with_suffix(".game_ids"), dtype="<u8"))
    np.testing.assert_array_equal(losses[indices], np.fromfile(path.with_suffix(".losses"), dtype="u1"))
    return losses, counts


def distribution(label, losses):
    rows = []
    for lower, upper in BINS:
        count = int(np.count_nonzero((lower <= losses) & (losses <= upper)))
        rows.append(dict(group=label, lo=lower, hi=upper, count=count, rows=len(losses),
                         fraction=ratio(count, len(losses))))
    return dict(group=label, rows=len(losses), mean=float(np.mean(losses)), median=float(np.median(losses)),
                bins=rows)


def move_summary(name, played_lo, played_hi, allowed, hits, human, exact, dihedral):
    miss = allowed & ~hits
    low, high = int((miss & (human < 2)).sum()), int((miss & (human >= 2)).sum())
    count, agree, mismatched = int(allowed.sum()), int((allowed & hits).sum()), int(miss.sum())
    row = dict(period=name, played_lo=played_lo, played_hi=played_hi,
               next_move_lo=played_lo + 1, next_move_hi=played_hi + 1, rows=count, hits=agree,
               agreement_fraction=ratio(agree, count), misses=mismatched, human_0_1=low, human_ge_2=high,
               human_0_1_fraction_of_misses=ratio(low, mismatched),
               human_ge_2_fraction_of_misses=ratio(high, mismatched))
    for key, data in (("exact", exact), ("dihedral", dihedral)):
        diverse = data["distinct"] > 1
        qualifying = diverse & (data["observed"] >= 3)
        used = int(np.count_nonzero(allowed & diverse))
        diverse_misses = int(np.count_nonzero(miss & qualifying))
        row.update({key + "_varied_rows": used, key + "_varied_fraction": ratio(used, count),
                    key + "_qualifying_misses": diverse_misses,
                    key + "_qualifying_fraction_of_misses": ratio(diverse_misses, mismatched)})
    return row


def summarize(records, predicted, hits, human):
    misses = ~hits
    exact = move_variation(records, predicted)
    dihedral = move_variation(records, predicted, rotate=True)
    groups = [distribution("all", human), distribution("match", human[hits]),
              distribution("miss", human[misses])]
    thresholds = []
    for x in (2, 4, 6, 10):
        all_count, miss_count = int((human >= x).sum()), int(((human >= x) & misses).sum())
        total, total_miss = len(records), int(misses.sum())
        a, b = all_count / total, miss_count / total_miss
        thresholds.append(dict(threshold=x, all_count=all_count, all_rows=total, all_fraction=a,
                               miss_count=miss_count, miss_rows=total_miss, miss_fraction=b,
                               enrichment=b / a))
    categories = []
    for key, data in (("exact", exact), ("dihedral", dihedral)):
        qualifying = (data["observed"] >= 3) & (data["distinct"] >= 2)
        n_miss = int(misses.sum())
        selections = [("human_ge_2", (human >= 2) & misses),
                      ("human_0_1_varied", (human < 2) & qualifying & misses),
                      ("other", (human < 2) & ~qualifying & misses)]
        for label, select in selections:
            n = int(select.sum())
            categories.append(dict(grouping=key, category=label, count=n, misses=n_miss,
                                   fraction=n / n_miss))
    played = bit_counts((records["player"] | records["opponent"]).copy()) - 4
    require(np.all((0 <= played) & (played < 60)), "invalid WTHOR move number")
    by_move = [move_summary("move", x, x, played == x, hits, human, exact, dihedral)
               for x in range(60)]
    by_phase = [move_summary(name, start - 1, end - 1, (start - 1 <= played) & (played < end),
                             hits, human, exact, dihedral)
                for name, start, end in PHASES]
    return dict(variation=variation_metrics(exact, dihedral, misses),
                human_loss=groups, thresholds=thresholds, miss_categories=categories,
                by_move=by_move, by_phase=by_phase), played, exact, dihedral


def run(args):
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    manifest = read(PREPARED / "manifest.json")
    source = manifest["identity"]["sources"]["original"]
    population, ids = verified_test(source)
    indices = np.sort(np.random.default_rng(613).choice(len(population), SAMPLE_SIZE, replace=False))
    records, game_ids = population[indices], ids[indices]
    predicted, hits, best, candidates = load_agreement(records, game_ids, indices)
    print(f"Verified {len(records):,} rows and all 29 policies. Best alpha={best['alpha']}: "
          f"{best['hits']:,} hits.", flush=True)
    losses, counts = human_loss_data(population, ids, source)
    summary, played, exact, dihedral = summarize(records, predicted, hits, losses[indices])
    summary.update(selected=best, candidates=candidates, legacy=legacy_variation(records),
                   alignment=dict(population_rows=len(population), sample_rows=len(records),
                                  sample_game_ids=len(np.unique(game_ids)),
                                  sample_matching_source_records=len(records),
                                  sample_matching_source_policies=len(records),
                                  sample_index_sha256=digest(indices), sample_records_sha256=digest(records),
                                  sample_game_ids_sha256=digest(game_ids),
                                  full_points_ge_2=int((losses >= 2).sum()),
                                  population_board_manifest_sha256=source["manifest_sha256"],
                                  source_human_loss_sha256=counts["source_loss_sha256"],
                                  latest_choices_sha256=file_sha256(BLEND / read(BLEND / "results.json")[
                                      "choices_subdir"] / "wthor_100k_choices.npz"),
                                  reference_human_loss_config=counts["analysis"]["configuration"]))
    if not args.aggregate_only:
        evaluator = import_module("wthor_mismatch_l10")
        model, origins, details = evaluator.evaluate(
            args, population, ids, indices, predicted, hits, losses, counts)
        result_rows = evaluator.summarize_model_loss(losses[indices][~hits], model[~hits])
        summary.update(model_loss=result_rows, model_loss_provenance=details)
        write_csv(directory / "model_loss_distribution.csv", result_rows["distribution"]["bins"])
        write_csv(directory / "model_vs_human_loss.csv", result_rows["comparison"])
        np.savez_compressed(directory / "sample_analysis.npz", source_indices=indices, game_ids=game_ids,
                            records=records, model_policy=predicted, hits=hits, played=played,
                            human_loss=losses[indices], model_loss=model, model_loss_origin=origins,
                            exact_observations=exact["observed"], exact_distinct=exact["distinct"],
                            exact_modal=exact["modal"], dihedral_observations=dihedral["observed"],
                            dihedral_distinct=dihedral["distinct"], dihedral_modal=dihedral["modal"])
    write_json(directory / "results.json", summary)
    for filename, rows in (("alpha_candidates", summary["candidates"]),
                           ("move_variation", [dict(model=model, grouping=group, **row)
                                               for model, values in (("history_5", summary["variation"]),
                                                                     ("legacy", summary["legacy"]))
                                               for group, row in values.items()]),
                           ("human_loss_distribution", [row for group in summary["human_loss"]
                                                        for row in group["bins"]]),
                           ("human_loss_summary", [{k: v for k, v in row.items() if k != "bins"}
                                                   for row in summary["human_loss"]]),
                           ("thresholds", summary["thresholds"]), ("miss_categories", summary["miss_categories"]),
                           ("by_move", summary["by_move"]), ("by_phase", summary["by_phase"])):
        write_csv(directory / (filename + ".csv"), rows)
    print(f"Saved verified statistics in {directory}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Skip the model's L10 scoring. Use a separate output for this preliminary run.")
    parser.add_argument("--score-limit", type=int,
                        help="Score at most this many additional board/move pairs, then stop before aggregation.")
    args = parser.parse_args()
    if args.workers < 1 or (args.score_limit is not None and args.score_limit < 1):
        parser.error("workers and score-limit must be positive")
    run(args)
