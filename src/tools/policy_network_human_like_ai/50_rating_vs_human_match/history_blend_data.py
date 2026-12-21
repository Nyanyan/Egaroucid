"""Reconstruct the frozen paper and mean-loss cohorts with real game history."""

from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EXPERIMENTS = ROOT / "experiment_bat"
CAMPAIGN = EXPERIMENTS / "20261016_gpw_add_zebra" / "followup21"
PAPER = CAMPAIGN / "human_agreement"
QUEST = CAMPAIGN / "quest_all_100k"
VAL = EXPERIMENTS / "20261021_wthor_validation_100k"
LOSS = EXPERIMENTS / "20261116_quest_band_10k_all_models_l21" / "results"
TRAINING = EXPERIMENTS / "20261127_wthor_policy_history_5_full"
BANDS = tuple(f"{low}-{low + 200}" for low in range(800, 2200, 200))
LEVELS = (1, 2, 3, 5, 9, 13, 17, 21)
BITS = np.uint64(1) << np.arange(64, dtype=np.uint64)
STATE_DTYPE = np.dtype([("black", "<u8"), ("white", "<u8"), ("side", "i1")])

for name in (".", "00_data_processing", "10_train_policy_network", "30_blend_with_egaroucid", "40_test_strength"):
    sys.path.insert(0, str(HERE.parent / name))

from pipeline_common import load_manifest
from policy_accuracy import equivalent_policy_mask
from policy_history_data import pack_histories
from wthor_dataset import file_sha256

read_ordered_games = import_module("05_prepare_policy_history").read_ordered_games


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(rows):
    return sha256(rows.tobytes()).hexdigest()


def check_file(path, expected):
    require(file_sha256(path) == expected, f"source checksum differs: {path}")
    return path


def paper_proof(folder):
    proof = read(folder / "validation.json")
    require(proof["status"] == "passed", f"unverified paper campaign: {folder}")
    identity = read(check_file(folder / "identity.json", proof["identity_sha256"]))
    return proof, identity


def prediction_path(folder, name, proof):
    filename = name + "_predictions.npz"
    expected = next(entry["sha256"] for entry in proof["prediction_files"] if entry["path"] == filename)
    return check_file(folder / filename, expected)


def states_of(records):
    keys = np.empty(len(records), STATE_DTYPE)
    black = records["color"] == 0
    keys["black"] = np.where(black, records["player"], records["opponent"])
    keys["white"] = np.where(black, records["opponent"], records["player"])
    keys["side"] = records["color"]
    return keys


def map_states(keys, pool):
    ix = np.searchsorted(pool, keys)
    found = ix < len(pool)
    found[found] &= pool[ix[found]] == keys[found]
    return ix, found


def native_names():
    return [f"egaroucid_l{level}" if level != 21 else "alpha_0.0" for level in LEVELS]


def native_columns(names, predictions):
    names = list(names)
    native = np.full((len(predictions), len(LEVELS)), -1, dtype=np.int8)
    for j, name in enumerate(native_names()):
        if name in names:
            native[:, j] = predictions[:, names.index(name)]
    return native


@dataclass
class Cohort:
    name: str
    records: np.ndarray
    game_ids: np.ndarray
    source_indices: np.ndarray
    masks: np.ndarray
    native: np.ndarray
    history: np.ndarray
    source: dict


def board_population(path, expected_sha, splits):
    check_file(path / "manifest.json", expected_sha)
    manifest = load_manifest(path, "board_split")
    games = set()
    boards, ids = [], []
    for split in splits:
        samples, gids, group = read_ordered_games(path, manifest, split)
        require(not games.intersection(group), f"game IDs overlap splits: {path}")
        games.update(group)
        boards.append(samples)
        ids.append(gids)
    return np.concatenate(boards), np.concatenate(ids)


def make_cohort(name, population, ids, reference, indices, limit, source):
    require(indices.min() >= 0 and indices.max() < len(population) and len(np.unique(indices)) == len(indices),
            f"invalid source indices: {name}")
    np.testing.assert_array_equal(population[indices], reference["records"], err_msg=f"record identity: {name}")
    np.testing.assert_array_equal(ids[indices], reference["game_ids"], err_msg=f"game IDs: {name}")
    source.update(count=len(indices), index_sha256=digest(indices.astype("<i8")), records_sha256=digest(reference["records"]))
    source["game_ids_sha256"] = digest(reference["game_ids"])
    ix = indices[:limit]
    return Cohort(name, reference["records"][:limit], reference["game_ids"][:limit], ix,
                  reference["symmetry_target_masks"][:limit],
                  native_columns(reference["model_names"], reference["predicted_policies"][:limit]),
                  pack_histories(population, ids, ix, 5), source)


def wthor_cohorts(limit):
    proof, identity = paper_proof(PAPER)
    val_proof, val_id = paper_proof(VAL)
    trained = read(TRAINING / "prepared/manifest.json")
    source = trained["identity"]["sources"]["original"]
    ordinary = Path(source["directory"])
    boards, ids = board_population(ordinary, source["manifest_sha256"], ("test",))
    for name, indices_file in (("wthor_100k", "common_test"), ("wthor_loss_ge_2", "loss_ge_2")):
        name_id = next(x for x in identity["datasets"] if x["key"] == name)
        require(name_id["provenance"]["manifest_sha256"] == source["manifest_sha256"], f"WTHOR source: {name}")
        reference = prediction_path(PAPER, name, proof)
        entry = next(x for x in trained["files"] if x["path"] == indices_file + ".indices.npy")
        indices = np.load(check_file(TRAINING / "prepared" / entry["path"], entry["sha256"]), allow_pickle=False)
        require(digest(indices) == trained["splits"][indices_file]["verified_full_indices_sha256"], f"WTHOR indices: {name}")
        with np.load(reference, allow_pickle=False) as z:
            require(digest(z["records"]) == name_id["records_sha256"], f"paper records: {name}")
            if name == "wthor_100k":
                # The paper expanded its grouped histogram and attached a representative game ID
                # per board. Restore the original sampled rows before forming trajectory inputs.
                canonical = boards[indices]
                fields = ["player", "opponent", "color", "policy"]
                fields_dtype = np.dtype([(field, canonical.dtype.fields[field][0]) for field in fields])
                def multiset(samples):
                    keys = np.empty(len(samples), dtype=fields_dtype)
                    for field in fields:
                        keys[field] = samples[field]
                    return np.sort(keys)
                np.testing.assert_array_equal(multiset(canonical), multiset(z["records"]), err_msg="paper WTHOR sample multiplicity")
                archived = states_of(z["records"])
                unique, first, inverse = np.unique(archived, return_index=True, return_inverse=True)
                predicted = z["predicted_policies"]
                np.testing.assert_array_equal(predicted[first[inverse]], predicted, err_msg="grouped board predictions disagree")
                ix, found = map_states(states_of(canonical), unique)
                require(np.all(found), "WTHOR paper grouped states missing")
                masks = (equivalent_policy_mask(canonical["player"], canonical["opponent"], canonical["policy"]) * BITS).sum(axis=1)
                actual = {"records": canonical, "game_ids": ids[indices], "symmetry_target_masks": masks,
                          "model_names": z["model_names"], "predicted_policies": predicted[first[ix]]}
                evidence = {"reference": file_sha256(reference), "mapping": "original sampled rows; grouped paper board/label multiplicities verified"}
                yield make_cohort(name, boards, ids, actual, indices, limit, evidence)
            else:
                yield make_cohort(name, boards, ids, z, indices, limit, {"reference": file_sha256(reference)})
    boards, ids = board_population(ordinary, val_id["manifest_sha256"], ("val",))
    path = check_file(VAL / "wthor_val_100k_predictions.npz", val_proof["prediction_sha256"])
    with np.load(path, allow_pickle=False) as z:
        indices = z["source_indices"]
        require(digest(indices) == val_id["selected_indices_sha256"] and digest(z["records"]) == val_id["records_sha256"],
                "WTHOR validation does not match the published sample")
        np.testing.assert_array_equal(indices, np.sort(np.random.default_rng(613).choice(len(boards), 100_000, replace=False)))
        yield make_cohort("wthor_val_100k", boards, ids, z, indices, limit, {"reference": val_proof["prediction_sha256"]})


def loss_sample():
    identity, proof = read(LOSS / "identity.json"), read(LOSS / "verified.json")
    require(proof["status"] == "passed" and identity["rows"] == 70_000 and identity["bands"] == list(BANDS),
            "mean-loss sample is not the verified seven-by-ten-thousand cohort")
    for name in ("sample.npz", "states.npy", "row_to_state.npy", "scores.npy", "moves.npy"):
        check_file(LOSS / name, proof["output_hashes"][name])
    with np.load(LOSS / "sample.npz", allow_pickle=False) as saved:
        sample = dict(saved)
    for key, source_key in (("records", "sample_sha256"), ("global_source_rows", "source_row_sha256")):
        require(digest(sample[key]) == identity[source_key], f"mean-loss {key} identity changed")
    return identity, proof, sample


def quest_cohorts(limit, identity_loss, sample_loss):
    proof, identity = paper_proof(QUEST)
    state_ids = np.load(LOSS / "row_to_state.npy", allow_pickle=False)
    states = np.load(LOSS / "states.npy", allow_pickle=False)
    np.testing.assert_array_equal(states[state_ids], states_of(sample_loss["records"]))
    legacy_moves = np.load(LOSS / "moves.npy", allow_pickle=False)
    offset = 0
    for i, band in enumerate(BANDS):
        meta = identity["datasets"][i]
        name = "quest_" + band
        path = Path(meta["directory"])
        population, ids = board_population(path, meta["manifest_sha256"], meta["split_order"])
        reference = prediction_path(QUEST, name, proof)
        sample_path = check_file(QUEST / "samples" / (name + ".npz"), meta["sample_sha256"])
        with np.load(reference, allow_pickle=False) as z, np.load(sample_path, allow_pickle=False) as p:
            indices = z["source_row_indices"]
            for field in ("records", "source_row_indices", "game_ids", "original_splits", "symmetry_target_masks"):
                np.testing.assert_array_equal(z[field], p[field], err_msg=f"sample evidence: {name}/{field}")
            require(len(indices) == 100_000 and digest(indices) == meta["source_row_indices_sha256"], f"Quest index hash: {band}")
            np.testing.assert_array_equal(indices, np.sort(np.random.default_rng(meta["seed"]).choice(len(population), 100_000, replace=False)))
            yield make_cohort(name, population, ids, z, indices, limit, {"reference": file_sha256(reference)}), None
        rows = np.flatnonzero(sample_loss["band_ids"] == i)
        lidx = sample_loss["global_source_rows"][rows] - offset
        retained = np.isin(rows, sample_loss["old_to_new"])
        require(len(rows) == 10_000 and (lidx >= 0).all() and (lidx < len(population)).all()
                and np.isin(lidx[~retained], indices).all(), f"mean-loss cohort differs: {band}")
        np.testing.assert_array_equal(population[lidx], sample_loss["records"][rows])
        np.testing.assert_array_equal(ids[lidx], sample_loss["game_ids"][rows])
        ref = {"records": sample_loss["records"][rows], "game_ids": sample_loss["game_ids"][rows],
               "symmetry_target_masks": np.zeros(len(rows), dtype="<u8"),
               "model_names": identity_loss["deterministic_model_names"], "predicted_policies": legacy_moves[state_ids[rows]]}
        loss = make_cohort("mean_loss_" + band, population, ids, ref, lidx, limit,
                           {"reference": identity_loss["source_row_sha256"], "band": band})
        yield loss, state_ids[rows[:limit]]
        offset += len(population)
