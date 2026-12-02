"""Recover paper L10 analyses and score only missing selected moves."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import os
import queue
import sys
import threading
import time

import numpy as np

from analyze_wthor_mismatches import EXPERIMENTS, check_file, digest, distribution, read, require, write_json
from board_replay import replay_games
from miss_analysis import AnalysisCache, default_engine, engine_identity, parse_analysis
from pipeline_common import iter_transcripts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "70_avg_disc_loss"))
from calculate_quest_selected_move_loss import SelectedRunner
from strength_engine import _close_windows_job, _create_windows_kill_job, available_memory_mib

KEY = np.dtype([("player", "<u8"), ("opponent", "<u8"), ("policy", "i1")])
MIN_RAM_MIB = 12 * 1024
QUEST_CACHE = EXPERIMENTS / "20261014_quest_wthor_disc_loss_comparison_l10"
PROTOCOL = "setboard; play saved model move; analyze; persistent warm TT, identical to Quest human analyze settings"


def move_keys(records, policies):
    keys = np.empty(len(records), dtype=KEY)
    for field in ("player", "opponent"):
        keys[field] = records[field]
    keys["policy"] = policies
    return keys


def memory_guard(reserve_mib=256):
    available = available_memory_mib()
    require(available is not None and available >= MIN_RAM_MIB + reserve_mib,
            f"Stopping to preserve 12 GiB of available RAM. Available: {available} MiB")
    return available


def replay_archive(population, ids, archived_losses, counts):
    settings = counts["analysis"]
    transcript_source = counts["transcript_source"]
    transcript_dir = Path(transcript_source["directory"])
    manifest = read(check_file(transcript_dir / "manifest.json", transcript_source["manifest_sha256"]))
    for entry in manifest["files"]:
        if entry["path"].startswith("test/"):
            check_file(transcript_dir / entry["path"], entry["sha256"])
    games = [(gid, transcript) for gid, transcript, _, _ in iter_transcripts(transcript_dir / "test")]
    rejected = 0
    offset = 0
    played_scores = np.empty(len(population), dtype="i2")
    alt_policies = np.full(len(population), -1, dtype="i1")
    alt_scores = np.empty(len(population), dtype="i2")
    with closing(AnalysisCache.open_existing(Path(settings["cache"]).parent, settings["configuration"])) as cache:
        require(cache.identity == settings["identity"]
                and cache.compatible_configurations == settings["compatible_configurations"],
                "L10 cache settings differ")
        for start in range(0, len(games), 512):
            memory_guard()
            batch = games[start:start + 512]
            replayed, replay_ids, bad = replay_games(batch)
            end = offset + len(replayed)
            np.testing.assert_array_equal(replayed, population[offset:end])
            np.testing.assert_array_equal(replay_ids, ids[offset:end])
            rejected += len(bad)
            rejected_ids = {game["game_id"] for game in bad}
            for gid, transcript in batch:
                if gid in rejected_ids:
                    continue
                size = len(transcript) // 2
                rows = parse_analysis(cache.get(transcript), transcript,
                                      population["color"][offset:offset + size].tobytes())
                selection = slice(offset, offset + size)
                np.testing.assert_array_equal(population["policy"][selection], [row["played"] for row in rows])
                np.testing.assert_array_equal(archived_losses[selection], [row["loss"] for row in rows])
                played_scores[selection] = [row["played_score"] for row in rows]
                alt_scores[selection] = [row["played_score"] if row["alternative"] is None
                                         else row["alternative_score"] for row in rows]
                alt_policies[selection] = [-1 if row["alternative"] is None else row["alternative"] for row in rows]
                offset += size
            require(offset == end, "cache plies and replayed positions differ")
            print(f"Verified archived level 10: {min(start + 512, len(games)):,}/{len(games):,} games, "
                  f"{offset:,} rows.", flush=True)
    require(offset == len(population) and len(games) - rejected == len(np.unique(ids)),
            "cached source replay incomplete")
    return played_scores, alt_policies, alt_scores


def consistent_lookup(source_keys, source_values, target_keys):
    """Return a value only when all archived values for this exact key agree."""
    keys, inverse = np.unique(source_keys, return_inverse=True)
    least = np.full(len(keys), 129, dtype="i2")
    greatest = np.full(len(keys), -1, dtype="i2")
    np.minimum.at(least, inverse, source_values)
    np.maximum.at(greatest, inverse, source_values)
    ix = np.searchsorted(keys, target_keys)
    potential = np.flatnonzero(ix < len(keys))
    match = potential[(keys[ix[potential]] == target_keys[potential])
                      & (least[ix[potential]] == greatest[ix[potential]])]
    recovered = np.full(len(target_keys), -1, dtype="i2")
    recovered[match] = least[ix[match]]
    return recovered


def quest_cache(keys, settings):
    identity, proof = read(QUEST_CACHE / "identity.json"), read(QUEST_CACHE / "verified.json")
    require(proof["status"] == "passed" and identity["engine"] == {
        **settings, "clear_cache_per_position": False}
        and identity["protocol"] == PROTOCOL, "Quest L10 settings differ")
    source = np.load(QUEST_CACHE / "keys.npy", allow_pickle=False)
    values = np.load(check_file(QUEST_CACHE / "analyzed_moves.npy",
                                proof["output_hashes"]["analyzed_moves.npy"]), allow_pickle=False)
    require(digest(source) == identity["board_move_sha256"] and source.dtype == KEY
            and values.shape == (len(source), 3)
            and np.all(values[:, 2] == np.maximum(values[:, 0], values[:, 1]) - values[:, 0]),
            "invalid Quest L10 archive")
    return consistent_lookup(source, values[:, 2], keys)


def score_jobs(keys, todo, values, workers, checkpoint):
    """Score only outstanding board/move pairs, closing all persistent engines."""
    workers = min(workers, len(todo))
    memory_guard(workers * 1792 + 1024)
    tasks, results = queue.Queue(), queue.Queue()
    for index in todo:
        tasks.put(int(index))
    stop = threading.Event()

    def worker():
        runner = SelectedRunner(default_engine(), level=10, threads=1, timeout_sec=90,
                                persistent=True, cancel_event=stop)
        job = None
        try:
            runner._ensure_process()
            job = _create_windows_kill_job(runner.proc)
            require(os.name != "nt" or job is not None, "Windows engine job attachment failed")
            while not stop.is_set():
                try:
                    index = tasks.get_nowait()
                except queue.Empty:
                    return
                key = keys[index]
                scores = runner.analyze_move(key["player"], key["opponent"], key["policy"])
                results.put((index, scores))
        except BaseException as error:
            results.put((None, error))
        finally:
            try:
                runner.close()
            finally:
                _close_windows_job(job)

    def progress(done, started):
        elapsed = time.monotonic() - started
        speed = done / elapsed if elapsed else 0
        remaining = f"{(len(todo) - done) / speed:.0f}s" if speed else "estimating"
        ram = memory_guard(1024)
        print(f"WTHOR L10 model moves: {done:,}/{len(todo):,} new pairs, "
              f"elapsed {elapsed:.1f}s, ETA {remaining}, "
              f"{speed:.1f} pairs/s, available RAM {ram / 1024:.1f} GiB", flush=True)

    def save():
        temp = checkpoint.with_suffix(".tmp")
        with temp.open("wb") as output:
            np.save(output, values, allow_pickle=False)
        temp.replace(checkpoint)

    started = last = time.monotonic()
    progress(0, started)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker) for _ in range(workers)]
        try:
            done = 0
            while done < len(todo):
                try:
                    index, scored = results.get(timeout=1)
                except queue.Empty:
                    require(not all(future.done() for future in futures), "model scoring finished early")
                else:
                    if index is None:
                        raise RuntimeError("L10 worker failed") from scored
                    values[index] = scored
                    done += 1
                if time.monotonic() - last >= 5:
                    progress(done, started)
                    save()
                    last = time.monotonic()
            for future in futures:
                future.result()
            progress(done, started)
        finally:
            stop.set()
            save()


def evaluate(args, population, ids, indices, predicted, hits, human, counts):
    played, alternate, alt_score = replay_archive(population, ids, human, counts)
    misses = np.flatnonzero(~hits)
    source_ix = indices[misses]
    policies = predicted[misses]
    keys = move_keys(population[source_ix], policies)
    losses = np.full(len(misses), -1, dtype="i2")
    origins = np.full(len(misses), "", dtype="U24")

    same_row = alternate[source_ix] == policies
    losses[same_row] = np.maximum(0, played[source_ix[same_row]] - alt_score[source_ix[same_row]])
    origins[same_row] = "same_row_alternative"
    cached = consistent_lookup(move_keys(population, population["policy"]), human, keys)
    use = (losses < 0) & (cached >= 0)
    losses[use] = cached[use]
    origins[use] = "wthor_played_cache"

    settings = counts["analysis"]["identity"]
    cached = quest_cache(keys, settings)
    use = (losses < 0) & (cached >= 0)
    losses[use] = cached[use]
    origins[use] = "quest_played_cache"

    missing = losses < 0
    pending_keys, inverse = np.unique(keys[missing], return_inverse=True)
    require(engine_identity(default_engine(), 25) == settings, "L10 engine/evaluation files differ")
    identity = dict(engine=settings, protocol=PROTOCOL, pairs=len(pending_keys),
                    keys_sha256=digest(pending_keys), sample_indices_sha256=digest(indices),
                    model_policies_sha256=digest(predicted), archived_loss_sha256=counts["source_loss_sha256"])
    identity_path = args.output / "model_l10_identity.json"
    checkpoint = args.output / "model_l10_scores.npy"
    values = np.full((len(pending_keys), 3), -32768, dtype="i2")
    if identity_path.exists():
        require(read(identity_path) == identity, "model L10 checkpoint identity differs")
        if checkpoint.exists():
            values = np.load(checkpoint, allow_pickle=False)
    else:
        write_json(identity_path, identity)
    require(values.shape == (len(pending_keys), 3) and values.dtype == np.dtype("i2"),
            "model L10 checkpoint shape/dtype differs")
    complete = values[:, 2] >= 0
    require(np.all((values[complete, :2] >= -64) & (values[complete, :2] <= 64))
            and np.all(values[complete, 2] == np.maximum(values[complete, 0], values[complete, 1])
                       - values[complete, 0]), "invalid saved model L10 scores")
    todo = np.flatnonzero(~complete)
    print(f"Cached model results cover {int((~missing).sum()):,}/{len(misses):,} misses. "
          f"{len(pending_keys):,} unique additional keys, {len(todo):,} still to score.", flush=True)
    if len(todo):
        if args.score_limit is not None:
            # Spread the pilot across the sorted board keys.
            take = min(len(todo), args.score_limit)
            todo = todo[np.linspace(0, len(todo) - 1, take, dtype=int)]
        score_jobs(pending_keys, todo, values, args.workers, checkpoint)
    if np.any(values[:, 2] < 0):
        print("Pilot checkpoint saved. Run without --score-limit to complete the analysis.", flush=True)
        raise SystemExit(0)
    losses[missing] = values[inverse, 2]
    origins[missing] = "model_level10_analyze"
    model = np.full(len(hits), -1, dtype="i2")
    model[misses] = losses
    row_origins = np.full(len(hits), "", dtype=origins.dtype)
    row_origins[misses] = origins
    return model, row_origins, dict(replayed_and_verified_rows=len(population),
                                  game_count=len(np.unique(ids)), scored_unique_pairs=len(pending_keys),
                                  score_identity=identity,
                                  rows_by_origin={str(key): int((origins == key).sum())
                                                  for key in np.unique(origins)})


def summarize_model_loss(human, model):
    n = len(human)
    require(len(model) == n and np.all(model >= 0), "model loss coverage is incomplete")
    rows = []
    for label, selection in (("human_higher", human > model), ("equal", human == model),
                             ("model_higher", model > human),
                             ("both_zero", (human == 0) & (model == 0))):
        count = int(selection.sum())
        rows.append(dict(comparison=label, count=count, misses=n, fraction=count / n))
    return dict(distribution=distribution("model_on_misses", model), comparison=rows)
