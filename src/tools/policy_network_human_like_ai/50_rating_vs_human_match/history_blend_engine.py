"""Reuse verified paper engine vectors and resume uncached searches by state."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import queue
import sqlite3
import threading
import time

import numpy as np
import psutil

from history_blend_data import (BITS, CAMPAIGN, EXPERIMENTS, LEVELS, LOSS, PAPER, QUEST, VAL, check_file, digest,
                                map_states, paper_proof, read, require, states_of)
from miss_analysis import engine_identity
from policy_data import calc_legal_batch
from strength_engine import BoardState, ProcessManager, coord_to_policy, parse_gtp_move, parse_gtp_response
from training_runtime import atomic_text


spec = spec_from_file_location("history_paper_engine", QUEST / "execution.py")
paper_engine = module_from_spec(spec)
spec.loader.exec_module(paper_engine)
ENGINE = paper_engine.C.EGA
MIN_RAM_MIB = 10240
ENGINE_MIB = 1364


def engine_proof():
    expected = read(EXPERIMENTS / "20261115_quest_all_models_loss_l21" / "resource_verification.json")["files"]
    actual = engine_identity(ENGINE, 25)["files"]
    require(actual == expected, "Egaroucid executable or evaluation/hash resource changed")
    return actual


def legal_for(states):
    black, white, side = (states[n] for n in ("black", "white", "side"))
    return calc_legal_batch(np.where(side == 0, black, white), np.where(side == 0, white, black))


def old_pool(folder):
    proof, identity = paper_proof(folder)
    if (folder / "states.npy").is_file():
        states = np.load(folder / "states.npy", allow_pickle=False)
    elif folder == VAL:
        with np.load(folder / "sample.npz", allow_pickle=False) as z:
            states = z["states"]
    else:
        parts = []
        for entry in proof["prediction_files"]:
            path = check_file(folder / entry["path"], entry["sha256"])
            with np.load(path, allow_pickle=False) as z:
                parts.append(states_of(z["records"]))
        states = np.unique(np.concatenate(parts))
    require(digest(states) == identity["state_pool_sha256"], f"cache state pool changed: {folder}")
    return states, identity


def signature(identity):
    return sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def compatible_settings(settings):
    return (settings["threads"], settings["book"], settings["hint_count"],
            settings.get("temperature", settings.get("score_temperature"))) == (1, False, 100, 1)


def fill_hints(target, legal, source, known, loss_proof):
    """Fill preferred cohort entries first, then pooled fallbacks by exact board and side."""
    forced = (legal & (legal - np.uint64(1))) == 0
    scores = np.full((len(target), 2, 64), np.nan, dtype=np.float32)
    ready = np.repeat(forced[:, None], 2, axis=1)
    rows = np.flatnonzero(forced)
    only = np.fromiter((int(legal[row]).bit_length() - 1 for row in rows), dtype=np.intp)
    scores[rows, :, only] = 0.0
    owners = np.zeros((len(target), 2), dtype=bool)
    receipt = []

    def assign(keys, values, col, label, preferred):
        ix, found = map_states(keys, target)
        ix, values = ix[found], values[found]
        wanted = (~ready[ix, col]) | ((source[ix] == preferred) & ~owners[ix, col] & ~forced[ix])
        ix, values = ix[wanted], values[wanted]
        require(np.array_equal(np.isfinite(values), (legal[ix, None] & BITS) != 0), f"cached hints do not match legal moves: {label}")
        scores[ix, col] = values
        ready[ix, col] = True
        owners[ix, col] = source[ix] == preferred
        return len(ix)

    old_loss_states = np.load(LOSS / "states.npy", allow_pickle=False)
    old_loss_values = np.load(LOSS / "scores.npy", mmap_mode="r", allow_pickle=False)
    require(loss_proof["output_hashes"]["scores.npy"] and len(old_loss_values) == len(old_loss_states), "invalid mean-loss score cache")
    for col in range(2):
        count = assign(old_loss_states, old_loss_values[:, col], col, "mean loss", -1)
        receipt.append({"source": "verified mean loss", "level": (21, 1)[col], "matched": count})

    predecessor = CAMPAIGN.parent / "selected14" / "human_agreement"
    full = CAMPAIGN / "wthor_full_test"
    sources = [
        (QUEST, "predictions.sqlite3", None, 2), (VAL, "predictions.sqlite3", None, 1),
        (predecessor, "additional_predictions.sqlite3", 21, 0),
        (PAPER, "additional_predictions.sqlite3", 1, 0), (PAPER, "priority_predictions.sqlite3", 1, 0),
        (full, "wthor_predictions.sqlite3", None, -1),
    ]
    pool_cache = {}
    for folder, filename, only_level, preferred in sources:
        if folder == full:
            frozen = QUEST / "source_cache"
            verified = read(frozen / "wthor_receipt.json")
            require(verified["status"] == "passed", "frozen WTHOR cache is unverified")
            identity = read(check_file(frozen / "wthor_identity.json", verified["source_identity_sha256"]))
            pool = np.load(check_file(full / "states.npy", verified["source_states_sha256"]), allow_pickle=False)
            require(digest(pool) == identity["state_pool_sha256"], "frozen WTHOR state mapping differs")
            path = check_file(frozen / filename, verified["sha256"])
        elif folder not in pool_cache:
            pool_cache[folder] = old_pool(folder)
        if folder != full:
            pool, identity = pool_cache[folder]
            path = folder / filename
        models = {m["path"]: m["sha256"] for m in identity.get("models", [])}
        require(known[ENGINE.name] == identity.get("engine_sha256", models.get(str(ENGINE))), f"cache engine differs: {folder}")
        settings = identity["engine"] if only_level is None else identity["added_blend" if only_level == 21 else "beta_l1"]
        require(compatible_settings(settings), f"cache engine settings differ: {folder}")
        if folder == predecessor:
            check_file(path, read(PAPER / "identity.json")["l21_added"]["source_db_sha256"])
        signed = read(folder / "priority_identity.json") if filename.startswith("priority_") else identity
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            require(db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone() == (signature(signed),),
                    f"cache signature differs: {path}")
            for col, level in enumerate((21, 1)):
                if only_level is not None and level != only_level:
                    continue
                pool_ix, found = map_states(pool, target)
                needed = np.flatnonzero(found)
                mapped = pool_ix[needed]
                needed = needed[(~ready[mapped, col]) | ((source[mapped] == preferred) & ~owners[mapped, col] & ~forced[mapped])]
                count = 0
                for start in range(0, len(needed), 512):
                    wanted = needed[start:start + 512]
                    query = f"SELECT state,scores FROM hints WHERE state IN ({','.join('?' for _ in wanted)})"
                    if only_level is None:
                        query += f" AND level={level}"
                    batch = list(db.execute(query, wanted.tolist()))
                    if not batch:
                        continue
                    ix, blobs = zip(*batch)
                    vectors = np.frombuffer(b"".join(blobs), dtype="<f8").reshape(-1, 64)
                    count += assign(pool[list(ix)], vectors, col, str(path), preferred)
                receipt.append({"source": str(path), "level": level, "matched": count, "identity_sha256": signature(signed)})
                print(f"[cache] {folder.name}/{filename} L{level}: {count:,} vectors", flush=True)
    return scores, ready, receipt


def query_engine(out, states, legal, tasks, identity, max_workers, consume):
    """Run one persistent console per worker and kind; commit each completed batch."""
    manager = ProcessManager(MIN_RAM_MIB)
    stop = threading.Event()
    lock = threading.Lock()
    available = psutil.virtual_memory().available / 1024**2
    workers = min(max_workers, len(psutil.Process().cpu_affinity()), int((available - MIN_RAM_MIB - 4000) / ENGINE_MIB))
    require(workers >= 1, f"insufficient safe engine memory: {available:.0f} MiB available")
    db = sqlite3.connect(out / "new_engine.sqlite3")
    db.executescript("PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS identity(signature TEXT);"
                     "CREATE TABLE IF NOT EXISTS search(kind TEXT, state INTEGER, result BLOB, PRIMARY KEY(kind,state));")
    key = signature(identity)
    with db:
        prior = db.execute("SELECT signature FROM identity").fetchone()
        require(prior is None or prior == (key,), "new engine cache resume identity differs")
        if prior is None:
            db.execute("INSERT INTO identity VALUES (?)", (key,))
    started = time.monotonic()
    try:
        for kind, indices in tasks:
            restored = set()
            for ix, result in db.execute("SELECT state,result FROM search WHERE kind=?", (kind,)):
                consume(kind, ix, result)
                restored.add(ix)
            pending = np.setdiff1d(indices, list(restored))
            if not len(pending):
                continue
            search = kind.startswith("hint")
            level = int(kind[4:] if search else kind[6:])
            tasks_iter = iter(np.random.default_rng(613).permutation(pending))
            messages = queue.Queue(maxsize=workers * 16)

            def worker():
                runner = None
                try:
                    while not stop.is_set():
                        with lock:
                            ix = next(tasks_iter, None)
                        if ix is None:
                            return
                        keys = states[ix]
                        board = BoardState(int(keys["black"]), int(keys["white"]), int(keys["side"]))
                        for attempt in range(3):
                            try:
                                if runner is None:
                                    runner = (paper_engine.HintRunner(manager, stop, level) if search
                                              else paper_engine.NativeConsole(manager, level))
                                if search:
                                    hints, _ = runner.hint_scores(board, board.side, 100)
                                    require(set(hints) == set(np.flatnonzero((legal[ix] & BITS) != 0)), "new hint omitted legal moves")
                                    vector = np.full(64, np.nan, dtype="<f4")
                                    for policy, score in hints.items():
                                        vector[policy] = score
                                    result = vector.tobytes()
                                else:
                                    parse_gtp_response(runner.request("setboard " + board.to_egaroucid_board(board.side)))
                                    move = coord_to_policy(parse_gtp_move(runner.request("go")))
                                    require(int(legal[ix]) & (1 << move), "native engine selected an illegal move")
                                    result = bytes([move])
                                break
                            except Exception:
                                if runner is not None:
                                    runner.close()
                                    runner = None
                                if attempt == 2:
                                    raise
                        while not stop.is_set():
                            try:
                                messages.put((int(ix), result), timeout=1)
                                break
                            except queue.Full:
                                pass
                finally:
                    if runner is not None:
                        runner.close()

            print(f"[{kind}] {len(pending):,} new, {len(restored):,} restored, {workers} single-thread workers", flush=True)
            done = 0
            begin = last = time.monotonic()
            executor = ThreadPoolExecutor(max_workers=workers)
            futures = [executor.submit(worker) for _ in range(min(workers, len(pending)))]
            try:
                while done < len(pending):
                    for future in futures:
                        if future.done():
                            future.result()
                    batch = []
                    try:
                        batch.append(messages.get(timeout=2))
                        while len(batch) < 256:
                            batch.append(messages.get_nowait())
                    except queue.Empty:
                        pass
                    if batch:
                        with db:
                            for ix, result in batch:
                                consume(kind, ix, result)
                                db.execute("INSERT INTO search VALUES (?,?,?)", (kind, ix, result))
                        done += len(batch)
                    now = time.monotonic()
                    if now - last >= 20 or done == len(pending):
                        remaining = (now - begin) * (len(pending) - done) / done if done else None
                        mem = psutil.virtual_memory().available / 1024**2
                        require(mem >= MIN_RAM_MIB, "available memory fell below 8192 MiB + 2048 MiB margin")
                        status = dict(kind=kind, done=done, total=len(pending), elapsed_sec=now - started,
                                      eta_sec=remaining, available_mib=mem, workers=workers)
                        atomic_text(out / "engine_progress.json", json.dumps(status, indent=2))
                        eta = f"{remaining / 60:.1f}m" if remaining is not None else "warming up"
                        print(f"[{kind}] {done:,}/{len(pending):,} | elapsed {(now - started)/60:.1f}m | ETA {eta}", flush=True)
                        last = now
                    if not batch and all(f.done() for f in futures):
                        require(done == len(pending), f"workers ended with missing {kind} results")
            except BaseException:
                stop.set()
                manager.close_all()
                raise
            finally:
                executor.shutdown()
    finally:
        manager.close_all()
        db.close()
