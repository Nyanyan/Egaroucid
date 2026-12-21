"""Reuse the completed 26-policy round robin and play only the 53 added pairs."""

from dataclasses import replace
import json
from pathlib import Path

import run_history_blend_strength as original
from run_history_blend_strength import battle
from history_blend_data import LEVELS, ROOT, read
from history_blend_engine import engine_proof
from history_blend_extension import EXTRA_ALPHAS, PLAYERS_28
from strength_tournament import ResultStore, atomic_write_json, make_manifest, sha256_file
from strength_windows_commit import MINIMUM_COMMIT_MIB, guard_expanded_tournament, startup_commit_check

REFERENCE = ROOT / "experiment_bat/20261128_history_5_xot_round_robin"
EXPANDED = ROOT / "experiment_bat/20261128_history_5_xot_round_robin_28"
REFERENCE_ID = "f7f12dfb1fd088f161bc9da6534138ccc1a5773ed572468393deec247d217082"
OLD_SETS = 16_250
NEW_SETS = 2_650
MAX_PARALLEL_SETS = 20


def planned_tasks(args, count):
    openings = battle.read_openings(args.openings, args.seed)
    return battle.make_match_set_tasks(count, openings, args.match_sets_per_pair, args.seed)


def keyed_tasks(tasks):
    return {(t.p0_idx, t.p1_idx, t.set_index): t for t in tasks}


def split_plan(args):
    prior = planned_tasks(args, len(original.PLAYERS))
    full = planned_tasks(args, len(PLAYERS_28))
    existing = keyed_tasks(prior)
    mapping = keyed_tasks(full)
    if len(existing) != OLD_SETS or len(mapping) != OLD_SETS + NEW_SETS or any(
            mapping[key].opening != task.opening for key, task in existing.items()):
        raise ValueError("The 28-policy schedule did not preserve the 26-policy XOT assignments")
    new = [task for key, task in mapping.items() if key not in existing]
    if len({(t.p0_idx, t.p1_idx) for t in new}) != 53 or any(t.p1_idx < len(original.PLAYERS) for t in new):
        raise ValueError("Expected exactly 53 new pairs involving the two added D policies")
    return prior, full, new


def load_reference(reference, tasks):
    manifest_path = reference / "strength_manifest.json"
    manifest = read(manifest_path)
    if manifest["experiment_id"] != REFERENCE_ID or make_manifest(manifest["configuration"]) != manifest:
        raise ValueError("The reference is not the original 26-policy experiment")
    cfg = manifest["configuration"]
    if cfg["schedule"]["task_plan_sha256"] != battle.task_plan_hash(tasks):
        raise ValueError("Reference XOT plan differs")
    progress = read(reference / "strength_progress.json")
    if (progress["experiment_id"] != REFERENCE_ID or progress["stop_reason"] not in {"finished", "already_complete"}
            or progress["completed_match_sets"] != OLD_SETS or progress["completed_actual_games"] != 2 * OLD_SETS
            or progress["remaining_match_sets"] != 0):
        raise ValueError("Wait for the original 26-policy tournament to finish before starting the extension")
    raw = ResultStore(reference)
    raw_hash = sha256_file(raw.results_path)
    _, results = raw.load({t.task_id: t for t in tasks}, read_only=True)
    if len(results) != OLD_SETS or sha256_file(raw.results_path) != raw_hash:
        raise ValueError("The reference result log is incomplete or changed during import")
    runtime_path = reference / "strength_runtime_manifest.json"
    runtime = read(runtime_path)
    if make_manifest(runtime["configuration"]) != runtime or runtime["configuration"]["experiment_id"] != REFERENCE_ID:
        raise ValueError("Reference runtime manifest does not match the original tournament")
    imports = {"experiment_id": REFERENCE_ID, "reused_sets": len(results),
               "strength_manifest_sha256": sha256_file(manifest_path),
               "strength_games_sha256": raw_hash, "strength_runtime_manifest_sha256": sha256_file(runtime_path)}
    return cfg, results, runtime["configuration"], imports


class ExpandedPlayers(original.HistoryPlayers):
    resource_alphas = original.HistoryPlayers.resource_alphas + (.9, .95)

    def __init__(self, args, evidence, reference):
        super().__init__(args, evidence)
        self.reference = reference

    def add_specs(self, args, original_specs, loss_port, normal_port=0):
        specs = super().add_specs(args, original_specs, loss_port, normal_port)
        template = next(spec for spec in specs if spec.name == "D0.8")
        offset = template.command.index("--alpha") + 1
        for name, alpha in EXTRA_ALPHAS.items():
            cmd = list(template.command)
            cmd[offset] = str(alpha)
            specs.append(replace(template, name=name, command=tuple(cmd), alpha=alpha))
        return specs

    def update_configuration(self, configuration):
        super().update_configuration(configuration)
        cfg, _, _, imports = self.reference
        current = json.loads(json.dumps(configuration))
        for field in ("implementation_revision", "inputs", "participants", "policy_inference", "runtime_versions", "scoring"):
            if current[field] != cfg[field]:
                raise ValueError(f"The original configuration differs for {field}")
        for field in ("minimum_available_memory_mib", "parallel_match_sets", "parallel_games"):
            current["engine"][field] = cfg["engine"][field]
        if current["engine"] != cfg["engine"]:
            raise ValueError("The original engine settings differ")
        for field, value in cfg["schedule"].items():
            if field not in {"total_match_sets", "task_plan_sha256"} and current["schedule"][field] != value:
                raise ValueError(f"The original schedule differs for {field}")
        configuration["participants"]["history_roster"].update(
            names=PLAYERS_28, series_additions=EXTRA_ALPHAS)
        configuration["inputs"]["implementation_sources"]["history_28_roster"] = battle.file_identity(Path(__file__))
        configuration["inputs"]["implementation_sources"]["windows_commit_guard"] = battle.file_identity(
            Path(__file__).with_name("strength_windows_commit.py"))
        configuration["inputs"]["reused_reference"] = imports
        configuration["engine"]["windows_commit_guard"] = {
            "minimum_available_mib": MINIMUM_COMMIT_MIB,
            "counter": "GetPerformanceInfo: CommitLimit - CommitTotal",
            "admission_reserves_unstarted_engines_and_search_threads": True,
        }

    def missing_imports(self, tasks, loaded_results):
        mapping = keyed_tasks(tasks)
        logged = {r.task_id: r for r in loaded_results}
        imports = []
        for old in self.reference[1]:
            task = mapping[old.p0_idx, old.p1_idx, old.set_index]
            if task.opening != old.opening:
                raise ValueError("Imported result has a different scheduled XOT opening")
            remapped = replace(old, task_id=task.task_id)
            if task.task_id not in logged:
                imports.append(remapped)
            elif logged[task.task_id] != remapped:
                raise ValueError("A previously imported result differs from the completed reference")
        return imports

    def validate_runtime(self, normal, loss):
        super().validate_runtime(normal, loss)
        ref = self.reference[2]
        for current, key in ((normal, "policy_server"), (loss, "additional_policy_server")):
            value = dict(backend=current.backend, backend_version=current.backend_version, device=current.device)
            if value != ref[key]:
                raise ValueError(f"The original runtime differs for {key}")
        if battle.gpu_runtime_identity() != ref["gpu_model_and_driver"]:
            raise ValueError("The GPU or driver differs from the original tournament")


def main():
    evidence = original.prepare()
    parser = original.parser(evidence)
    parser.description = __doc__
    parser.set_defaults(output_dir=EXPANDED, minimum_available_memory_mib=12_288.,
                        parallel_match_sets=MAX_PARALLEL_SETS, parallel_games=2 * MAX_PARALLEL_SETS)
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE)
    args = parser.parse_args()
    if (args.smoke_pair or args.max_match_sets is not None or args.match_sets_per_pair != 50 or args.seed != 57
            or tuple(battle.parse_int_list(args.baseline_levels)) != LEVELS or battle.parse_int_list(args.edax_levels)
            or battle.parse_float_list(args.alphas) != [1.0] or args.minimum_available_memory_mib < 12_288):
        parser.error("Expected the fixed 28-policy XOT schedule and at least 12 GiB free RAM")
    if (not args.adaptive_engine_threads or args.no_performance_monitor
            or not 1 <= args.parallel_match_sets <= MAX_PARALLEL_SETS
            or not 1 <= args.parallel_games <= MAX_PARALLEL_SETS * 2):
        parser.error("The commit guard requires live telemetry and at most 20 concurrent sets or 40 games")
    output = args.output_dir.resolve()
    for protected in (REFERENCE, args.reference_dir.absolute()):
        if output == protected or protected in output.parents:
            parser.error("Use a separate output directory for the 28-policy tournament")
    prior, full, new = split_plan(args)
    with battle.OutputRunLock(output):
        if args.dry_run or not args.start:
            roster = ExpandedPlayers(args, evidence, None).add_specs(
                args, battle.build_player_specs(args, LEVELS, [1.], 0), 0)
            if [s.name for s in roster] != PLAYERS_28:
                raise ValueError("28-policy roster does not match the plan")
            dry_run = dict(players=[s.name for s in roster], reused_sets=len(prior), new_sets=len(new),
                           new_games=2 * len(new), total_sets=len(full),
                           parallel_sets=args.parallel_match_sets, parallel_games=args.parallel_games,
                           minimum_commit_available_mib=MINIMUM_COMMIT_MIB,
                           reference_plan_sha256=battle.task_plan_hash(prior),
                           expanded_plan_sha256=battle.task_plan_hash(full))
            atomic_write_json(output / "strength_extension_dry_run.json", dry_run)
            print(json.dumps(dry_run), flush=True)
            return
        reference = load_reference(args.reference_dir, prior)
        engine_proof()
        startup_commit_check(args)
        with guard_expanded_tournament(battle):
            battle.run_tournament(args, extension=ExpandedPlayers(args, evidence, reference))


if __name__ == "__main__":
    main()
