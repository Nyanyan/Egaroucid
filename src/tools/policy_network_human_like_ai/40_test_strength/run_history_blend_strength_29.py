"""Play the 55 new XOT pairs and import the 351 retained pairs read-only."""

from dataclasses import replace
import json
from pathlib import Path

import run_history_blend_strength_28 as previous
from run_history_blend_strength_28 import battle, keyed_tasks
from finalize_history_blend_strength import load_agreement
from history_blend_data import LEVELS, ROOT, read
from history_blend_engine import engine_proof
from history_blend_extension import A_ALPHA, EXCLUDED_PLAYER, EXTRA_ALPHAS, PLAYERS_28, SELECTED_ADDITIONS, SELECTED_PLAYERS
from strength_tournament import ResultStore, atomic_write_json, make_manifest, sha256_file
from strength_windows_commit import guard_expanded_tournament, startup_commit_check

REFERENCE = previous.EXPANDED
OUTPUT = ROOT / "experiment_bat/20261130_history_5_xot_round_robin_29"
REFERENCE_ID = "25e4737df15d12ace913b3892d7108372938c3c639bcfb4e4e381299e250f571"
REFERENCE_SHA256 = "574f8cfd5fd9308dbf60da4c96838f798429e2b2fa360ffc74eae91a71f128c7"
OLD_SETS = 17_550
NEW_SETS = 2_750
MAX_PARALLEL_SETS = 12


def plan(args, openings):
    old = battle.make_match_set_tasks(len(PLAYERS_28), openings, args.match_sets_per_pair, args.seed)
    full = battle.make_match_set_tasks(len(SELECTED_PLAYERS), openings, args.match_sets_per_pair, args.seed)
    # The excluded policy is last in the reference, so retained player indices are stable.
    boundary = PLAYERS_28.index(EXCLUDED_PLAYER)
    if PLAYERS_28[:boundary] != SELECTED_PLAYERS[:boundary] or PLAYERS_28[boundary:] != [EXCLUDED_PLAYER]:
        raise ValueError("The retained XOT roster must keep its original player indices")
    retained = keyed_tasks(t for t in old if t.p1_idx < boundary)
    expanded = keyed_tasks(full)
    new = [task for key, task in expanded.items() if key not in retained]
    if (len(retained) != OLD_SETS or len(new) != NEW_SETS or len(full) != OLD_SETS + NEW_SETS
            or len({(t.p0_idx, t.p1_idx) for t in new}) != 55 or any(t.p1_idx < boundary for t in new)
            or any(expanded[key].opening != task.opening for key, task in retained.items())):
        raise ValueError("Expected 17,550 unchanged sets and 2,750 sets involving the new A policies")
    return old, full


def load_reference(tasks):
    manifest_path = REFERENCE / "strength_manifest.json"
    manifest = read(manifest_path)
    configuration = manifest["configuration"]
    if (manifest["experiment_id"] != REFERENCE_ID or make_manifest(configuration) != manifest
            or configuration["schedule"]["task_plan_sha256"] != battle.task_plan_hash(tasks)):
        raise ValueError("The completed 28-policy manifest or XOT schedule differs")
    progress = read(REFERENCE / "strength_progress.json")
    if (progress["experiment_id"] != REFERENCE_ID or progress["stop_reason"] not in {"finished", "already_complete"}
            or progress["completed_match_sets"] != len(tasks) or progress["completed_actual_games"] != 2 * len(tasks)
            or progress["remaining_match_sets"] != 0):
        raise ValueError("The reference 28-policy tournament must be complete")
    store = ResultStore(REFERENCE)
    if sha256_file(store.results_path) != REFERENCE_SHA256:
        raise ValueError("The reference result log differs")
    _, rows = store.load({t.task_id: t for t in tasks}, read_only=True)
    if len(rows) != len(tasks) or sha256_file(store.results_path) != REFERENCE_SHA256:
        raise ValueError("The reference result log is incomplete or changed during import")
    retained = [r for r in rows if r.p1_idx < PLAYERS_28.index(EXCLUDED_PLAYER)]
    if len(retained) != OLD_SETS:
        raise ValueError("The reference must contribute exactly 17,550 sets")
    runtime_path = REFERENCE / "strength_runtime_manifest.json"
    runtime = read(runtime_path)
    if make_manifest(runtime["configuration"]) != runtime or runtime["configuration"]["experiment_id"] != REFERENCE_ID:
        raise ValueError("The reference runtime identity differs")
    imports = {"experiment_id": REFERENCE_ID, "reused_sets": len(retained), "excluded_player": EXCLUDED_PLAYER,
               "strength_manifest_sha256": sha256_file(manifest_path), "strength_games_sha256": REFERENCE_SHA256,
               "strength_runtime_manifest_sha256": sha256_file(runtime_path)}
    return configuration, retained, runtime["configuration"], imports


class SelectedPlayers(previous.ExpandedPlayers):
    resource_alphas = previous.ExpandedPlayers.resource_alphas[:-1] + tuple(A_ALPHA.values())

    def __init__(self, args, evidence, reference, agreement_sha256):
        super().__init__(args, evidence, reference)
        self.agreement_sha256 = agreement_sha256

    def add_specs(self, args, original_specs, loss_port, normal_port=0):
        specs = super().add_specs(args, original_specs, loss_port, normal_port)
        template = next(spec for spec in specs if spec.name == "A0.8")
        offset = template.command.index("--alpha") + 1
        specs = [spec for spec in specs if spec.name != EXCLUDED_PLAYER]
        for name, alpha in A_ALPHA.items():
            command = list(template.command)
            command[offset] = str(alpha)
            specs.append(replace(template, name=name, command=tuple(command), alpha=alpha))
        if [spec.name for spec in specs] != SELECTED_PLAYERS:
            raise ValueError("The configured roster differs from the selected evaluation")
        return specs

    def update_configuration(self, configuration):
        past, _, _, imports = self.reference
        # Reconstruct the unchanged base inputs before comparing with the reference.
        previous.original.HistoryPlayers.update_configuration(self, configuration)
        roster = configuration["participants"]["history_roster"]
        roster.update(names=PLAYERS_28, series_additions=EXTRA_ALPHAS)
        sources = configuration["inputs"]["implementation_sources"]
        sources["history_28_roster"] = battle.file_identity(Path(previous.__file__))
        sources["windows_commit_guard"] = battle.file_identity(Path(__file__).with_name("strength_windows_commit.py"))
        configuration["engine"]["windows_commit_guard"] = past["engine"]["windows_commit_guard"]
        configuration["inputs"]["reused_reference"] = past["inputs"]["reused_reference"]
        comparable = json.loads(json.dumps(configuration))
        for field in ("parallel_match_sets", "parallel_games"):
            comparable["engine"][field] = past["engine"][field]
        for field in ("total_match_sets", "task_plan_sha256"):
            comparable["schedule"][field] = past["schedule"][field]
        differences = [field for field in past if comparable.get(field) != past[field]]
        if differences:
            raise ValueError(f"The reference experiment conditions differ for {', '.join(differences)}")
        roster.update(names=SELECTED_PLAYERS, series_additions=SELECTED_ADDITIONS)
        sources["history_29_roster"] = battle.file_identity(Path(__file__))
        configuration["inputs"]["reused_reference"] = imports
        configuration["inputs"]["agreement_results_sha256"] = self.agreement_sha256


def main():
    evidence = previous.original.prepare()
    parser = previous.original.parser(evidence)
    parser.description = __doc__
    parser.set_defaults(output_dir=OUTPUT, minimum_available_memory_mib=12_288.,
                        parallel_match_sets=MAX_PARALLEL_SETS, parallel_games=2 * MAX_PARALLEL_SETS)
    args = parser.parse_args()
    if (args.smoke_pair or args.max_match_sets is not None or args.match_sets_per_pair != 50 or args.seed != 57
            or tuple(battle.parse_int_list(args.baseline_levels)) != LEVELS or battle.parse_int_list(args.edax_levels)
            or battle.parse_float_list(args.alphas) != [1.] or args.minimum_available_memory_mib != 12_288.
            or not args.adaptive_engine_threads or args.no_performance_monitor
            or not 1 <= args.parallel_match_sets <= MAX_PARALLEL_SETS
            or not 1 <= args.parallel_games <= 2 * args.parallel_match_sets):
        parser.error("Expected the fixed 29-policy schedule, commit guard and 12 GiB RAM reserve")
    args.output_dir = args.output_dir.resolve()
    for past in (REFERENCE.resolve(), previous.REFERENCE.resolve()):
        if args.output_dir == past or past in args.output_dir.parents:
            parser.error("Use a separate output directory")
    _, agreement_path = load_agreement(False, selected=True)
    with battle.OutputRunLock(args.output_dir):
        openings = battle.read_openings(args.openings, args.seed)
        old, full = plan(args, openings)
        reference = load_reference(old)
        players = SelectedPlayers(args, evidence, reference, sha256_file(agreement_path))
        if args.dry_run or not args.start:
            config = battle.build_manifest_configuration(args, LEVELS, [1.], openings, full)
            players.update_configuration(config)
            specs = players.add_specs(args, battle.build_player_specs(args, LEVELS, [1.], 0), 0)
            imports = players.missing_imports(full, [])
            if len(imports) != OLD_SETS or players.missing_imports(full, imports):
                raise ValueError("Result import is incomplete or cannot be resumed")
            report = dict(players=[s.name for s in specs], reused_sets=len(imports), new_sets=NEW_SETS,
                          total_sets=len(full), new_games=2 * NEW_SETS, parallel_sets=args.parallel_match_sets,
                          plan_sha256=battle.task_plan_hash(full))
            atomic_write_json(args.output_dir / "strength_extension_dry_run.json", report)
            print(json.dumps(report), flush=True)
            return
        engine_proof()
        startup_commit_check(args)
        with guard_expanded_tournament(battle):
            battle.run_tournament(args, extension=players)


if __name__ == "__main__":
    main()
