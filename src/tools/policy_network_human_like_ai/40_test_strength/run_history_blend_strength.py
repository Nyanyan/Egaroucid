#!/usr/bin/env python3
"""Prepare the 26-player history tournament; a full run needs explicit --start."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import battle_blend_strength as battle
from strength_engine import GameRunner, ProcessManager, validate_xot_opening
from strength_tournament import MatchSetTask, PlayerSpec

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "50_rating_vs_human_match"))
from history_blend_data import LEVELS, TRAINING, check_file, read
from run_history_blend_disc_loss import ALPHAS, PLAYERS, SERIES


class HistoryPlayers:
    # The base runner accounts for the normal endpoint itself (alpha=1).
    resource_alphas = (.5,) * 12 + (1.,) * 5
    policy_server_count = 1

    def __init__(self, args, evidence):
        self.model = Path(evidence["history_mistakes"]["model_path"])
        self.evidence = evidence

    def missing_imports(self, tasks, loaded_results):
        return []

    def add_specs(self, args, original, loss_port, normal_port=0):
        native = {entry.name: entry for entry in original}
        specs = {}
        script = str(battle.BLEND_DIR / "history_blend_gtp.py")

        def policy(name, p0, p1, alpha):
            weight = (1 - alpha if p0.startswith("L") else alpha) if p0.startswith("L") or p1.startswith("L") else 0
            command = (sys.executable, script, "--host", args.policy_server_host,
                       "--normal-port", str(normal_port), "--loss-port", str(loss_port),
                       "--pi0", p0, "--pi1", p1, "--alpha", str(alpha),
                       "--egaroucid-exe", str(args.egaroucid_exe), "--egaroucid-threads", str(args.engine_threads),
                       "--egaroucid-timeout-sec", str(args.egaroucid_hint_timeout_sec),
                       "--policy-server-timeout-sec", str(args.policy_server_timeout_sec),
                       "--minimum-available-memory-mib", str(args.minimum_available_memory_mib),
                       "--estimated-egaroucid-memory-mib", str(args.estimated_engine_memory_mib))
            # The resource manager uses alpha==1 for workers without a nested engine.
            return PlayerSpec(name, command, args.blend_processes_per_player, False, 1 - weight)

        for level in LEVELS:
            specs[f"L{level}"] = replace(native[f"egaroucid_l{level}"], name=f"L{level}")
        specs["normal_h5"] = policy("normal_h5", "normal", "normal", 1.)
        specs["loss_h5"] = policy("loss_h5", "loss", "loss", 1.)
        for key, endpoints in SERIES.items():
            p0, p1 = ({"normal_h5": "normal", "loss_h5": "loss"}.get(p, p) for p in endpoints)
            for alpha in ALPHAS:
                name = f"{key}{alpha:.1f}"
                specs[name] = policy(name, p0, p1, alpha)
        return [specs[name] for name in PLAYERS]

    def update_configuration(self, configuration):
        configuration["participants"]["history_roster"] = {
            "names": PLAYERS, "series": SERIES, "alphas": ALPHAS, "formula": "pi0^(1-alpha)*pi1^alpha",
            "history": "current plus five prior placements, current player perspective, XOT included, pass adds no board",
        }
        configuration["inputs"]["history_mistakes_model"] = battle.file_identity(self.model)
        configuration["inputs"]["implementation_sources"].update({
            "history_roster": battle.file_identity(Path(__file__)),
            "history_gtp": battle.file_identity(battle.BLEND_DIR / "history_blend_gtp.py"),
        })
        configuration["policy_inference"].update(server_count=2, models=["normal_h5", "loss_h5"], history_plies=5)

    def start_server(self, args, manager, run_id):
        settings = copy.copy(args)
        settings.policy_model = self.model
        return battle.start_policy_server(settings, manager, run_id + "_history_loss")

    def validate_runtime(self, normal, loss):
        if (normal.backend, normal.backend_version, normal.device) != (loss.backend, loss.backend_version, loss.device):
            raise ValueError("the two history models use different inference runtimes")


def prepare():
    evidence = read(TRAINING / "models/comparison.json")["models"]
    for name in ("history_normal", "history_mistakes"):
        model = evidence[name]
        check_file(Path(model["model_path"]), model["model_sha256"])
        if model["input_channels"] != 12:
            raise ValueError(f"unexpected history model in {name}")
    return evidence


def parser(evidence):
    parser = battle.make_argparser()
    parser.description = __doc__
    parser.set_defaults(baseline_levels=",".join(map(str, LEVELS)), edax_levels="", alphas="1.0",
                        policy_model=Path(evidence["history_normal"]["model_path"]), logit_blend=True, history_plies=5,
                        policy_backend="tensorflow", match_sets_per_pair=50, blend_egaroucid_level=21, score_temperature=1.,
                        parallel_games=70, parallel_match_sets=35, blend_processes_per_player=4,
                        adaptive_engine_threads=True, engine_thread_budget=70, minimum_available_memory_mib=8192.,
                        sequential_tail_match_sets=35, output_dir=HERE / "output/history_h5_independent_xot_50sets")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--start", action="store_true", help="Explicitly authorize the 26-player full tournament")
    mode.add_argument("--smoke-pair", action="store_true", help="Play only one XOT color-swapped test pair")
    return parser


def smoke_pair(args, extension):
    manager = ProcessManager(args.minimum_available_memory_mib)
    try:
        normal = battle.start_policy_server(args, manager, "smoke_normal")
        loss = extension.start_server(args, manager, "smoke")
        extension.validate_runtime(normal, loss)
        baseline = battle.build_player_specs(args, LEVELS, [1.0], normal.port)
        roster = {p.name: p for p in extension.add_specs(args, baseline, loss.port, normal.port)}
        with args.openings.open(encoding="utf-8-sig") as stream:
            opening = next(line.strip().lower() for line in stream if line.strip())
        validate_xot_opening(opening)
        runner = GameRunner([roster["C0.4"], roster["D0.4"]], manager, args.gtp_command_timeout_sec)
        task = MatchSetTask(0, 0, 1, 0, opening)
        started = time.monotonic()
        games = [runner.play_single_game(task, side) for side in (True, False)]
        if not all(g.transcript.startswith(opening) and len(g.transcript) > len(opening) for g in games):
            raise ValueError("XOT was not replayed through the history players")
        record = {"players": ["C0.4", "D0.4"], "opening": opening, "games": len(games),
                  "elapsed_seconds_excluding_startup": time.monotonic() - started,
                  "p0_disc_differences": [game.p0_disc_diff for game in games]}
        battle.atomic_write_json(args.output_dir / "history_smoke_pair.json", record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        manager.close_all()


def main():
    evidence = prepare()
    args = parser(evidence).parse_args()
    if not args.start and not args.smoke_pair:
        args.dry_run = True
    if (tuple(battle.parse_int_list(args.baseline_levels)) != LEVELS or battle.parse_int_list(args.edax_levels)
            or battle.parse_float_list(args.alphas) != [1.0] or args.match_sets_per_pair != 50
            or args.score_temperature != 1 or not args.logit_blend or args.policy_backend != "tensorflow"
            or args.policy_model.resolve() != Path(evidence["history_normal"]["model_path"]).resolve()):
        raise ValueError("this entry point is bound to the 26-player history experiment")
    players = HistoryPlayers(args, evidence)
    with battle.OutputRunLock(args.output_dir):
        if args.smoke_pair:
            smoke_pair(args, players)
        else:
            battle.run_tournament(args, extension=players)


if __name__ == "__main__":
    main()
