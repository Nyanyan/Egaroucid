#!/usr/bin/env python3
"""Stateful paper blends with a six-board trajectory, including XOT replay."""

import argparse
from collections import deque
from pathlib import Path
import socket

import numpy as np

from blend_gtp_engine import BlendGtpEngine, parse_color
from blend_policy_with_egaroucid import (BoardState, EgaroucidHintRunner, coord_to_policy, policy_to_coord,
                                        require_complete_egaroucid_scores)
from policy_batch_server import HISTORY_REQUEST_STRUCT, recv_exact


class PlacementHistory:
    def __init__(self, state):
        self.frames = deque(maxlen=6)
        self.append(state)

    def append(self, state):
        self.frames.append((int(state.black), int(state.white)))

    def input_boards(self, side):
        boards = [value for pair in reversed(self.frames) for value in (pair if side == 0 else pair[::-1])]
        return (*boards, *([0] * (12 - len(boards))))


class HistoryClient:
    def __init__(self, host, port, timeout):
        self.address, self.timeout, self.socket = (host, port), timeout, None

    def logits(self, boards):
        if self.socket is None:
            self.socket = socket.create_connection(self.address, self.timeout)
        try:
            self.socket.sendall(HISTORY_REQUEST_STRUCT.pack(*boards))
            return np.frombuffer(recv_exact(self.socket, 64 * 4), dtype="<f4")
        except (OSError, EOFError):
            self.close()
            raise

    def close(self):
        if self.socket is not None:
            self.socket.close()
            self.socket = None


class HistoryBlendEngine(BlendGtpEngine):
    def __init__(self, args):
        self.args = args
        self.blender = self  # Reuse the base GTP dispatcher and its close hook.
        self.clients = {}
        self.hint_runner = None
        endpoints = {args.pi0, args.pi1}
        for name, port in (("normal", args.normal_port), ("loss", args.loss_port)):
            if name in endpoints:
                self.clients[name] = HistoryClient(args.host, port, args.policy_server_timeout_sec)
        levels = {int(name[1:]) for name in endpoints if name.startswith("L")}
        if levels:
            if len(levels) != 1:
                raise ValueError("one search engine per blend")
            self.hint_runner = EgaroucidHintRunner(
                args.egaroucid_exe, levels.pop(), args.egaroucid_threads, args.egaroucid_timeout_sec,
                minimum_available_memory_mib=args.minimum_available_memory_mib,
                estimated_process_memory_mib=args.estimated_egaroucid_memory_mib,
            )
        self.clear_board()

    def clear_board(self):
        self.state = BoardState.initial()
        self.history = PlacementHistory(self.state)
        self.last_move_stone_loss = None
        return ""

    def setboard(self, args):
        raise ValueError("trajectory required; replay placements from clear_board using play")

    def play(self, color, move):
        side = parse_color(color)
        require_turn(self.state, side)
        legal = self.state.legal_policies(side)
        move = move.lower()
        if move == "pass":
            if legal:
                raise ValueError("cannot pass with legal moves")
            self.state.side ^= 1
        else:
            policy = coord_to_policy(move)
            if policy not in legal:
                raise ValueError(f"illegal move: {move}")
            self.state.apply_move(side, policy)
            self.history.append(self.state)
        return ""

    def scores(self, name, side, legal):
        if name in self.clients:
            return self.clients[name].logits(self.history.input_boards(side))[legal].astype(np.float64)
        scores, _ = self.hint_runner.hint_scores(self.state, side, 100)
        require_complete_egaroucid_scores(scores, legal)
        return np.array([scores[move] for move in legal], dtype=np.float64)

    def genmove(self, color):
        side = parse_color(color)
        require_turn(self.state, side)
        legal = sorted(self.state.legal_policies(side))
        if not legal:
            self.play(color, "pass")
            return "pass"
        if len(legal) == 1:
            selected = legal[0]
        else:
            first = self.scores(self.args.pi0, side, legal)
            if self.args.pi0 == self.args.pi1:
                combined = first
            else:
                second = self.scores(self.args.pi1, side, legal)
                combined = (1 - self.args.alpha) * first + self.args.alpha * second
            if not np.isfinite(combined).all():
                raise ValueError("nonfinite legal policy values")
            selected = legal[int(np.argmax(combined))]
        move = policy_to_coord(selected)
        self.play(color, move)
        return move

    def close(self):
        for client in self.clients.values():
            client.close()
        if self.hint_runner is not None:
            self.hint_runner.close()


def require_turn(state, side):
    if state.side != side:
        raise ValueError("move color differs from the replayed turn")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pi0", "pi1"):
        parser.add_argument("--" + name, choices=("normal", "loss", "L1", "L21"), required=True)
    parser.add_argument("--alpha", type=float, default=.5)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--normal-port", type=int, required=True)
    parser.add_argument("--loss-port", type=int, required=True)
    parser.add_argument("--policy-server-timeout-sec", type=float, default=60.)
    parser.add_argument("--egaroucid-exe", type=Path, required=True)
    parser.add_argument("--egaroucid-threads", type=int, default=1)
    parser.add_argument("--egaroucid-timeout-sec", type=float, default=21600.)
    parser.add_argument("--minimum-available-memory-mib", type=float, default=8192.)
    parser.add_argument("--estimated-egaroucid-memory-mib", type=float, default=1364.)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1 or (args.pi0 != args.pi1 and args.alpha in (0, 1)):
        parser.error("an interior mixture must have alpha between zero and one")
    HistoryBlendEngine(args).loop()
