import argparse
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
for name in ("00_data_processing", "30_blend_with_egaroucid"):
    sys.path.insert(0, str(HERE.parent / name))

from board_replay import replay_games
from board_test_support import make_game
from history_blend_gtp import HistoryBlendEngine
from policy_history_data import pack_histories
from strength_engine import PlayerProcessPool, ProcessManager
from strength_tournament import PlayerSpec


class HistoryStrengthTest(unittest.TestCase):
    def test_gtp_replay_matches_training_encoding_through_pass_and_reset(self):
        engine = HistoryBlendEngine(argparse.Namespace(pi0="normal", pi1="normal", host="127.0.0.1",
                                                          normal_port=0, loss_port=0, policy_server_timeout_sec=1))
        passed = 0
        for seed in range(6):
            _, text = make_game(seed)
            records, ids, rejected = replay_games([(seed, text)])
            self.assertFalse(rejected)
            expected = pack_histories(records, ids, np.arange(len(records)), 5)["boards"].reshape(-1, 12)
            engine.clear_board()
            for i in range(len(records)):
                side = int(records["color"][i])
                if side != engine.state.side:
                    engine.play("white" if side == 0 else "black", "pass")
                    passed += 1
                np.testing.assert_array_equal(engine.history.input_boards(side), expected[i])
                engine.play("black" if side == 0 else "white", text[2 * i:2 * i + 2])
        self.assertGreater(passed, 0)
        with self.assertRaisesRegex(ValueError, "trajectory required"):
            engine.setboard([])

    def test_stateful_blend_tracks_nested_engine_thread_budget(self):
        spec = PlayerSpec("D0.4", ("python", "history_blend_gtp.py", "--egaroucid-threads", "1"), 2, False, .4)
        pool = PlayerProcessPool(spec, ProcessManager(8192), 2)
        self.assertTrue(pool.set_search_threads(3))
        self.assertEqual(pool.search_threads, 3)


if __name__ == "__main__":
    unittest.main()
