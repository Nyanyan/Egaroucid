import unittest

import numpy as np

from board_replay import replay_games
from board_symmetry import augment_positions, transform_bits, TABLES
from board_test_support import make_game
from policy_data import position_samples_to_targets
from policy_history_data import augment_histories, history_features, pack_histories


class PolicyHistoryTest(unittest.TestCase):
    def test_sampled_history_preserves_passes_and_game_boundaries(self):
        games = [(index, make_game(index)[1]) for index in range(8)]
        boards, ids, rejected = replay_games(games)
        self.assertEqual([], rejected)
        pass_indices = np.flatnonzero((ids[:-1] == ids[1:]) & (boards["color"][:-1] == boards["color"][1:])) + 1
        self.assertGreater(len(pass_indices), 0)
        boundary = np.flatnonzero(ids[:-1] != ids[1:])[0] + 1
        indices = np.unique([0, boundary, boundary + 1, pass_indices[0]])
        packed = pack_histories(boards, ids, indices, 5)
        for row, index in zip(packed, indices):
            for lag, planes in enumerate(row["boards"]):
                previous = index - lag
                if previous < 0 or ids[previous] != ids[index]:
                    expected = (0, 0)
                elif boards[previous]["color"] == boards[index]["color"]:
                    expected = (boards[previous]["player"], boards[previous]["opponent"])
                else:
                    expected = (boards[previous]["opponent"], boards[previous]["player"])
                np.testing.assert_array_equal(planes, expected)
        x, y = position_samples_to_targets(boards[indices])
        np.testing.assert_array_equal(history_features(packed, 0), x)
        np.testing.assert_array_equal(packed["policy"], y)
        self.assertEqual((len(indices), 768), history_features(packed, 5).shape)

    def test_augmentation_uses_one_transform_for_all_boards(self):
        boards, ids, _ = replay_games([(41, make_game(41)[1])])
        indices = np.array([1, 5, 12])
        packed = pack_histories(boards, ids, indices, 5)
        augmented = augment_histories(packed).reshape(len(indices), 8)
        current, _ = augment_positions(boards[indices], ids[indices])
        np.testing.assert_array_equal(augmented["policy"].reshape(-1), current["policy"])
        np.testing.assert_array_equal(augmented["boards"][:, :, 0, 0].reshape(-1), current["player"])
        np.testing.assert_array_equal(augmented["boards"][:, :, 0, 1].reshape(-1), current["opponent"])
        for i, tables in enumerate(TABLES):
            np.testing.assert_array_equal(augmented["boards"][:, i], transform_bits(packed["boards"], tables))


if __name__ == "__main__":
    unittest.main()
