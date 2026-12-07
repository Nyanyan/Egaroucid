"""Regression tests for mismatch grouping, score reuse, and denominators."""
import unittest
from unittest.mock import patch

import numpy as np

from analyze_wthor_mismatches import distribution, move_summary, move_variation, variation_summary
from plot_wthor_mismatches import agreement_figure, loss_figure, miss_loss_counts, miss_loss_figure, plt
from policy_accuracy import TRANSFORM_MAPS, transform_bitboards
from wthor_dataset import BOARD_DTYPE
from wthor_mismatch_l10 import consistent_lookup, move_keys, summarize_model_loss


class MoveVariationTests(unittest.TestCase):
    def test_modal_ties_and_history_vary_per_row(self):
        records = np.array([(6, 8, 0, move, 0) for move in [4, 4, 7, 7, 12]], dtype=BOARD_DTYPE)
        analysis = move_variation(records, np.array([7, 4, 4, 12, 7]))
        np.testing.assert_array_equal(analysis["modal"], [True, True, True, False, True])
        np.testing.assert_array_equal(analysis["distinct"], [3] * 5)
        result = variation_summary(analysis, np.array([True, False, True, True, True]), True)
        self.assertEqual(result["miss_eligible"], 4)
        self.assertEqual(result["modal_miss_eligible"], 3)
        self.assertEqual(result["eligible_boards_with_multiple_model_choices"], 1)

    def test_board_symmetry_collapses_equivalent_human_moves(self):
        records = np.array([(129, 33024, 0, move, 0) for move in [16, 23, 16]], dtype=BOARD_DTYPE)
        analysis = move_variation(records, np.array([23, 16, 17]))
        np.testing.assert_array_equal(analysis["distinct"], [1, 1, 1])
        np.testing.assert_array_equal(analysis["modal"], [True, True, False])
        misses = np.array([False, False, True])
        self.assertEqual(variation_summary(analysis, misses, False)["miss_eligible"], 1)
        self.assertEqual(variation_summary(analysis, misses, True)["miss_eligible"], 0)

    def test_rotated_boards_join_but_opposite_color_stays_separate(self):
        transform = TRANSFORM_MAPS[6]
        records = np.array([(6, 8, 0, 4, 0), (6, 8, 0, 7, 0), (6, 8, 1, 4, 0),
                            (0, 0, 0, transform[4], 0)], dtype=BOARD_DTYPE)
        for field in ("player", "opponent"):
            records[field][-1:] = transform_bitboards(records[field][:1], transform)
        pred = np.array([4, 4, 4, transform[4]])
        exact = move_variation(records, pred)
        rotated = move_variation(records, pred, rotate=True)
        np.testing.assert_array_equal(exact["observed"], [2, 2, 1, 1])
        np.testing.assert_array_equal(rotated["observed"], [3, 3, 1, 3])
        self.assertTrue(rotated["modal"].all())


class DiscLossTests(unittest.TestCase):
    def test_distribution_keeps_requested_bin_edges(self):
        rows = distribution("test", np.array([0, 1, 2, 3, 4, 5, 6, 9, 10, 19, 20, 128]))
        self.assertEqual([entry["count"] for entry in rows["bins"]], [1, 1, 2, 2, 2, 2, 2])
        self.assertEqual(rows["median"], 5.5)

    def test_score_reuse_rejects_conflicting_values_and_missing_moves(self):
        records = np.array([(2, 4, 0, move, 0) for move in [1, 1, 7, 7, 8]], dtype=BOARD_DTYPE)
        keys = move_keys(records, records["policy"])
        targets = move_keys(records, [7, 1, 2, 8, 63])
        recovered = consistent_lookup(keys, np.array([0, 0, 1, 3, 8]), targets)
        np.testing.assert_array_equal(recovered, [-1, 0, -1, 8, -1])

    def test_model_comparison_counts_zero_zero_inside_ties(self):
        counts = summarize_model_loss(np.array([0, 2, 3, 1]), np.array([0, 0, 4, 1]))
        self.assertEqual([row["count"] for row in counts["comparison"]], [1, 2, 1, 1])
        self.assertEqual([row["fraction"] for row in counts["comparison"]], [.25, .5, .25, .25])

    def test_move_rows_use_misses_as_loss_denominator(self):
        records = np.array([(6, 8, 0, move, 0) for move in [4, 4, 7, 7]], dtype=BOARD_DTYPE)
        hits = np.array([True, True, False, False])
        data = move_variation(records, np.array([4, 4, 4, 4]))
        args = (hits, np.array([4, 0, 3, 1]), data, data)
        row = move_summary("move", 0, 0, np.ones(4, bool), *args)
        self.assertEqual(row["next_move_lo"], 1)
        self.assertEqual(row["agreement_fraction"], .5)
        self.assertEqual(row["human_ge_2_fraction_of_misses"], .5)
        empty = move_summary("move", 0, 0, hits, *args)
        self.assertIsNone(empty["human_ge_2_fraction_of_misses"])


class MismatchFigureTests(unittest.TestCase):
    def test_figures_plot_percentages_and_leave_zero_miss_move_blank(self):
        results = {"human_loss": [distribution("all", np.array([0, 0, 1, 3])),
                                  distribution("miss", np.array([0, 1, 3]))],
                   "by_move": [dict(played_lo=0, agreement_fraction=1., misses=0, human_0_1=0, human_ge_2=0),
                               dict(played_lo=1, agreement_fraction=.6, misses=4, human_0_1=1, human_ge_2=3)]}
        sample = dict(played=np.array([0, 1, 1, 1, 1, 1]), hits=np.array([True, True, False, False, False, False]),
                      human_loss=np.array([9, 9, 1, 2, 4, 30], dtype="u1"))
        counts = miss_loss_counts(sample, results["by_move"])
        np.testing.assert_array_equal(counts, [[0, 0, 0], [1, 1, 2]])
        with patch("plot_wthor_mismatches.save") as save:
            loss_figure(results, None)
            agreement_figure(results, None)
            miss_loss_figure(results, counts, None)
        loss, agreement, composition = figures = [call.args[0] for call in save.call_args_list]
        try:
            for fig in figures:
                self.assertAlmostEqual(fig.get_figwidth() * 2.54, 16)
            self.assertEqual(loss.axes[0].containers[0][0].get_height(), 50)
            np.testing.assert_array_equal(agreement.axes[0].lines[0].get_ydata(), [100, 60])
            bars = composition.axes[0].containers
            self.assertEqual([len(group) for group in bars], [1, 1, 1])
            self.assertEqual([group[0].get_height() for group in bars], [25, 25, 50])
            self.assertEqual(bars[2][0].get_y(), 50)
            for fig in (agreement, composition):
                self.assertEqual(fig.axes[0].get_xlabel(), "その局面までの着手数")
                self.assertTrue(all(label.get_visible() for label in fig.axes[0].get_xticklabels()))
        finally:
            for fig in figures:
                plt.close(fig)

    def test_loss_counts_must_match_results(self):
        rows = [dict(played_lo=0, misses=1, human_0_1=0, human_ge_2=1)]
        sample = dict(played=np.array([0]), hits=np.array([False]), human_loss=np.array([1], dtype="u1"))
        with self.assertRaises(ValueError):
            miss_loss_counts(sample, rows)


if __name__ == "__main__":
    unittest.main()
