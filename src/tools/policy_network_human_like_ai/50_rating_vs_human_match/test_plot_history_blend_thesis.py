"""Check the thesis renderer against the saved experiment JSON."""

import json
import os
from pathlib import Path
import unittest

import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
import numpy as np

from paper_campaign import OUTPUT_STEMS
from plot_history_blend_thesis import (
    DEFAULT_INPUT, FULL_ELO, ZOOM_ELO, configure_thesis_font, create_thesis_figure, layout_issues,
)
from simultaneous_bands import tube_polygons


SAVED_JSON = Path(os.environ.get("THESIS_ELO_PLOT_DATA", DEFAULT_INPUT))


@unittest.skipUnless(SAVED_JSON.is_file(), "Set THESIS_ELO_PLOT_DATA to the saved 29-policy JSON")
class ThesisPlotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(SAVED_JSON.read_text(encoding="utf-8-sig"))
        cls.style = plt.rc_context()
        cls.style.__enter__()
        cls.addClassCleanup(cls.style.__exit__, None, None, None)
        configure_thesis_font()

    def test_all_markers_curves_and_band_vertices_match_json_in_both_panels(self):
        for key in OUTPUT_STEMS:
            with self.subTest(cohort=key):
                dataset = self.data["datasets"][key]
                expected = {r["model"]: (r["elo"], r["accuracy"]) for r in dataset["rows"]}
                self.assertEqual(set(expected), set(self.data["models"]))
                self.assertEqual(len(expected), 29)
                bands = dataset["bands"]
                # Match each displayed curve to its slice of the stored band independently.
                proposed = bands["proposed"]
                join = next(i for i, point in enumerate(proposed["point"])
                            if tuple(point) == expected["normal_h5"])
                sources = {"A": (proposed, slice(0, join + 1)), "C": (proposed, slice(join, None)),
                           "B": (bands["beta_l1"], slice(None)),
                           "D": (bands["level1_loss_h5"], slice(None)),
                           "E": (bands["egaroucid_lv1_to_lv21"], slice(None))}
                figure = create_thesis_figure(self.data, key)
                try:
                    for axis, xlim in zip(figure.axes, (FULL_ELO, ZOOM_ELO)):
                        self.assertEqual(axis.get_xlim(), xlim)
                        artists = {line.get_gid(): line.get_xydata() for line in axis.lines}
                        markers = {gid.split(":", 1)[1]: xy for gid, xy in artists.items()
                                   if gid.startswith("model-point:")}
                        self.assertEqual(set(markers), set(expected))
                        for name, xy in markers.items():
                            np.testing.assert_array_equal(xy, [expected[name]], err_msg=name)
                        patches = {patch.get_gid(): patch for patch in axis.patches
                                   if isinstance(patch, PathPatch)}
                        for series, (band, vertex_slice) in sources.items():
                            np.testing.assert_array_equal(artists[f"curve:{series}"],
                                                          band["point"][vertex_slice], err_msg=series)
                            polygons = tube_polygons(band["lower"][vertex_slice], band["upper"][vertex_slice])
                            vertices = np.concatenate([np.vstack((poly, poly[0])) for poly in polygons])
                            np.testing.assert_array_equal(
                                patches[f"simultaneous-band:{series}"].get_path().vertices, vertices,
                                err_msg=series,
                            )
                finally:
                    plt.close(figure)

    def test_annotations_are_clear_and_keep_required_wthor_values(self):
        key = "wthor_100k"
        figure = create_thesis_figure(self.data, key)
        try:
            annotations = {text.get_gid().split(":", 1)[1]: text
                           for axis in figure.axes for text in axis.texts
                           if (text.get_gid() or "").startswith("model-label:")}
            rows = self.data["datasets"][key]["rows"]
            self.assertEqual(set(annotations), {row["model"] for row in rows})
            for row in rows:
                name = row["model"]
                panel = 1 if ZOOM_ELO[0] <= row["elo"] <= ZOOM_ELO[1] else 0
                self.assertIs(annotations[name].axes, figure.axes[panel], name)
                self.assertEqual(annotations[name].xy, (row["elo"], row["accuracy"]), name)
                if name in ("L21", "normal_h5", "A0.7", "A0.8"):
                    self.assertIn(f"{row['accuracy']:.2%}", annotations[name].get_text(), name)
            self.assertEqual(layout_issues(figure, annotations), {})
            label = annotations["A0.8"]
            label.xyann = (0, 0)
            issues = layout_issues(figure, annotations)
            for kind in ("point", "line", "band"):
                self.assertIn("A0.8", issues[kind])
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
