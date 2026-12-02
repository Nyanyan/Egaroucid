"""Render the five thesis figures from the saved 29-policy Elo plot data."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np

from disc_loss_label_layout import inspect_layout, obstacles
from finalize_history_blend_strength import curve_specs, model_group
from history_blend_data import ROOT
from history_blend_display import MODEL_LABELS
from paper_campaign import OUTPUT_STEMS, paper_curve_bounds
from plot_rating_vs_human_match import configure_plotting, replace_rendered_file
from simultaneous_bands import draw_tube


DEFAULT_INPUT = ROOT / "experiment_bat/20261130_history_5_xot_round_robin_29/elo_plot_data.json"
FULL_ELO = (800, 2800)
ZOOM_ELO = (850, 1350)
SIZE_CM = (16, 18.4)
DPI = 300
BAND_ALPHA = .30
POINT_SIZE = 5.0
WTHOR_PERCENTAGES = {"L21", "normal_h5", "A0.7", "A0.8"}
COLORS = {"A": "#BA292C", "B": "#9F5D00", "C": "#A72E62", "D": "#6545A4", "E": "#177958"}
LEGEND_TEXT = {
    "A": "レベル21-\n通常モデル",
    "B": "通常モデル-\nレベル1",
    "C": "通常モデル-\n石損モデル",
    "D": "レベル1-\n石損モデル",
    "E": "Egaroucid",
}


def configure_thesis_font(font_path=None):
    configure_plotting()
    family = "IPAexGothic"
    if font_path is not None:
        if font_manager.FontProperties(fname=font_path).get_name() != family:
            raise ValueError(f"Expected IPAexGothic: {font_path}")
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = family
    font_manager.findfont(family, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": family, "font.size": 9, "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "pdf.fonttype": 42,
        "axes.edgecolor": "#606060", "axes.linewidth": .6,
    })


def point_style(name, curves):
    return curves["E" if name.startswith("L") else model_group(name)]


def band_polygons(axis):
    for patch in axis.patches:
        if (patch.get_gid() or "").startswith("simultaneous-band:"):
            path = patch.get_path()
            starts = np.flatnonzero(path.codes == PlotPath.MOVETO)
            for vertices in np.split(path.vertices, starts[1:]):
                yield PlotPath(vertices, closed=True)


def plot_panel(axis, rows, dataset, curves, elo_limits, ticks, margin):
    for group, spec in curves.items():
        draw_tube(axis, paper_curve_bounds(dataset, spec), color=spec["color"],
                  alpha=BAND_ALPHA, gid=f"simultaneous-band:{group}", y_scale=1)
        coordinates = np.array([rows[name] for name in spec["names"]])
        axis.plot(*coordinates.T, color=spec["color"], linestyle=spec["linestyle"],
                  linewidth=1.2, zorder=3, gid=f"curve:{group}")
    for name, xy in rows.items():
        spec = point_style(name, curves)
        axis.plot(*xy, marker=spec["marker"], markersize=POINT_SIZE, linestyle="none",
                  markerfacecolor=spec["color"], markeredgecolor="white", markeredgewidth=.47,
                  zorder=4, gid=f"model-point:{name}")

    # Clip only for the purpose of finding the visible y range.
    window = Bbox.from_extents(elo_limits[0], 0, elo_limits[1], 1)
    visible = [xy[1] for xy in rows.values() if window.contains(*xy)]
    for polygon in band_polygons(axis):
        visible.extend(polygon.clip_to_bbox(window).vertices[:, 1])
    low, high = min(visible), max(visible)
    padding = (high - low) * margin
    axis.set(xlim=elo_limits, ylim=(low - padding, high + padding),
             xticks=ticks, ylabel="着手一致率（%）")
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:g}"))
    axis.tick_params(length=3, width=.55, color="#606060")
    axis.grid(color="#e5e5e5", linewidth=.5)
    axis.set_axisbelow(True)


def annotation_text(name, key, xy):
    if name in MODEL_LABELS:
        label = MODEL_LABELS[name]
    elif name.startswith("L"):
        label = f"Lv. {name[1:]}"
    else:
        label = f"α={name[1:]}"
    if key == "wthor_100k" and name in WTHOR_PERCENTAGES:
        label += f"  {xy[1]:.2%}"
    return label


def connector(anchor, box, unit):
    # Terminate outside both the text rectangle and the marker.
    target = np.clip(anchor, box.min, box.max)
    distance = np.linalg.norm(target - anchor)
    clearance = (POINT_SIZE / 2 + .65) * unit
    if distance <= clearance + unit:
        return None
    start = anchor + (target - anchor) * (clearance / distance)
    return PlotPath([start, target])


def place_labels(axis, labels, renderer, marker_xy):
    unit = renderer.points_to_pixels(1)
    bounds = axis.bbox.padded(-1.6 * unit)
    paths, points, _ = obstacles(axis, renderer, .8 * unit)
    bands = [p.transformed(axis.transData) for p in band_polygons(axis)]
    frame = next((p for p in axis.patches if p.get_gid() == "zoom-frame"), None)
    if frame is not None:
        paths.append(frame.get_transform().transform_path(frame.get_path()))
    offsets = [(radius * math.cos(angle) * unit, radius * math.sin(angle) * unit)
               for radius in range(8, 143, 2) for angle in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    anchors = {name: axis.transData.transform(label.xy) for name, label in labels.items()}
    markers = axis.transData.transform(list(marker_xy.values()))
    marker_centers = {name: xy for name, xy in zip(marker_xy, markers) if axis.bbox.contains(*xy)}
    boxes, leaders = [], []

    def priority(name):
        crowded = sum(np.linalg.norm(anchors[name] - p) < 23 * unit for p in anchors.values())
        return (crowded, Text.get_window_extent(labels[name], renderer).width)

    for name in sorted(labels, key=priority, reverse=True):
        label, anchor = labels[name], anchors[name]
        text_box = Text.get_window_extent(label, renderer)
        text_box = text_box.padded(1.05 * unit)
        foreign_markers = [Bbox.from_bounds(x - 2.45 * unit, y - 2.45 * unit, 4.9 * unit, 4.9 * unit)
                           for other, (x, y) in marker_centers.items() if other != name]
        for dx, dy in offsets:
            # Shift the measured text box rather than assuming font-specific centering.
            candidate = text_box.translated(dx, dy)
            if not (bounds.contains(*candidate.min) and bounds.contains(*candidate.max)):
                continue
            if any(candidate.overlaps(box) for box in points + boxes):
                continue
            if any(path.intersects_bbox(candidate, filled=False) for path in paths + leaders):
                continue
            if any(band.intersects_bbox(candidate, filled=True) for band in bands):
                continue
            leader = connector(anchor, candidate, unit)
            if leader is not None and (
                any(leader.intersects_bbox(box, filled=False) for box in boxes + foreign_markers)
                or any(leader.intersects_path(other, filled=False) for other in leaders)
            ):
                continue
            break
        else:
            raise ValueError(f"No clear label placement for {axis.get_gid()}/{name}")
        label.xyann = (dx / unit, dy / unit)
        boxes.append(candidate)
        if leader is not None:
            leaders.append(leader)
            xy = axis.transData.inverted().transform(leader.vertices)
            axis.plot(*xy.T, color=label.get_color(), linewidth=.52, zorder=3.8,
                      gid=f"leader:{name}")


def layout_issues(figure, annotations):
    """Check rendered label rectangles against the visible chart geometry."""
    issues = inspect_layout(figure, annotations)
    issues.update(band=[], frame=[], figure_legend=[])
    renderer = figure.canvas.get_renderer()
    unit = renderer.points_to_pixels(1)
    paths_by_axis = {axis: [p.transformed(axis.transData) for p in band_polygons(axis)]
                     for axis in figure.axes}
    frame = next(p for p in figure.axes[0].patches if p.get_gid() == "zoom-frame")
    frame_path = frame.get_transform().transform_path(frame.get_path())
    legend = figure.legends[0].get_window_extent(renderer).padded(unit)
    for name, label in annotations.items():
        box = Text.get_window_extent(label, renderer).padded(unit)
        if any(p.intersects_bbox(box, filled=True) for p in paths_by_axis[label.axes]):
            issues["band"].append(name)
        if label.axes is figure.axes[0] and frame_path.intersects_bbox(box, filled=False):
            issues["frame"].append(name)
        if box.overlaps(legend):
            issues["figure_legend"].append(name)
    return {kind: conflicts for kind, conflicts in issues.items() if conflicts}


def add_figure_legend(figure, curves):
    handles = [
        (Patch(facecolor=spec["color"], edgecolor="none", alpha=BAND_ALPHA),
         Line2D([], [], color=spec["color"], linestyle=spec["linestyle"], linewidth=1.2,
                marker=spec["marker"], markersize=POINT_SIZE, markeredgecolor="white",
                markeredgewidth=.47))
        for spec in curves.values()
    ]
    figure.legend(handles, [LEGEND_TEXT[group] for group in curves],
                  handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
                  loc="upper left", bbox_to_anchor=(.109, .958, .863, 0), mode="expand",
                  ncol=len(curves), frameon=False, fontsize=8.2, handlelength=2.2,
                  handletextpad=.55, columnspacing=.6, borderaxespad=0)


def create_thesis_figure(data, key):
    dataset = data["datasets"][key]
    rows = {row["model"]: (row["elo"], row["accuracy"]) for row in dataset["rows"]}
    curves = curve_specs(data["series_additions"])
    for group, spec in curves.items():
        spec["color"] = COLORS[group]
    curves["D"]["linestyle"] = (0, (3, 1.2, 1, 1.2, 1, 1.2))

    fig, (full, zoom) = plt.subplots(2, 1, figsize=np.array(SIZE_CM) / 2.54, dpi=DPI)
    fig.subplots_adjust(left=.112, right=.968, top=.867, bottom=.075, hspace=.24)
    fig.text(.112, .979, dataset["label"], va="top", fontsize=9.5)
    add_figure_legend(fig, curves)
    full.set_gid("full")
    zoom.set_gid("zoom")
    plot_panel(full, rows, dataset, curves, FULL_ELO, range(800, 2801, 400), .16)
    plot_panel(zoom, rows, dataset, curves, ZOOM_ELO, range(850, 1351, 100), .20)
    low, high = zoom.get_ylim()
    full_low, full_high = full.get_ylim()
    frame_margin = (full_high - full_low) * .025
    full.set_ylim(min(full_low, low - frame_margin), max(full_high, high + frame_margin))
    full.add_patch(Rectangle((ZOOM_ELO[0], low), ZOOM_ELO[1] - ZOOM_ELO[0], high - low,
                             fill=False, edgecolor="#a0a0a0", linewidth=.7, zorder=2,
                             gid="zoom-frame"))
    full.set_title("全範囲", loc="left", fontsize=9, pad=5)
    zoom.set_title("拡大", loc="left", fontsize=9, pad=5)
    zoom.set_xlabel("Eloレーティング")

    annotations = {}
    for axis in (full, zoom):
        labels = {}
        for name, xy in rows.items():
            in_zoom = ZOOM_ELO[0] <= xy[0] <= ZOOM_ELO[1]
            if (axis is zoom) != in_zoom:
                continue
            label = axis.annotate(annotation_text(name, key, xy), xy, xytext=(0, 0),
                                  textcoords="offset points", ha="center", va="center",
                                  fontsize=8.2, color=point_style(name, curves)["color"], zorder=5)
            label.set_gid(f"model-label:{name}")
            labels[name] = label
        fig.canvas.draw()
        place_labels(axis, labels, fig.canvas.get_renderer(), rows)
        annotations.update(labels)
    issues = layout_issues(fig, annotations)
    if issues:
        plt.close(fig)
        raise ValueError(f"Label overlap in {key}: {issues}")
    return fig


def render(input_path, output, font_path=None):
    data = json.loads(input_path.read_text(encoding="utf-8-sig"))
    output = output.resolve()
    if output == input_path.resolve().parent or output == input_path.resolve().parent / "elo_figures":
        raise ValueError("Select a separate output directory, such as thesis_figures")
    with matplotlib.rc_context():
        configure_thesis_font(font_path)
        output.mkdir(parents=True, exist_ok=True)
        for key, stem in OUTPUT_STEMS.items():
            figure = create_thesis_figure(data, key)
            try:
                for extension in ("pdf", "png"):
                    final = output / f"{stem}.{extension}"
                    temporary = output / f".{stem}.rendering.{extension}"
                    figure.savefig(temporary, dpi=DPI)
                    replace_rendered_file(temporary, final)
            finally:
                plt.close(figure)
            print(f"{stem}: PDF and PNG saved; label overlap checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--font", type=Path, help="Path to IPAexGothic (ipaexg.ttf), if needed")
    args = parser.parse_args()
    render(args.input, args.output or args.input.parent / "thesis_figures", args.font)


if __name__ == "__main__":
    main()
