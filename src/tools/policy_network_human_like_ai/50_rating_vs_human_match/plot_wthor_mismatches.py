"""Render the three WTHOR mismatch figures for a 16 cm print column."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from analyze_wthor_mismatches import OUTPUT, read

WIDTH = 16 / 2.54
# Human disc-loss groups stacked in the by-move mismatch figure: label, lowest, highest, shade.
MISS_LOSS_GROUPS = (("石損0–1", 0, 1, "0.86"), ("石損2–3", 2, 3, "0.56"),
                    ("石損4以上", 4, 255, "0.2"))


def save(fig, directory, name):
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{extension}", dpi=300)
    plt.close(fig)


def loss_figure(results, directory):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1), layout="constrained")
    groups = {group["group"]: group["bins"] for group in results["human_loss"]}
    x = np.arange(len(groups["all"]))
    for group, label, shift, shade, hatch in (
        ("all", "テスト標本全体", -.19, "white", "////"),
        ("miss", "不一致", .19, "0.26", None),
    ):
        percentages = [100 * row["fraction"] for row in groups[group]]
        ax.bar(x + shift, percentages, width=.36, edgecolor="0.16", linewidth=.75,
               facecolor=shade, hatch=hatch, label=label, zorder=3)
    ax.set(xticks=x, xticklabels=["0", "1", "2–3", "4–5", "6–9", "10–19", "20以上"],
           xlabel="人間の着手の石損（石）", ylabel="各群に占める割合", ylim=(0, 80))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="0.86", linewidth=.5, zorder=0)
    save(fig, directory, "human_disc_loss_distribution")


def move_axis(ax, ylabel):
    """Give one by-move figure its own complete axes, ticks and phase boundaries."""
    ax.set(xlim=(-.7, 59.7), ylim=(0, 103), yticks=[0, 25, 50, 75, 100],
           xticks=[0, 10, 20, 30, 40, 50, 59], xlabel="その局面までの着手数", ylabel=ylabel)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    for boundary in (19.5, 39.5):
        ax.axvline(boundary, color="0.36", linewidth=.65, linestyle="--", zorder=4)
    ax.grid(axis="y", color="0.86", linewidth=.5, zorder=0)


def miss_loss_counts(sample, rows):
    """Count each move's mismatches by the human move's disc loss, checked against results.json."""
    misses = ~sample["hits"]
    played, human = sample["played"], sample["human_loss"]
    counts = np.array([[np.count_nonzero(misses & (played == row["played_lo"]) & (lo <= human) & (human <= hi))
                        for _, lo, hi, _ in MISS_LOSS_GROUPS] for row in rows])
    for row, (low, middle, high) in zip(rows, counts):
        if (low, middle + high, low + middle + high) != (row["human_0_1"], row["human_ge_2"], row["misses"]):
            raise ValueError(f"sample counts differ from results.json at move {row['played_lo']}")
    return counts


def agreement_figure(results, directory):
    fig, ax = plt.subplots(figsize=(WIDTH, 2.55), layout="constrained")
    rows = results["by_move"]
    x = np.array([row["played_lo"] for row in rows])
    agreement = np.array([row["agreement_fraction"] for row in rows], dtype=float)
    ax.plot(x, agreement * 100, "o-", markersize=2.7, color="0.15", linewidth=1.05, zorder=3)
    move_axis(ax, "着手一致率")
    save(fig, directory, "agreement_by_move")


def miss_loss_figure(results, counts, directory):
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9), layout="constrained")
    x = np.array([row["played_lo"] for row in results["by_move"]])
    misses = counts.sum(axis=1)
    present = misses > 0
    bottom = np.zeros(np.count_nonzero(present))
    for (label, _, _, shade), count in zip(MISS_LOSS_GROUPS, counts.T):
        share = 100 * count[present] / misses[present]
        ax.bar(x[present], share, width=.84, bottom=bottom, label=label,
               facecolor=shade, linewidth=0, zorder=3)
        bottom += share
    move_axis(ax, "不一致の内訳")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=len(MISS_LOSS_GROUPS))
    save(fig, directory, "miss_loss_composition_by_move")


def plot(directory, font):
    font_manager.fontManager.addfont(font)
    matplotlib.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                                "font.size": 10.5, "axes.spines.top": False,
                                "axes.spines.right": False, "pdf.fonttype": 42})
    results = read(directory / "results.json")
    with np.load(directory / "sample_analysis.npz", allow_pickle=False) as sample:
        counts = miss_loss_counts(sample, results["by_move"])
    loss_figure(results, directory)
    agreement_figure(results, directory)
    miss_loss_figure(results, counts, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--font", type=Path, required=True, help="Path to ipaexg.ttf (IPAexGothic)")
    args = parser.parse_args()
    plot(args.output, args.font)
