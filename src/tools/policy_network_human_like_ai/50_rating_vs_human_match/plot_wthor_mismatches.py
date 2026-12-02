"""Render the two WTHOR mismatch figures for a 16 cm print column."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from analyze_wthor_mismatches import OUTPUT, read

WIDTH = 16 / 2.54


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


def move_figure(results, directory):
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(WIDTH, 4.25),
                                     layout="constrained")
    rows = results["by_move"]
    x = np.array([row["played_lo"] for row in rows])
    agreement = np.array([row["agreement_fraction"] for row in rows], dtype=float)
    top.plot(x, agreement * 100, "o-", markersize=2.7, color="0.15", linewidth=1.05, zorder=3)
    low = np.array([row["human_0_1_fraction_of_misses"] for row in rows], dtype=float)
    high = np.array([row["human_ge_2_fraction_of_misses"] for row in rows], dtype=float)
    present = np.isfinite(low)
    bottom.bar(x[present], 100 * low[present], width=.84, label="石損0–1",
               facecolor="0.84", linewidth=0, zorder=3)
    bottom.bar(x[present], 100 * high[present], width=.84, bottom=100 * low[present],
               label="石損2以上", facecolor="0.24", linewidth=0, zorder=3)
    for ax in (top, bottom):
        ax.set(xlim=(-.7, 59.7), ylim=(0, 103), yticks=[0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        for boundary in (19.5, 39.5):
            ax.axvline(boundary, color="0.36", linewidth=.65, linestyle="--", zorder=4)
        ax.grid(axis="y", color="0.86", linewidth=.5, zorder=0)
    top.set_ylabel("着手一致率")
    bottom.set(ylabel="不一致の内訳", xlabel="その局面までの着手数", xticks=[0, 10, 20, 30, 40, 50, 59])
    bottom.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2)
    save(fig, directory, "agreement_and_miss_composition_by_move")


def plot(directory, font):
    font_manager.fontManager.addfont(font)
    matplotlib.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                                "font.size": 10.5, "axes.spines.top": False,
                                "axes.spines.right": False, "pdf.fonttype": 42})
    results = read(directory / "results.json")
    loss_figure(results, directory)
    move_figure(results, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--font", type=Path, required=True, help="Path to ipaexg.ttf (IPAexGothic)")
    args = parser.parse_args()
    plot(args.output, args.font)
