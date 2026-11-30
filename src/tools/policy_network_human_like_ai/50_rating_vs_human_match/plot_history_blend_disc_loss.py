"""Paired normal-approximation confidence tubes on both axes of the new graphs."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from disc_loss_label_layout import arrange_labels
from history_blend_data import BANDS, LEVELS
from history_blend_display import MODEL_LABELS, SERIES_LABELS
from plot_disc_loss_agreement import mean_draws
from simultaneous_bands import draw_tube


LINEAR_THRESHOLD = .01
COLORS = {"A": ("#D62728", "-", "o"),
          "B": ("#D98700", "--", "s"),
          "C": ("#C43F72", "-.", "D"),
          "D": ("#6545A4", "--", "v"),
          "E": ("#249972", ":", "^")}
LABELS = {"wthor_100k": "WTHOR テスト全体", "wthor_val_100k": "WTHOR 検証全体",
          "wthor_loss_ge_2": "WTHOR テスト（2石損以上）"}
LABELS.update({"quest_" + b: f"オセロクエスト [{b.split('-')[0]}, {b.split('-')[1]})" for b in BANDS})


def covariance(out, name):
    with np.load(out / (name + "_choices.npz"), allow_pickle=False) as z:
        indices, ids, hits = z["indices"], z["game_ids"], z["hits"].astype(float)
    ny = len(hits)
    y = (hits - hits.mean(axis=0)) / np.sqrt(ny * (ny - 1))
    y_cov = y.T @ y
    x_cov = np.zeros_like(y_cov)
    xy_cov = np.zeros_like(y_cov)
    for band in BANDS:
        with np.load(out / ("mean_loss_" + band + "_choices.npz"), allow_pickle=False) as z:
            values = z["losses"].astype(float)
            nx = len(values)
            x = (values - values.mean(axis=0)) / (len(BANDS) * np.sqrt(nx * (nx - 1)))
            x_cov += x.T @ x
            if name == "quest_" + band:
                _, ix, iy = np.intersect1d(z["indices"], indices, assume_unique=True, return_indices=True)
                if not np.array_equal(z["game_ids"][ix], ids[iy]):
                    raise ValueError("overlapping rows have different game IDs")
                xy_cov += x[ix].T @ y[iy]
    return np.block([[x_cov, xy_cov], [xy_cov.T, y_cov]])


def confidence_tube(point, draws, se):
    # L21's loss is identically zero, so its fixed coordinate has zero error.
    distance = np.divide(draws - point, se, out=np.zeros_like(draws), where=se > 0)
    critical = np.quantile(np.abs(distance).max(axis=(1, 2)), .95, method="higher")
    lower = np.maximum(point - critical * se, 0)
    upper = point + critical * se
    upper[:, 1] = np.minimum(upper[:, 1], 1)
    return {"lower": lower, "upper": upper}


def render(output, result, *, smoke=False, only=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_rating_vs_human_match import configure_plotting

    configure_plotting()
    plt.rcParams.update({"font.size": 13, "pdf.fonttype": 42})
    output = Path(output)
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    names = result["player_order"]
    alphas = result["alphas"]
    additions = result.get("series_additions", {})
    series = {key: [p0, *sorted([*[f"{key}{alpha:.1f}" for alpha in alphas[1:-1]], *additions.get(key, ())],
                               key=lambda name: float(name[1:])), p1]
              for key, (p0, p1) in result["series"].items()}
    series["E"] = [f"L{level}" for level in LEVELS]
    caps = {**MODEL_LABELS, **{f"L{level}": f"Lv. {level}" for level in LEVELS}}
    positions = [result["mean_loss"][n]["mean_disc_loss"] for n in names]
    datasets = [name for name in result["agreement"]
                if (not smoke or name == "wthor_100k") and (only is None or name in only)]
    started = monotonic()
    for completed, dataset in enumerate(datasets, 1):
        metrics = result["agreement"][dataset]
        accuracy = [metrics[n]["top1"] for n in names]
        point = np.column_stack((positions, accuracy))
        cov = covariance(output / result.get("choices_subdir", ""), dataset)
        rng = np.random.default_rng(20261127)
        draws = mean_draws(np.r_[positions, accuracy], cov, rng, 2_000 if smoke else 20_000)
        draws = np.stack(np.split(draws, 2, axis=1), axis=2)
        se = np.column_stack(np.split(np.sqrt(np.maximum(np.diag(cov), 0)), 2))
        tubes = {key: confidence_tube(point[ix], draws[:, ix], se[ix])
                 for key, order in series.items() for ix in ([names.index(n) for n in order],)}
        ymax = min(102, 100 * max(max(t["upper"][:, 1]) for t in tubes.values()) + 5)
        ymin = max(-2, 100 * min(min(t["lower"][:, 1]) for t in tubes.values()) - 5)
        xmax = float(max(max(t["upper"][:, 0]) for t in tubes.values()) * 1.06 + .01)
        for scale in ("linear", "symlog"):
            fig, axis = plt.subplots(figsize=(13.5, 8.5), layout="constrained")
            if scale == "symlog":
                axis.set_xscale("symlog", linthresh=LINEAR_THRESHOLD)
                ticks = [v for v in (0, .005, .01, .02, .05, .1, .2, .5, 1, 2, 3, 5, 10) if v <= xmax]
                axis.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
            axis.set_xlim(xmax, 0)
            axis.set_ylim(ymin, ymax)
            scale_label = f"　対称対数軸、{LINEAR_THRESHOLD:g}以下は線形" if scale == "symlog" else ""
            axis.set_xlabel("平均石損（石／着手）" + scale_label)
            axis.set_ylabel("対称性込み着手一致率（%）")
            axis.set_title(f"{LABELS[dataset]}（{next(iter(metrics.values()))['positions']:,}局面）")
            axis.grid(alpha=.25)
            labels = {}
            for key, order in series.items():
                color, style, marker = COLORS[key]
                ix = [names.index(n) for n in order]
                draw_tube(axis, tubes[key], color=color, alpha=.13)
                axis.plot(point[ix, 0], point[ix, 1] * 100, color=color, linestyle=style,
                          marker=marker, label=SERIES_LABELS.get(key, "Egaroucid"), clip_on=False)
                for j, name in enumerate(order):
                    if name in labels:
                        continue
                    text = caps.get(name, f"α={name[1:]}")
                    labels[name] = axis.annotate(text, (point[ix[j], 0], point[ix[j], 1] * 100), xytext=(9, 8),
                                                 textcoords="offset points", fontsize=10, color=color, zorder=7,
                                                 arrowprops={"arrowstyle": "-", "color": color, "lw": .65})
            axis.legend(ncol=3, loc="upper left", fontsize=10)
            issues = arrange_labels(fig, labels)
            for _ in range(2):
                if not issues["leader"]:
                    break
                crossed_labels = {name for name, _ in issues["leader"]}
                issues = arrange_labels(fig, labels, fixed_keys=labels.keys() - crossed_labels)
            if issues["leader"]:
                movable = {name for pairing in issues["leader"] for name in pairing}
                issues = arrange_labels(fig, labels, fixed_keys=labels.keys() - movable)
            fig.savefig(directory / f"{dataset}_{scale}.png", dpi=220)
            fig.savefig(directory / f"{dataset}_{scale}.pdf")
            plt.close(fig)
            (directory / f"{dataset}_{scale}_layout.json").write_text(json.dumps(issues, default=str), encoding="utf-8")
        eta = (monotonic() - started) * (len(datasets) - completed) / completed
        print(f"[plot] {completed}/{len(datasets)} {dataset}: linear + symlog PNG/PDF, ETA {eta:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=tuple(LABELS))
    args = parser.parse_args()
    with (args.output / "results.json").open(encoding="utf-8") as stream:
        result = json.load(stream)
    render(args.output, result, smoke=result["identity"]["limit"] is not None, only=args.datasets)
