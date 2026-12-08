# figures for the report. each function saves one png.

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OBJECTIVES = ["overall_error", "worst_borough_error", "severe_error"]
LABELS = {
    "overall_error": "Overall error",
    "worst_borough_error": "Worst-borough error",
    "severe_error": "Severe error",
}
# representative solutions get the first three categorical colors
REP_COLORS = {"best_accuracy": "#257de0", "compromise": "#f47230", "fewest_severe": "#00b894"}
REP_NAMES = {"best_accuracy": "Best accuracy", "compromise": "Compromise", "fewest_severe": "Fewest severe"}
BASE_MARKERS = {"lbfgs": ("*", "L-BFGS"), "sgd": ("X", "SGD")}
GRAY = "#b0b0b0"
INK = "#333333"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
    "axes.labelcolor": INK,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
})


def tradeoffs(ref, reps, baselines, split, path):
    # pairwise scatter of the reference set, with baselines and representatives marked
    pairs = [(0, 1), (0, 2), (1, 2)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (i, j) in zip(axes, pairs):
        x, y = OBJECTIVES[i], OBJECTIVES[j]
        ax.scatter(ref[f"{x}_{split}"], ref[f"{y}_{split}"], s=12, color=GRAY, label="NSGA-II reference set")
        for name, row in reps.iterrows():
            ax.scatter(row[f"{x}_{split}"], row[f"{y}_{split}"], s=60, color=REP_COLORS[name],
                       edgecolor="white", linewidth=1.5, zorder=3, label=REP_NAMES[name])
        for name, row in baselines.iterrows():
            marker, label = BASE_MARKERS[name]
            ax.scatter(row[f"{x}_{split}"], row[f"{y}_{split}"], s=90, marker=marker, color=INK,
                       zorder=4, label=label)
        ax.set_xlabel(LABELS[x])
        ax.set_ylabel(LABELS[y])
        ax.grid(color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parallel(ref, reps, baselines, split, path):
    # each line is one model; axes are min-max scaled over everything plotted
    cols = [f"{o}_{split}" for o in OBJECTIVES]
    everything = pd.concat([ref[cols], reps[cols], baselines[cols]])
    lo, hi = everything.min(), everything.max()

    def scaled(row):
        return [(row[c] - lo[c]) / (hi[c] - lo[c]) for c in cols]

    xs = range(len(cols))
    fig, ax = plt.subplots(figsize=(7, 4))
    for _, row in ref.iterrows():
        ax.plot(xs, scaled(row), color=GRAY, linewidth=0.8, alpha=0.6)
    for name, row in reps.iterrows():
        ax.plot(xs, scaled(row), color=REP_COLORS[name], linewidth=2.5, label=REP_NAMES[name], zorder=3)
    for name, row in baselines.iterrows():
        marker, label = BASE_MARKERS[name]
        ax.plot(xs, scaled(row), color=INK, linewidth=1.5, linestyle="--", marker=marker,
                markersize=9, label=label, zorder=4)

    ax.set_xticks(list(xs))
    ax.set_xticklabels([LABELS[o] for o in OBJECTIVES])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["best", "worst"])
    for i, c in enumerate(cols):
        ax.axvline(i, color="#888888", linewidth=0.8)
        box = dict(facecolor="white", edgecolor="none", pad=1)
        ax.text(i, -0.06, f"{lo[c]:.3f}", ha="center", va="top", fontsize=8, color="#666666", bbox=box)
        ax.text(i, 1.04, f"{hi[c]:.3f}", ha="center", va="bottom", fontsize=8, color="#666666", bbox=box)
    ax.set_ylim(-0.12, 1.1)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=16)
    ax.legend(loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.18), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def hypervolume(curves, path):
    # curves: {label: dataframe with nfe and hypervolume}
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for color, (label, hv) in zip(colors, curves.items()):
        ax.plot(hv["nfe"], hv["hypervolume"], color=color, linewidth=2, label=label)
    ax.set_xlabel("Function evaluations (NFE)")
    ax.set_ylabel("Hypervolume")
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_xlim(0, 102000)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def borough_errors(table, counts, path):
    # table: rows are models, columns are boroughs, values are test error
    # counts: number of test listings in each borough
    models = list(table.index)
    boroughs = list(table.columns)
    colors = [INK, "#888888"] + [REP_COLORS[m] for m in models if m in REP_COLORS]
    names = [BASE_MARKERS[m][1] if m in BASE_MARKERS else REP_NAMES[m] for m in models]
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, (model, color, name) in enumerate(zip(models, colors, names)):
        xs = [i + (k - (len(models) - 1) / 2) * width for i in range(len(boroughs))]
        ax.bar(xs, table.loc[model], width=width * 0.9, color=color, label=name)
    ax.set_xticks(range(len(boroughs)))
    ax.set_xticklabels([f"{bb}\n(n = {counts[bb]:,})" for bb in boroughs])
    ax.set_ylabel("Test error")
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.12), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
