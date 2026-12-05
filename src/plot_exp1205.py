"""Render the 1205 results and the three-seed CompGCN error bars."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "hasMetal": "Metal precursor",
    "hasLinker": "Organic ligand",
    "hasSolvent": "Solvent",
    "hasSolution": "Solution",
    "hasMethod": "Method",
    "hasOperation": "Operation",
    "hasOtherPrecursor": "Other precursor",
    "hasTemperatureRange": "Temperature range",
    "hasTimeRange": "Time range",
    "macro": "Macro average",
}


def plot(output, bars, results):
    methods = ("frequency", "kernel3")
    colors = ("#767a80", "#c27b28", "#215b78")
    titles = ("Training frequency", "Kernel-3 neighbors", "CompGCN (mean ± SD)")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True, layout="constrained")
    x = np.arange(len(LABELS))
    for ax, metric, label in zip(
        axes.flat,
        ("mrr", "hits_at_1", "hits_at_3", "hits_at_10"),
        ("MRR", "Hits@1", "Hits@3", "Hits@10"),
    ):
        for method, color, title, offset in zip(methods, colors, titles, (-0.21, 0)):
            by_relation = {
                row["relation"]: row[metric]
                for row in results
                if row["model"] == method
            }
            ax.scatter(
                [by_relation[rel] for rel in LABELS],
                x + offset,
                color=color,
                s=22,
                label=title,
            )
        by_relation = {row["relation"]: row for row in bars if row["metric"] == metric}
        ax.errorbar(
            [by_relation[rel]["mean"] for rel in LABELS],
            x + 0.21,
            xerr=[by_relation[rel]["sample_sd"] for rel in LABELS],
            color=colors[-1],
            capsize=3,
            fmt="o",
            markersize=4,
            label=titles[-1],
        )
        ax.set(
            xlabel=label,
            xlim=(0, 1.04),
            yticks=x,
            yticklabels=list(LABELS.values()),
            ylim=(len(x) - 0.45, -0.5),
        )
        ax.grid(axis="x", color="#dadde0", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0, 0].legend(
        loc="upper center", bbox_to_anchor=(0.8, 1.25), ncols=3, frameon=False
    )
    fig.suptitle("1205 DOI benchmark")
    fig.savefig(output / "compgcn_seed_error_bars.pdf", metadata={"CreationDate": None})
    fig.savefig(output / "compgcn_seed_error_bars.png", dpi=200)
    plt.close(fig)
