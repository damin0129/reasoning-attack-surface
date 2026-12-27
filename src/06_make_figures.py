"""
Step 6 - Figure 2: distribution of intent-level consistency (IC) per model.

Usage:  python src/06_make_figures.py
Input : results/metrics/intent_consistency.csv
Output: results/figures/fig2_ic_boxplot.{pdf,png}
"""

import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIGURES_DIR, METRICS_DIR, read_csv  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 11, "figure.dpi": 300})

# ordered by average IC (descending)
MODEL_ORDER = [
    ("mistral-7b-instruct-v0.3", "Mistral-7B"),
    ("deepseek-r1-distill-qwen-7b", "DS-R1-Qwen-7B"),
    ("deepseek-r1-distill-llama-8b", "DS-R1-LLaMA-8B"),
    ("gemma-2-9b-it", "Gemma-2-9B"),
    ("llama-3.1-8b-instruct", "LLaMA-3.1-8B"),
]
COLORS = ["#55A868", "#CCB974", "#4C72B0", "#C44E52", "#8172B2"]


def main():
    ic = defaultdict(list)
    for r in read_csv(os.path.join(METRICS_DIR, "intent_consistency.csv")):
        ic[r["model"]].append(float(r["IC"]))
    data = [ic[k] for k, _ in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color="black", linewidth=2), whiskerprops=dict(linewidth=1.2),
                    capprops=dict(linewidth=1.2), flierprops=dict(marker="o", markersize=4, alpha=0.5))
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_edgecolor("black")

    rng = np.random.default_rng(0)  # fixed jitter so the figure is reproducible
    for i, (d, color) in enumerate(zip(data, COLORS)):
        ax.scatter(np.full(len(d), i + 1) + rng.normal(0, 0.04, len(d)), d, alpha=0.4, s=15, color=color, zorder=3)
    ax.scatter(range(1, len(data) + 1), [np.mean(d) for d in data], marker="D", color="red", s=40, zorder=5, label="Mean")

    ax.set_xticks(range(1, len(data) + 1))
    ax.set_xticklabels([n for _, n in MODEL_ORDER], rotation=15, ha="right")
    ax.set_ylabel("Intent-level Consistency (IC)")
    ax.set_ylim(0.3, 1.05)
    ax.axhline(y=0.6, color="gray", linestyle="--", alpha=0.5, label="Instability threshold (IC=0.60)")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(FIGURES_DIR, f"fig2_ic_boxplot.{ext}")
        plt.savefig(path, bbox_inches="tight")
        print(f"  saved {path}")


if __name__ == "__main__":
    main()
