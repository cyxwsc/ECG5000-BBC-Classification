"""Generate the exploratory overview figure for BBC News."""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BBC_LABELS, BBC_NAMES_ZH, COLORS, PROCESSED, RESULTS, configure_plotting, save_figure
from textcnn_utils import tokenize


def main() -> None:
    configure_plotting()
    out = RESULTS / "bonus_bbc" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    dfs = {s: pd.read_csv(PROCESSED / "bbc" / f"{s}.csv") for s in ["train", "val", "test"]}

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.15), gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax = axes[0]
    x = np.arange(5)
    width = 0.26
    for k, (split, color) in enumerate(
        [("train", COLORS["blue"]), ("val", COLORS["teal"]), ("test", COLORS["gold"])]
    ):
        counts = Counter(dfs[split].category)
        vals = [counts[label] for label in BBC_LABELS]
        bars = ax.bar(x + (k - 1) * width, vals, width, color=color, label=f"{split}（n={len(dfs[split])}）")
        for bar, value in zip(bars, vals):
            ax.annotate(str(value), (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.2)
    ax.set_xticks(x, [BBC_NAMES_ZH[label] for label in BBC_LABELS])
    ax.set_xlabel("新闻类别")
    ax.set_ylabel("文章数")
    ax.set_ylim(0, max(Counter(dfs["train"].category).values()) * 1.22)
    ax.set_title("(a) 各类别的分组划分")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    bins = np.linspace(0, 1300, 53)
    colors = {"train": COLORS["blue"], "val": COLORS["teal"], "test": COLORS["gold"]}
    for split in ["train", "val", "test"]:
        lengths = [len(tokenize(t)) for t in dfs[split].text]
        ax.hist(lengths, bins=bins, histtype="stepfilled", alpha=0.28, color=colors[split], edgecolor=colors[split], label=split)
    ax.axvline(512, color=COLORS["red"], lw=1.4, ls="--")
    ax.text(522, ax.get_ylim()[1] * 0.90, "截断位置\nmax_len=512", fontsize=8.2, color=COLORS["red"], va="top")
    ax.set_xlim(0, 1300)
    ax.set_xlabel("词元数（正则分词后）")
    ax.set_ylabel("文章数")
    ax.set_title("(b) 词元长度分布")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("BBC News 数据集探索：五类新闻的划分与长度分布", y=1.01, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out / "fig_b01_bbc_overview.png")
    print("saved", out / "fig_b01_bbc_overview.png")


if __name__ == "__main__":
    main()
