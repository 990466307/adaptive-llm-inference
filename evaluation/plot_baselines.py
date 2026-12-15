"""Draw validation trade-offs from the saved benchmark results."""

import matplotlib
import pandas as pd
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from evaluation.benchmark import OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STYLE = {
    "SC": ("固定采样", "#627287", "o"),
    "First-to-K": ("率先达到 K 票", "#4472c4", "s"),
    "Margin": ("领先票数", "#008473", "D"),
    "Entropy": ("信息熵", "#ac5a19", "^"),
    "AC": ("自适应一致性", "#9b4c98", "P"),
    "Check-4": ("第 4 次检查", "#be4655", "X"),
}


def plot():
    table = pd.read_csv(OUT / "dev_summary.csv")
    plt.rcParams.update({
        "font.sans-serif": ["Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "font.size": 11, "text.color": "#142e46", "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#b7c5d0",
        "xtick.color": "#43576a", "ytick.color": "#43576a",
    })
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.1))
    fig.subplots_adjust(left=.075, right=.97, bottom=.23, top=.75, wspace=.24)
    fig.text(.043, .91, "采样成本与答题准确率", fontsize=20, weight="bold")
    rounds = int(table.repeats.iloc[0])
    fig.text(.043, .84, f"Qwen2.5-7B-Instruct   /   每个验证集 200 题   /   每题 16 条回答，随机重排 {rounds} 轮取平均")
    for ax, dataset in zip(axes, ["math", "gsm8k"]):
        subset = table[table.dataset == dataset]
        ax.set_title(dataset.upper(), loc="left", pad=10, color="#142e46", weight="bold")
        for method, (label, color, marker) in STYLE.items():
            points = subset[subset.method == method].sort_values("mean_tokens")
            ax.plot(points.mean_tokens, points.accuracy, marker=marker, color=color,
                    label=label, markersize=5, linewidth=1.6, alpha=.9)
        ax.grid(axis="both", color="#e0e7ec", linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("每题平均输出 Token 数", labelpad=8, color="#43576a")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xlim(left=0)
        ax.margins(y=.09)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6,
               frameon=False, bbox_to_anchor=(.5, .055))
    fig.text(.045, .024, "每个点对应一组停止参数，两图坐标范围不同。左上方代表更低成本和更高准确率。", color="#50657a", fontsize=10)
    fig.savefig(OUT / "accuracy_cost.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
