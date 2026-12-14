"""Figures for the four-response checkpoint in the MATH bank."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#142e46"
TEAL = "#04796f"
BLUE = "#4164b4"
GREY = "#50657a"
plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "xtick.color": GREY, "ytick.color": GREY, "text.color": INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "font.size": 11,
})


def canvas(title, subtitle):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=.075, right=.965, bottom=.20, top=.72, wspace=.25)
    fig.text(.04, .895, title, fontsize=19, weight="bold")
    fig.text(.04, .82, subtitle, color=GREY, fontsize=11)
    return fig, axes


def percentage_axis(ax):
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="#dde5ed")
    ax.set_axisbelow(True)


def plot_consensus(consensus, cost, out):
    fig, (left, right) = canvas(
        "前四次回答有多少共识？",
        "Qwen2.5-7B-Instruct    /    MATH 验证集 200 题    /    按原始顺序逐次读取回答",
    )
    votes = consensus.query("dataset == 'math' and split == 'dev'")
    left.set_title("按最高票数分组的答题准确率", loc="left", color=INK, pad=10)
    percentage_axis(left)
    left.bar(votes.votes, votes.accuracy, width=.58, color=TEAL)
    left.set_xticks(votes.votes, [f"{r.votes} 票\n{r.correct}/{r.n} 题答对" for r in votes.itertuples()])
    for r in votes.itertuples():
        left.text(r.votes, r.accuracy + .03, f"{r.accuracy:.1%}", ha="center", color=TEAL)

    right.set_title("平均每题输出 Token 数", loc="left", color=INK, pad=10)
    policies = cost.query("dataset == 'math' and split == 'dev'").set_index("policy")
    names = ["fixed_4", "fixed_8", "stop_at_3_of_4", "fixed_16"]
    labels = ["固定 4 次", "固定 8 次", "至少 3 票就停", "固定 16 次"]
    right.set_xlim(0, policies.mean_tokens.max() * 1.27)
    right.set_ylim(-.2, 3.95)
    right.set_xticks([])
    right.set_yticks([])
    for y, name, label in zip(range(3, -1, -1), names, labels):
        row = policies.loc[name]
        right.barh(y, row.mean_tokens, height=.28, color=TEAL if "stop" in name else BLUE)
        right.text(0, y + .28, label)
        right.text(right.get_xlim()[1], y + .28, f"准确率 {row.accuracy:.1%}", ha="right")
        right.text(row.mean_tokens + 160, y, f"{row.mean_tokens:,.0f}", va="center")
    fig.text(.04, .038, "提前停止规则在第 4 次检查，有答案获得至少 3 票就停止，否则采样至 16 次。平票时选最早出现的答案。", color=GREY)
    fig.savefig(out / "consensus.png", dpi=180)
    plt.close(fig)


def plot_diversity(diversity, out):
    fig, axes = canvas(
        "最高票数相同时，推理文本差异较大的题答得更准吗？",
        "MATH    /    前四次回答    /    每个票数组按训练集文本差异中位数分组，沿用同一阈值检查验证集",
    )
    for ax, split, label in zip(axes, ["train", "dev"], ["训练集", "验证集"]):
        frame = diversity.query("dataset == 'math' and split == @split and feature == 'text'")
        ax.set_title(f"{label}   ·   {frame.n.sum()} 题", loc="left", pad=10, color=INK)
        percentage_axis(ax)
        for high, offset, color in [(False, -.17, BLUE), (True, .17, TEAL)]:
            part = frame[frame.high == high]
            ax.bar(part.votes + offset, part.accuracy, width=.30, color=color,
                   label="差异较大" if high else "差异较小")
            for r in part.itertuples():
                ax.text(r.votes + offset, r.accuracy + .025, f"{r.accuracy:.0%}",
                        ha="center", color=color, fontsize=10)
        counts = frame.pivot(index="votes", columns="high", values="n")
        ax.set_xticks(counts.index, [f"{v} 票\n{lo} / {hi}" for v, (lo, hi) in zip(counts.index, counts.values)])
        ax.legend(loc="upper left", frameon=False, fontsize=10)
    fig.text(.04, .038, "柱下数字为两组题数（差异较小 / 较大）。文本差异衡量措辞的重合程度，无法直接判定解题方法是否独立。", color=GREY)
    fig.savefig(out / "diversity.png", dpi=180)
    plt.close(fig)
