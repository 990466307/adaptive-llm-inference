"""Plot paired reductions from published CSVs. No model or dataset needed."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent / "results" / "pixels" / "replication"
INK, GREY, GREEN = "#152F48", "#506A83", "#00796C"


def summary(name):
    with (ROOT / f"{name}_summary.csv").open() as stream:
        return {(r["dataset"], r["solver"]): r for r in csv.DictReader(stream)
                if r["metric"] == "pixel_sw2_sq"}


def timeline():
    fig = plt.figure(figsize=(12, 5.7))
    fig.text(.05, .88, "冻结各自的网络，调整四次预测速度的时刻", fontsize=21, weight="bold")
    fig.text(.05, .794, "圆点为每步起点，菱形为步内第二次预测。时间从 0 走到 1，终点无需再调用网络。",
             fontsize=12, color=GREY)
    ax = fig.add_axes([.235, .22, .683, .51])
    ax.set_xlim(-.025, 1.03)
    ax.set_ylim(-.52, 2.54)
    ax.set_axis_off()
    for i, (label, ds, method) in enumerate([("均匀中点法", "mnist", "midpoint"),
                                            ("数字 · 联合校准", "mnist", "both"),
                                            ("服饰 · 联合校准", "fashion", "both")]):
        with (ROOT.parent/f"{ds}_schedules.csv").open() as stream:
            r = next(r for r in csv.DictReader(stream) if r["solver"] == method)
        h, h2 = json.loads(r["widths"])
        c, c2 = json.loads(r["stages"])
        times = [0., h*c, h, h+h2*c2]
        y = 2-i
        ax.text(-.065, y, label, fontsize=14, ha="right", va="center")
        ax.plot([0,h], [y,y], color="#9CBBD4", lw=6, solid_capstyle="butt")
        ax.plot([h,1], [y,y], color="#A5DCD3", lw=6, solid_capstyle="butt")
        for j, x in enumerate(times):
            ax.scatter(x,y,s=103,marker="D" if j%2 else "o",color=GREEN if j%2 else INK,
                       zorder=3,edgecolor="white",lw=1)
            ax.text(x,y+.17,f"{x:.3f}" if x else "0",ha="center",va="bottom",fontsize=12)
        ax.plot([1,1],[y-.09,y+.09],lw=2,color=GREY)
        ax.text(1,y+.17,"1",ha="center",va="bottom")
    fig.text(.05,.104,f"以训练种子 0 为例。服饰模型第一次在步内预测速度的时刻从 0.250 调到 {times[1]:.3f}，第一步结束于 {times[2]:.3f}。",color=GREY)
    fig.text(.05,.047,"图中只画出调用时刻。两次速度的组合权重也随步内位置调整，以满足二阶 Runge–Kutta 条件。",color=GREY)
    fig.savefig(ROOT/"timeline.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.sans-serif": ["Hiragino Sans GB", "Noto Sans CJK SC",
                                             "Microsoft YaHei", "DejaVu Sans"],
                         "font.size": 12, "text.color": INK, "axes.titlecolor": INK,
                         "xtick.color": GREY, "ytick.color": INK})
    timeline()
    series = {k: summary(k) for k in ("main", "noise", "fresh")}
    rows = [("main", "time", "只调步长"), ("main", "stage", "只调步内位置"),
            ("main", "both", "联合校准"), ("noise", "both", "联合 · 五批噪声"),
            ("fresh", "both", "联合 · 换图复核"), ("fresh", "transferred", "迁移 · 换图复核")]
    fig = plt.figure(figsize=(13, 7.1))
    fig.text(.047, .908, "四次网络调用下，哪些调整能降低像素分布误差？", fontsize=21, weight="bold")
    fig.text(.047, .844, "相对均匀中点法的误差降幅，越大越好。每个圆点代表一次独立训练，菱形与右侧数值表示三次平均。",
             fontsize=12, color=GREY)
    for i, (ds, title) in enumerate([("mnist", "MNIST   /   数字"), ("fashion", "Fashion-MNIST   /   服饰")]):
        ax = fig.add_axes([.198+i*.411, .205, .305, .541])
        ax.set_title(title, loc="left", pad=14, fontsize=15, weight="bold")
        ax.set_ylim(5.65, -.65)
        ax.set_xlim(-10, 80)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_yticks(range(len(rows)), [r[2] for r in rows] if i == 0 else [])
        ax.tick_params(length=0, pad=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#E1EAF1", zorder=0)
        ax.axvline(0, color="#95A9B9", lw=1)
        ax.axhline(2.5, color="#B3C6D3", lw=1, ls="--")
        for j, (name, solver, _) in enumerate(rows):
            r = series[name][ds, solver]
            values = [float(r[f"seed_{s}_gain"]) for s in range(3)]
            avg = float(r["gain_pct"])
            color = GREEN if solver=="both" else ("#A4551C" if solver=="transferred" else GREY)
            ax.plot([min(values), max(values)], [j+.29, j+.29], lw=2, color=color, alpha=.45)
            ax.scatter(values, [j-.29, j-.105, j+.08], s=32, facecolor="white", edgecolor=color, lw=1.5, zorder=3)
            ax.scatter([avg], [j+.29], s=55, marker="D", color=color, edgecolor="white", zorder=4)
            ax.text(1.035, j, f"{avg:.1f}%", transform=ax.get_yaxis_transform(), va="center",
                    color=color, weight="bold", fontsize=13)
    fig.text(.047, .082, "上三行使用每组 1,024 张测试图。下三行依次为五轮均值、另取 933 张图复核、在这 933 张上跨数据集借用参数。",
             color=GREY, fontsize=11)
    fig.text(.047, .039, "指标为平方切片 Wasserstein 距离。只在同一模型和同一批样本内配对计算降幅。", color=GREY, fontsize=11)
    fig.savefig(ROOT / "replication.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
