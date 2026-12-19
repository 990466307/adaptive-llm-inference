"""Summarize image results and show uncurated seed-0 samples."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import BUDGETS, rollout
from image_eval import inputs, model
from images import DIR, SOURCES, decode, encode, pixels
from train import METHODS, SEEDS

SOLVERS = ["uniform", "midpoint", "local", "global", "local_global"]
DISPLAY = {"uniform":"均匀 Euler", "local_global":"优化 Euler", "midpoint":"中点法"}
COLORS = ["#516F91", "#078579", "#B15C23"]


def summarize(rows):
    table = []
    for ds in SOURCES:
        for method in METHODS:
            for k in BUDGETS:
                for solver in SOLVERS:
                    group = [r for r in rows if (r["dataset"], r["method"], int(r["nfe"]), r["solver"])
                             == (ds, method, k, solver)]
                    assert sorted(int(r["seed"]) for r in group) == list(SEEDS)
                    metrics = {}
                    for key in ["sw2_sq", "endpoint_mse", "rk4_sw2_sq", "real_pair_sw2_sq", "setup_seconds"]:
                        samples = [float(r[key]) for r in group]
                        metrics[key] = np.mean(samples)
                        metrics[key+"_sd"] = np.std(samples, ddof=1)
                    table.append(dict(dataset=ds, method=method, nfe=k, solver=solver, **metrics))
    with (DIR/"summary.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    return table


def make_strip(y):
    return y.reshape(-1,28,28).permute(1,0,2).reshape(28,-1).numpy()


def main():
    torch.set_num_threads(1)
    with (DIR/"scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    table = summarize(rows)
    plt.rcParams.update({"font.sans-serif":["Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","DejaVu Sans"],
                         "font.size":11, "text.color":"#142e46", "axes.titlecolor":"#142e46",
                         "xtick.color":"#536B86", "ytick.color":"#536B86"})
    fig = plt.figure(figsize=(13,8.3))
    fig.text(.045,.923,"同样调用网络 4 次，哪种方法生成的分布更接近真实图像？",weight="bold",fontsize=19)
    fig.text(.045,.866,"32 维 PCA 空间    /    误差越低越好。柱高是 3 个训练种子的均值，误差线为种子间标准差。",color="#516980")
    for i,(ds,title) in enumerate(zip(SOURCES,["MNIST   ·   手写数字","Fashion-MNIST   ·   服饰"])):
        left = .11+.475*i
        ax = fig.add_axes([left,.516,.375,.26])
        ax.set_title(title,loc="left",pad=12,weight="bold",fontsize=14)
        ax.set_ylim(0,.08)
        ax.set_yticks([0,.02,.04,.06,.08])
        ax.set_xticks([0,1],["随机配对","最优传输配对"])
        ax.grid(axis="y",color="#e4e9ef")
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
        for side in ax.spines.values():
            side.set_visible(False)
        for j, (solver, label) in enumerate(DISPLAY.items()):
            subset = [r for r in table if r["dataset"]==ds and r["nfe"]==4 and r["solver"]==solver]
            means = [r["sw2_sq"] for r in subset]
            stdev = [r["sw2_sq_sd"] for r in subset]
            pos = np.arange(2)+(j-1)*.245
            ax.bar(pos,means,width=.218,yerr=stdev,color=COLORS[j],label=label,
                   error_kw={"ecolor":"#344B64","capsize":3,"lw":1})
            for x,v,e in zip(pos,means,stdev):
                ax.text(x,v+e+.0018,f"{v:.4f}",ha="center",fontsize=9)
        if i == 0:
            fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="center", bbox_to_anchor=(.53,.434), frameon=False)
        pca = torch.load(DIR/f"{ds}_pca.pt",weights_only=True)
        net = model(ds, "ot", 0)
        strips = [("测试图重建",decode(encode(pixels(ds, False)[:12], pca), pca))]
        for solver,label in DISPLAY.items():
            row = next(r for r in rows if r["dataset"]==ds and r["seed"]=="0" and
                       r["method"]=="ot" and r["nfe"]=="4" and r["solver"]==solver)
            z = rollout(net, inputs(0), torch.tensor(json.loads(row["widths"])), midpoint=solver=="midpoint")
            strips.append((label,decode(z[:12],pca)))
        for j,(label,y) in enumerate(strips):
            a = fig.add_axes([left-.002,.323-j*.069,.378,.063])
            a.imshow(make_strip(y),cmap="gray",vmin=0,vmax=1,interpolation="nearest",aspect="equal")
            a.set_axis_off()
            a.text(-.02,.5,label,transform=a.transAxes,ha="right",va="center",fontsize=10)
    fig.text(.039,.064,"上图使用平方切片 Wasserstein 距离。下图首行是独立测试图像经 PCA 重建的示例，与生成样本不配对。",fontsize=10)
    fig.text(.039,.026,"其余三行采用最优传输配对模型、种子 0 和相同的前 12 个噪声向量，未筛选样本。图像模糊受压缩和模型能力限制。",fontsize=10,color="#536B86")
    fig.savefig(DIR/"comparison.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
