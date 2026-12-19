"""Show the clock intervention and paired relative endpoint errors."""
import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clocks import DEST, AMPLITUDE, NFE
from train import METHODS, SEEDS

ALPHAS = [0., AMPLITUDE, -AMPLITUDE]
COLORS = ["#48647e", "#078078", "#bd6022"]
LABELS = ["原始速度", "两端快、中间慢", "两端慢、中间快"]


def summarize():
    pairs = defaultdict(dict)
    with (DEST/"scores.csv").open() as f:
        for row in csv.DictReader(f):
            key = (row["task"], row["method"], int(row["seed"]), float(row["amplitude"]), row["solver"])
            h = json.loads(row["widths"])
            assert len(h)*(2 if key[-1]=="midpoint" else 1)==NFE and min(h)>0
            assert abs(sum(h)-1)<1e-5
            assert row["schedule"] not in pairs[key]
            pairs[key][row["schedule"]] = row
    assert len(pairs)==5*len(METHODS)*len(SEEDS)*len(ALPHAS)*2
    records = []
    for (task,method,seed,alpha,solver),pair in pairs.items():
        a,b = pair["uniform"],pair["tuned"]
        records.append(dict(task=task,method=method,seed=seed,amplitude=alpha,solver=solver,
                       endpoint_gain=1-float(b["endpoint_mse"])/float(a["endpoint_mse"]),
                       distribution_gain=1-float(b["distribution_error"])/float(a["distribution_error"]),
                       length_excess=float(a["length_excess"]),variation=float(a["velocity_variation"])))
    with (DEST/"paired.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    return records


def main():
    rows = summarize()
    plt.rcParams.update({"font.sans-serif":["Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","DejaVu Sans"],
                         "font.size":11, "text.color":"#132f46", "axes.titlecolor":"#132f46",
                         "xtick.color":"#50677a","ytick.color":"#50677a","axes.unicode_minus":False})
    fig,axes = plt.subplots(1,2,figsize=(13,6.4))
    fig.subplots_adjust(top=.73,bottom=.285,left=.085,right=.965,wspace=.28)
    fig.text(.04,.9,"固定模型和路径，只改变沿途速度",fontsize=21,weight="bold")
    fig.text(.04,.823,"相同起点、相同精确终点，每次调用网络 4 次。调整采样时间后，少步求解的终点误差能降低多少？",color="#50677a")
    ax,chart = axes
    ax.set_title("三种速度下的路径进度",loc="left",pad=12,fontsize=13)
    t = np.linspace(0,1,201)
    for a,c,label in zip(ALPHAS,COLORS,LABELS):
        ax.plot(t,t+a*np.sin(2*np.pi*t)/(2*np.pi),color=c,label=label,lw=2.5)
    ax.set_xlabel("求解时间",labelpad=6)
    ax.set_ylabel("原路径对应时刻",labelpad=6)
    chart.set_title("优化时间表后的平均终点误差降幅",loc="left",pad=12,fontsize=13)
    chart.set_ylim(0,80)
    chart.set_yticks([0,20,40,60,80],["0%","20%","40%","60%","80%"])
    configs = [("euler","independent"),("euler","ot"),("midpoint","independent"),("midpoint","ot")]
    for g,(solver,method) in enumerate(configs):
        for j,(a,c) in enumerate(zip(ALPHAS,COLORS)):
            vals = [r["endpoint_gain"] for r in rows if
                    (r["solver"],r["method"],r["amplitude"])==(solver,method,a)]
            assert len(vals)==15
            x = g+(j-1)*.245
            v = np.mean(vals)*100
            chart.bar(x,v,color=c,width=.222)
            chart.text(x,v+1.6,f"{v:.1f}",ha="center",fontsize=9)
    chart.set_xticks(range(4),["Euler\n随机配对","Euler\n最优传输","中点法\n随机配对","中点法\n最优传输"])
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y",color="#DFE8EE")
        axis.tick_params(length=0,pad=6)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.5,.136),frameon=False,ncol=3)
    fig.text(.04,.059,"每根柱为 5 个任务 × 3 个种子的相对降幅均值，参照同一种速度、同一求解器的均匀时间表。终点误差与生成分布误差分别评估。",fontsize=10,color="#50677a")
    fig.savefig(DEST/"clocks.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
