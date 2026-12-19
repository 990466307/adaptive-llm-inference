"""Make the pilot figure from saved predictions' schedules and model weights."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import BUDGETS, TEST, rollout
from train import METHODS, OUT, load, sample

NAMES = {"uniform":"等间隔 Euler", "local":"局部误差选点", "global":"直接优化终点",
         "local_global":"局部选点后优化终点", "midpoint":"中点法"}
PALETTE = ["#8596A8", "#DC8A3A", "#715DB4", "#007E70", "#285997"]
INK = "#182E45"


def main():
    torch.set_num_threads(1)
    with (OUT/"scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({"font.sans-serif":["Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus":False, "axes.titlecolor":INK, "text.color":INK,
                         "xtick.color":"#486073", "ytick.color":"#486073", "font.size":11})
    fig=plt.figure(figsize=(13, 7.8))
    fig.text(.05,.917,"只调用 4 次网络，采样时间该怎么分？", fontsize=22, weight="bold")
    fig.text(.05,.858,"高斯噪声生成八个点簇    /    相同的初始噪声，比较训练时的配对方法和推理时的时间安排。", color="#456079",fontsize=12)
    charts=fig.add_gridspec(1,5,left=.045,right=.96,top=.79,bottom=.535,wspace=.12)
    x=sample("normal",TEST,torch.Generator().manual_seed(20000))
    target=sample("eight",TEST,torch.Generator().manual_seed(30000))
    fig_data = [("目标分布",target,"#283F53")]
    for method, title in zip(METHODS,["随机配对","最优传输配对"]):
        net=load("normal","eight",method,0)
        for solver, suffix, color in [("uniform","等间隔", "#557699"),("local_global","优化后", "#007E70")]:
            row=next(r for r in rows if (r["source"],r["target"],r["method"],r["solver"],r["seed"],r["nfe"])==
                     ("normal","eight",method,solver,"0","4"))
            y=rollout(net,x,torch.tensor(json.loads(row["widths"])))
            fig_data.append((title+" · "+suffix,y,color))
    for i,(title,y,color) in enumerate(fig_data):
        ax=fig.add_subplot(charts[0,i])
        ax.set_title(title,fontsize=11,pad=8)
        ax.set_aspect("equal")
        ax.set_facecolor("#F1F5F8")
        ax.scatter(*y.T,s=3,c=color,alpha=.55,linewidths=0)
        ax.set(xlim=(-4.2,4.2),ylim=(-4.2,4.2),xticks=[],yticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
    part=fig.add_gridspec(1,2,left=.075,right=.95,top=.414,bottom=.168,wspace=.26)
    table=[]
    for j,(method,title) in enumerate(zip(METHODS,["随机配对  I-CFM","最优传输配对  OT-CFM"])):
        ax=fig.add_subplot(part[0,j])
        ax.set_title(title+"    /    平均分布误差",loc="left",pad=10,fontsize=12,weight="bold")
        for z,(solver,display) in enumerate(NAMES.items()):
            values=[]
            for budget in BUDGETS:
                subset=[r for r in rows if (r["method"],r["solver"],int(r["nfe"]))==(method,solver,budget)]
                assert len(subset)==9
                v=np.mean([float(r["w2_sq"]) for r in subset])
                values.append(v)
                table.append([method,solver,budget,v,np.mean([float(r["endpoint_mse"]) for r in subset])])
            ax.plot(range(3),values,color=PALETTE[z],label=display,marker="os^D+"[z],
                    linewidth=2 if z==3 else 1.55,markersize=5,linestyle="--" if z==2 else "-")
        ax.grid(axis="y",color="#DDE7ED")
        ax.set_xticks(range(3),["2 次","4 次","8 次"])
        ax.tick_params(length=0,pad=7)
        ax.set_ylim((0,2.5) if j==0 else (.24,.26))
        for s in ax.spines.values():
            s.set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(),ncol=5,loc="lower center",bbox_to_anchor=(.5,.044),frameon=False)
    fig.text(.05,.019,"上图为种子 0 的示例。下图为三个任务、每个任务三个种子的平均平方 Wasserstein 距离，越低越好。两图纵轴刻度不同，部分曲线重合。",fontsize=10,color="#486073")
    fig.savefig(OUT/"overview.png",dpi=158)
    plt.close(fig)
    with (OUT/"summary.csv").open("w",newline="") as f:
        w=csv.writer(f, lineterminator="\n")
        w.writerow(["method","solver","nfe","mean_w2_sq","mean_endpoint_mse"])
        w.writerows(table)


if __name__=="__main__":
    main()
