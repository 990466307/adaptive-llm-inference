"""Draw the first generated examples with no ranking or manual sample selection."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pixel_train import DIR
from image_eval import model, rng
from images import DIR as PCA, decode
from evaluate import rollout

BLUE = "#43678A"
GREEN = "#007C70"
INK = "#132D45"


def samples(ds, n=12):
    bank=torch.load(DIR/f"{ds}_samples.pt",weights_only=True)
    pca=torch.load(PCA/f"{ds}_pca.pt",weights_only=True)
    x=torch.randn(1024,32,generator=rng(9013))
    old=rollout(model(ds,"ot",0),x,torch.tensor([.5,.5]),midpoint=True)
    items=[("PCA + 中点",decode(old,pca))]
    for key, label in [("euler","均匀 Euler"),("midpoint","均匀中点"),("both","联合校准"),("reference","64 次参考")]:
        items.append((label,((bank[key]+1)*.5).clamp(0,1)))
    for name, images in items:
        yield name, images[:n].reshape(-1,28,28).permute(1,0,2).reshape(28,-1)


def main():
    torch.set_num_threads(1)
    with (DIR/"metrics.csv").open() as f:
        rows={(r["dataset"],r["solver"]):r for r in csv.DictReader(f)}
    plt.rcParams.update({"font.sans-serif":["Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","DejaVu Sans"],
                         "font.size":11, "text.color":INK, "axes.titlecolor":INK,
                         "xtick.color":"#50677A","ytick.color":INK})
    fig=plt.figure(figsize=(13,8.1))
    fig.text(.042,.922,"只用四次网络调用生成图像",fontsize=21,weight="bold")
    fig.text(.042,.866,"像素空间 U-Net    /    先固定模型，再分别调整两步的时间长度和每步内部取样位置。",fontsize=12,color="#48617C")
    for i,(ds,title) in enumerate([("mnist","MNIST   ·   手写数字"),("fashion","Fashion-MNIST   ·   服饰")]):
        x=.115+.474*i
        fig.text(x,.805,title,fontsize=14,weight="bold")
        for j,(label,y) in enumerate(samples(ds)):
            ax=fig.add_axes([x,.723-j*.068,.372,.061])
            ax.imshow(y,cmap="gray",vmin=0,vmax=1,interpolation="nearest",aspect="equal")
            ax.set_axis_off()
            ax.text(-.022,.50,label,ha="right",va="center",transform=ax.transAxes,
                    weight="bold" if j==3 else "normal",color=GREEN if j==3 else INK)
        ax=fig.add_axes([x,.164,.365,.196])
        labels=["均匀中点","只调步长","只调位置","联合校准"]
        vals=np.array([float(rows[ds,k]["pixel_sw2_sq"]) for k in ("midpoint","time","stage","both")])
        ax.barh(range(4),vals,color=[BLUE,"#869EB4","#869EB4",GREEN],height=.62)
        ax.set_yticks(range(4),labels)
        ax.set_xticks([])
        ax.set_xlim(0,max(vals)*1.23)
        ax.set_ylim(3.5,-.5)
        ax.tick_params(length=0,pad=8)
        for j,v in enumerate(vals):
            ax.text(v+max(vals)*.02,j,f"{v:.5f}",ha="left",va="center",fontsize=10)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title("像素分布误差   /   越小越好",fontsize=11,loc="left",pad=9)
    fig.text(.042,.087,"首行来自独立的 PCA 模型，与其余各行不逐列对应。后四行使用相同的前 12 个测试噪声，末行是 64 次调用的数值参考。",fontsize=10)
    fig.text(.042,.045,"下图为 1,024 个生成样本与独立测试图像的平方切片 Wasserstein 距离。每个数据集训练一个像素模型，两图横轴范围不同。",fontsize=10,color="#48617C")
    fig.savefig(DIR/"comparison.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
