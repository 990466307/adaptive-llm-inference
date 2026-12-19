# When Do Sampling Schedules Matter in Flow Matching?

**少步生成时，训练配对方式如何影响采样时间表的收益？**

复现 [Tong 等人的 OT-CFM 第 5.1 节](https://arxiv.org/abs/2302.00482) 中的部分二维实验，比较独立随机配对和最优传输配对。参考 [BOSS](https://arxiv.org/abs/2312.16414) 的动态规划思路，在冻结生成网络的条件下比较局部误差与终点误差两种选点目标。

## 实验流程

1. 给起点和目标样本配对，训练一个小型神经网络预测不同时刻的移动速度。
2. 每次生成限制为 2、4 或 8 次网络调用。在独立校准样本上调整时间点，然后冻结。
3. 用相同测试起点生成样本，在二维分布、MNIST 和 Fashion-MNIST 上比较目标分布误差与高精度数值解的终点偏差。

[选题摘要](proposal.md) · [二维实验](results/report.md) · [图像实验](results/images/report.md) · [固定路径、改变速度](results/clocks/report.md)

![固定调用次数下的图像生成对比](results/images/comparison.png)

## 复现

使用 Python 3.12 和 CPU。绘图需中文字体，例如 Hiragino Sans GB 或 Noto Sans CJK SC。二维数据由程序生成，图像实验会下载并校验两个公开数据集。运行下列脚本会重新生成本地模型及结果。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py
python evaluate.py
python plot.py
python images.py
python image_eval.py
python image_plot.py
python clocks.py
python plot_clocks.py
```
