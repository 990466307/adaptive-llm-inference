# 何时停止采样？基线实验与训练接口

Qwen2.5-7B-Instruct · MATH 和 GSM8K · 每个验证集 200 题

**先用领先 3 票作为 RL 的对照。** 每次回答后更新票数，第一名比第二名多至少 3 票就提交，否则最多采样 16 次。MATH 上平均每题消耗 3,945 个输出 Token，准确率 85.190%。固定采样 16 次的对应结果为 9,254 和 85.305%。节省 57.4%，平均准确率相差 0.115 个百分点。

![各策略的准确率与输出成本](accuracy_cost.png)

## 验证集结果

下表是 100 轮回答重排的均值。每题在每轮只有一个排列，全部方法共用。准确率来自数据提供方的候选答案判分，成本含回答和两次答案提取的输出 Token。未计入额外特征的实际计算时间。

| 停止条件 | MATH 准确率 | 每题 Token | GSM8K 准确率 | 每题 Token |
| --- | ---: | ---: | ---: | ---: |
| 固定 4 次 | 82.175% | 2,314 | 96.220% | 1,140 |
| 固定 8 次 | 83.930% | 4,625 | 96.815% | 2,281 |
| 固定 16 次 | 85.305% | 9,254 | 97.000% | 4,562 |
| 任一答案出现 2 次（F2R） | 84.065% | 2,175 | 96.230% | 590 |
| 任一答案出现 3 次 | 84.685% | 3,232 | 96.740% | 892 |
| 领先 3 票 | 85.190% | 3,945 | 96.985% | 950 |
| 熵降至 0.65 bit 或以下 | 84.975% | 3,964 | 96.750% | 751 |
| 自适应一致性（AC 0.95） | 85.295% | 4,889 | 97.005% | 1,332 |
| 第 4 次有至少 3 票一致就停，否则到 16 次 | 85.090% | 4,587 | 96.885% | 1,257 |

例如，回答序列为 A、B、A、A、A 时，F2R 在第 3 次就停，率先达到 3 票在第 4 次停，领先 3 票则等到第 5 次的 4 比 1。只有一个候选答案时，第二名按 0 票计。

MATH 上，领先 3 票和熵阈值 0.65 的平均成本只差约 20 个 Token，准确率相差 0.215 个百分点。领先 3 票与固定 16 次在 100 轮中的 75 轮答对题数相同。相同题目反复重排衡量顺序敏感性，样本量仍为 200 题。该对照选自验证集，微小差异需在后续独立测试中复核。

## 实验范围与结果文件

每个数据集的 800 道训练题与 200 道验证题按原始顺序各跑一次，仅在验证集做 100 次随机重排，默认种子 20261214。每题保留原来的 16 条回答，随回答移动其成本。用有效答案中得票最多的候选作为输出，平票取最先出现者。无效回答计成本，无有效票时判错。动态策略至少观察两张有效票，达到采样上限时统一停止。

- 固定采样 SC 取 1 到 16。First-to-K 取 2 到 8，K 为 2 即 F2R。领先票数 Margin 取 2 到 8。
- Entropy 计算当前有效票的 Shannon 熵，阈值取 0、0.25、0.5、0.65、0.75、0.85、0.95 bit。
- AC 用前两名的票数 a、b 计算 Beta(a+1, b+1) 分布在 0.5 右侧的概率。达到阈值时停，阈值取 0.8、0.85、0.9、0.95、0.975、0.99、0.995、0.999。该概率衡量领先优势，无法直接解释为答对概率。[Adaptive Consistency 原论文，第 3 节](https://aclanthology.org/2023.emnlp-main.761/)
- Check-4 在第 4 次检查是否达到 3 票或 4 票，否则采样至 16 次。

共 47 个配置。[原始顺序结果](original.csv) 包含训练集和验证集。[验证集汇总](dev_summary.csv) 中 order_sd 表示准确率在不同排列下的样本标准差，token_saving 相对固定 16 次计算。[逐轮结果](dev_orders.csv) 可按 dataset 和 repeat 配对比较。数据取自 [PGM-artifacts](https://huggingface.co/datasets/Ever2after/PGM-artifacts)。

## 训练接口

每次只能把当前可见的状态向量交给策略。按累计方式加入特征，选用如下配置。

| profile | 维度 | 特征 |
| --- | ---: | --- |
| basic | 6 | 已用采样比例、最高票占比、候选数、累计千 Token、前两名票差占比、答案熵 |
| confidence | 8 | 加入截至当前每次回答 bottom10_confidence 的均值与 lowest_confidence 的最小值 |
| diversity | 11 | 再加入推理文本差异、隐藏状态差异、最终答案相同的回答之间的文本差异 |
| full | 12 | 再加入已看到的回答中被截断的比例 |

差异取 1 减去有效回答对的平均相似度。文本用词三元组 Jaccard 相似度，隐藏状态用余弦相似度。没有可用回答对时填 0。置信度字段来自原始数据，取值可大于 1。特征是原始数值，若做标准化应只用训练集拟合变换。

```python
from pathlib import Path
from data.loader import load_dataset
from features.state import FEATURE_NAMES, get_state
from evaluation.evaluate import evaluate, policy_stop

profile = "full"
bank = Path("data/raw/qwen7b_math.npz")
train = load_dataset(bank, "train", include_truncation=True)
input_dim = len(FEATURE_NAMES[profile])
state = get_state(train[0], t=1, profile=profile)
assert state.shape == (input_dim,)

# agent.select_action(state) 返回 0 停止，1 继续
def validate(agent):
    dev = load_dataset(bank, "dev", include_truncation=True)
    return evaluate(dev, lambda q: policy_stop(q, agent, profile=profile))
```

validate 返回原始顺序指标，请和 original.csv 中相应的 dev 行比较。要与重排均值比较，从 evaluation.benchmark 导入 evaluate_agent_orders，调用 evaluate_agent_orders(dev, agent, profile) 获取每轮数据。该函数使用与基线相同的顺序，同步移动回答、成本、置信度、截断标记和两张相似度矩阵的行列，重新计算前缀特征。正确性标签按答案编号索引，只用于奖励和评估。

## 复现

在项目根目录执行。绘图需中文字体，如 Noto Sans CJK SC。若需走镜像，在下载命令末尾加上 --mirror。

```bash
python -m pip install -r evaluation/requirements-eda.txt
python -m data.download --full
python -m features.export
python -m evaluation.benchmark
python -m evaluation.plot_baselines
python -m unittest discover -s tests
```

导出文件位于 data/processed/qwen7b_{math,gsm8k}_{train,dev}_states.npz。states 形状为题数 × 16 × 12，另有 question_id 与 feature_names。原始顺序下第 t 步取 states[i, t-1, :input_dim]。缓存用于加速读取，每次只取单步。
