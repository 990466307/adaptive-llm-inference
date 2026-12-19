# When Do Sampling Schedules Matter in Flow Matching?

**少步生成时，训练配对方式如何影响采样时间表的收益？**

## 中文摘要

流匹配模型通过学习速度场，将简单的初始分布逐步变换为目标分布。当生成过程只能调用几次神经网络时，如何选择采样时刻？我们复现 Tong 等人关于条件流匹配的部分低维实验，比较独立配对与小批量最优传输配对。在冻结网络参数的条件下，先用动态规划选择局部误差较小的时间点，再通过可微分的数值积分直接优化最终位置。我们在相同网络调用预算下比较等间隔采样、中点法、局部选点和终点优化，并分别衡量数值求解精度和生成分布质量。研究重点是训练阶段的配对方式能否解释时间表优化的收益差异，以及更准确的数值求解能否带来更好的生成结果。

## English abstract

Flow matching turns a simple source distribution into a target distribution by learning a velocity field. With only a few network evaluations available at inference, when should the solver query that field? We reproduce selected low-dimensional experiments from Tong et al. and compare independent coupling with minibatch optimal transport. For each frozen model, we use dynamic programming to select time points with low local integration error, then refine the step lengths by differentiating through the sampler to minimize endpoint error. We compare these schedules with uniform Euler and midpoint integration at equal evaluation budgets. By measuring both numerical error against a dense reference solution and distributional error against held-out target samples, we investigate when training-time coupling reduces the benefit of schedule optimization and whether better numerical accuracy translates into better samples.

## References

- Tong et al., [Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482), TMLR 2024, §5.1 and Appendix E.2.
- Nguyen et al., [Bellman Optimal Stepsize Straightening of Flow-Matching Models](https://arxiv.org/abs/2312.16414), §3. We adapt the schedule selection idea and freeze the velocity field throughout calibration.
