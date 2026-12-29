# 第三、四章的验证、配对消融与观测扰动分析

这里保存论文补充实验的代码、验证记录、训练权重和逐窗决策。原有输入、模型、基线及回放动作仍在相邻目录。主实验采用原先确定的结构与参数。扩展分析完成于主实验之后，既有测试轨迹不作为新模型的选型依据。

## 结果与正文

- [六步模型门控](gates/validation.csv)采用三组序列各自选定的配置和原有的三个随机种子。base 使用原模型，open 将门控输出固定为 1，residual 使用 0.25 + 0.75g。volatility 在 sigmoid 前叠加 tanh(近 6 窗标准差 / 近 48 窗标准差 − 1)，再执行残差融合。各替代结构均重新训练。gate_extreme 为门控权重低于 0.05 或高于 0.95 的占比。MAE、RMSE 采用原始事件速率。
- [延迟校准](latency_validation.csv)以秒和相对误差记录验证结果。局部风险按折外 MAE 和 RMSE 的凸组合计算，编号为 RMSE 权重。根据成员标准差与折外标准差中位数之比调整中位数占比。三组验证预测见 valid_*.npz。noninferior_all 仅表示三个样本均值逐项不高于原方法，不作推断检验。
- [控制器的三组验证结果](validation.csv)给出相同的自然、合成和稀疏负载上的得分。eta 参数使用各自重训的检查点。scene、confidence、pressure 和 soft 分别调节网络修正幅度、预测信任程度、规划权重和降档惩罚，combined 同时应用上述规则。这些推断干预共用原网络。current、forecast 和 trend 只改变规划负载输入。验证均分最高的是 eta02。主实验 eta04 的历史测试结果保留。
- 论文表 4-6(a) 读取 [汇总](totals.csv) 和 [配对差](paired.csv) 中的 NewPaths。表 4-6(b) 对应 [按轨迹类型拆分的结果](shape.csv)。原来的表 4-6(b) 保留在 control/refine/results 目录，包含旧的单步与规划对照。NoPrior4 在四步更新、差分损失、采样及选档条件不变时移除显式规划值，区别于旧的单步 AllZero。Plan 为推断时关闭网络修正，NoGuard 为关闭低负载判定。NoScene 仅屏蔽网络场景编码，规划仍可读取历史。各差值取完整模型减去对应对照，区间采用分层轨迹与种子配对重采样 5000 次，不作多重比较校正。
- 表 4-7(b) 使用 totals.csv 中的 NewPaths 和 Order9，按 EqualWeight、eta02、SA-DW-DQN、eta08、eta12、eta16、eta20 排列。原数据中的 Confirm 与 Confirm9 仅用于既有复核轨迹的配对分析。每批合成负载均有 4 类，每类 12 条。新增 NPZ 按种子、实例、窗口排列，索引加一后乘以 10 即为区块容量。已有动作见 ../control/refine/results。seeds.csv 为逐种子均值，weights.csv 记录延迟权重及场景特征相关性，特征下标从 0 开始。
- [扰动行为](disturbance.csv)复用已有扰动回放。changed 为相对无扰动回放的容量变化比例，switches 为每次 1728 窗回放的平均调档次数，over1 为延迟超过 1 s 的窗口占比。持续扰动没有恢复阶段。

## 复现

在项目根目录运行。使用原依赖环境及 Python 3.12。单独核验所存结果不需要下载原始数据。

```sh
shasum -a 256 -c study/evidence/SHA256SUMS
python study/evidence/verify.py
```

完整复算需要 study/inputs 下的 HFBTP、BPD1 和 BPD2。原始文件缺失时，可按 study/regression/README.md 采用固定版本恢复。以下步骤仅运行离线模型，在独立副本执行以保留归档。门控训练默认复用已有权重，需要重训时令副本中 study/evidence/gates 下三个变体的子目录为空。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python study/evidence/search_gate.py
python study/evidence/calibration.py
python study/evidence/train_matched.py
python study/evidence/trials.py
python study/evidence/attribution.py
python study/evidence/verify.py
```

计时、序列化摘要和浮点末位可能随版本或硬件改变。上述流程不执行 Fabric 实验。
