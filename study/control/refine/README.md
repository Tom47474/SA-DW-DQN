# 第四章 SA-DW-DQN 在不同负载和节点配置下的离线回放

[表 4-5(a) 综合评分](results/table_4_5_a.csv) · [表 4-5(b) 延迟与吞吐量](results/table_4_5_b.csv) · [表 4-6(b) 消融](results/table_4_6_b.csv) · [表 4-7(b) 权重敏感性](results/table_4_7_b.csv) · [表 4-8(b) 观测扰动](results/table_4_8_b.csv) · [表 4-9(b) 迁移与独立轨迹复核](results/table_4_9_b.csv)

下表用固定评分 J = 0.5 × (TPS / 200 − 延迟秒数)。每种可训练策略取种子 17、29 和 43 的均值。表 4-5 保留[前次实验](../archive)的 11 种文献方法及 MPC 的全部逐窗动作。用同一组 HFBTP 留出测量曲线计分。原始结果列为 Original，当前模型列为 SA-DW-DQN。表 4-6(a) 等同源曲线试验仍沿用[独立归档](../../replay)，两类实验的计分曲线、种子与决策设置不同。

| 条件 | 原记录 | SA-DW-DQN | 表 4-5 中得分最高的外部对照 |
|---|---:|---:|---:|
| Reserve | 0.143102 | 0.143896 | XQL 0.140140 |
| BTCUSDT | −0.065479 | −0.065293 | ROBB −0.065305 |
| Mempool | 0.145997 | 0.145992 | BTR 0.145348 |
| 合成轨迹，3、5、7 节点 | 0.148155 | 0.148301 | LearningChain 0.146177 |
| 合成轨迹，9 节点 | 0.147053 | 0.159071 | MPC 0.155695 |

在 BTCUSDT 上，所有动作都与逐步降档规则相同。Reserve 和 Mempool 的最高吞吐量属于 AdaChain。Mempool 评分较前次下降约 0.000005。已知节点合成轨迹中，关闭低负载判定的评分更高，完整模型与固定等权的分差区间包含零。主表以外的消融、规则和参数扫描均保留在[汇总](results/summary.csv)中。

## 决策和选模

- 沿用[负载与测量点划分](../README.md)和[基线来源](../baselines.csv)。训练与评分记录分别为 1200 和 1140 条。9 节点 780 条仅供评分。每个训练种子 46080 个负载时点、1920 次更新。SA-DW-DQN 和全反馈对照每次可用 20 档反馈，单动作方法仅获执行档位的回报。SA-DW-DQN 额外比较了多组验证配置，各算法的总调参预算不同。
- [初步试验](results/pilot.csv)记录使用 12 窗中位数的 100 组设置。[正式筛选](select_policy.py)在 Reserve 验证段、16 条常规合成轨迹和 16 条独立稀疏轨迹上取三组均分。稀疏验证以种子 537225 生成，背景为 15～45 TPS，3% 的窗口出现 140～200 TPS 尖峰。[108 组验证结果](results/validation.csv)由存档网络计算，选出[参数](results/config.json)后用相同规划先验[重新训练](aligned.py)。每 192 次按前两组验证评分选取检查点，推断时再使用低负载判定。[两种训练设置的验证得分](results/fit_choice.json)保留了选择依据。η 字段使用百分点，4 表示 0.04。
- [策略实现](policy.py)使用训练点插值做 18 步规划，前 4 步按六窗趋势外推。修正网络接收协同预测的 40 维候选性能。低负载条件为已观测满 48 窗、48 窗均值低于 60 且最近 3 窗中位数低于 130 TPS，满足条件时每窗降低一档。未见节点逐点取三个已知节点估计的中位数，节点特征取 0，修正系数从 0.25 降至 0.0625。全部决策均受相邻移动约束。
- [回放](report.py)沿用 809173 的 48 条主测试轨迹。此前已查看过这些轨迹上的实验结果。固定方案后另用种子 20261229 生成 48 条轨迹，复核 MPC、LearningChain、规则及组件对照，未在该批次重新评估全部基线。两批测试使用同一套测量曲线。3 种来源负载各仅有末 6 天的连续测试段。独立单位为合成轨迹，配对区间在四类负载内及训练种子间重采样 5000 次，未校正多重比较。对 MPC 和 LearningChain 也采用[中位数节点估计](results/median.csv)后，主测试和复核组相对 MPC 的差值分别为 0.001093 和 0.001354，[两组区间](results/median_paired.csv)均高于零。
- [权重与日志](results/fit)共 33 组。[验证曲线](results/curves.csv)、[逐种子](results/seed.csv)、[逐日](results/days.csv)、[逐轨迹评分](results/paths.csv)、[配对区间](results/paired.csv)、[高负载分组](results/high.csv)、[扰动](results/perturb.csv)、[计时](results/timing.csv)均使用未舍入值。NPZ 逐窗动作按种子、实例、时间排列，容量为 10 × (存储值 + 1)。实例次序为轨迹、排序节点、初始容量。Confirm 和 Confirm9 为复核负载。
- 表 4-6(b) 中 AllDDQN、AllMINTO、AllZero、EqualWeight、NoScene、NoForecast、NoDiff 重新训练。Plan 关闭网络，EqualMix 和 Interp 替换网络输入，CoopPlan 替换规划估计，NoProjection 只保留第一步预测，NoGuard 关闭低负载判定。NoTransfer 去掉中位数、编码居中与修正衰减。输入干预保持权重不变。[表 4-11](../../fabric/README.md)以三排序节点 Fabric 的有效提交回执单独评价高峰时段，不计入离线排名。

## 留出曲线的计分边界

计分时按实际负载查询留出曲线。在没有跨窗积压的回放中，窗口吞吐量以当窗到达率为上限。3、5、7 节点留出曲线的共同范围是 15 至 190.3 TPS，三组真实序列的映射范围为 15 至 185 TPS。低于 15 TPS 的合成窗口在主测试和复核轨迹中分别占 18/13824 和 23/13824。原先按最左端点计分会高估这些窗口的吞吐量。修正仅作用于离线评分，未改变训练、模型、逐窗动作、确认延迟或表 4-5(b)。此处 Original 与全部其他策略均按同一规则重算，archive 目录保留历史输出。

在仓库根目录执行下列命令，可用冻结的 NPZ 动作重算已有指标。第一条命令复用存档动作，第二条命令同步各表，第三条命令独立复核。运行前保留需要对照的旧汇总文件。

```sh
python study/control/refine/report.py --rescore
python study/control/refine/export_tables.py
python study/control/refine/checks.py
```

## 复核

仓库根目录使用 Python 3.12 和根目录 requirements.txt。输入脚本按固定提交和摘要恢复缺少的原始 CSV。核验脚本从逐窗动作复算 199 行指标，核对基线、边界、单次推断及未来观测变化对过去动作的影响。默认执行不写文件。

```sh
shasum -a 256 -c study/control/SHA256SUMS
shasum -a 256 -c study/control/refine/SHA256SUMS
python study/control/inputs.py
python study/control/refine/checks.py
```

在独立副本中执行 `sh study/control/refine/reproduce.sh` 将重建本目录的结果及表 4-11 的计划和预估。外部对照与上游训练点回归结果沿用原始归档。重新训练的计时、文件摘要和浮点末位可能因环境不同而变化。脚本不启动 Fabric 或容器。
