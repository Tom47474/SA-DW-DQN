# 第四章的调优对比与第三章补充消融

[当前论文的表格、策略与独立复核](refine/README.md)已单独归档。以下保留原始对照、训练设置与初次回放记录，供追溯。

[表 4-5(a) 综合评分](archive/table_4_5_a.csv) · [表 4-5(b) 延迟与吞吐量](archive/table_4_5_b.csv) · [方法、文献与实现位置](baselines.csv) · [全量指标](archive/summary.csv) · [配对区间](archive/paired.csv) · [验证曲线](archive/validation.csv)

## 实验范围

采用 HFBTP 的独立测量点计分。Reserve、BTCUSDT、Ethereum Mempool 描述输入到达过程，确认延迟与吞吐量由 Fabric 测量曲线给出。三组负载不代表三条链的原生确认性能。计划开展的[实链验证](../fabric/README.md)独立存放，预估值未进入下列比较。

| 负载 | SA-DW-DQN 的 J | 主表中最高的外部对照 | 对照 J |
| --- | ---: | --- | ---: |
| Reserve | 0.143102 | XQL | 0.140140 |
| BTCUSDT | −0.065479 | ROBB | −0.065305 |
| Mempool | 0.145997 | BTR | 0.145348 |
| 合成 48 条，已知节点 | 0.148159 | LearningChain | 0.146181 |
| 同一批合成轨迹，9 节点 | 0.147053 | MPC | 0.155695 |

综合评分为 0.5 × (TPS / 200 − 平均延迟秒数)。主表包括 11 种文献方法的任务适配、额外规划对照 MPC 和本文方法。方法年份按论文正式发表年份记录。RLChain 和 ROBB 仅保留区块容量任务相关机制。BTR 使用向量输入。MR.Q 使用原作者的离散动作代理，调整网络规模、训练频率和评测选档，并将未使用的优先级存储清零。其上游源码按提交号与文件摘要由 [agents.py](agents.py) 恢复，适用[原许可](https://github.com/facebookresearch/MRQ/blob/073adcd6b30f84694c241e00bd684db50242a215/LICENSE)。其余实现为本仓库的任务适配。各行度量本实验条件下的表现。

## 数据及预算

- [三组负载输入](../inputs)与[来源](../mempool/README.md)按五分钟对齐。Reserve 是停车业务请求代理，BTCUSDT 是交易所成交，Mempool 是以太坊主网公开交易池的去重首次观测。[inputs.py](inputs.py) 按固定版本和 SHA-256 恢复 HFBTP、BPD1。原始静态记录仍使用作者数据源。
- [测量点划分](archive/partition.csv)中的 rank 从 0 开始。3、5、7 节点各 20 档容量，每档 39 个实测速率依次排序，偶数下标共 1200 行用于建模，奇数下标 1140 行用于评分，9 节点另有 780 行只计分。协同预测按第三章已确定的成员与权重设置重新拟合。此前使用过同一数据源，不能视为从未查看过的新数据。端点外取端点值。
- 每组使用最初 5184 窗的 1% 和 99% 分位数将负载映射至 15 至 185 TPS。训练只抽取 Reserve 前 18 天及独立生成的合成负载。验证用接续 6 天及 16 条合成轨迹。测试取每组最后 1728 窗。初始容量取 50、100、150、200，动作至多变动 10 笔。另以 809173 为种子生成四类共 48 条合成轨迹。合成轨迹的区间按负载类型及三组训练种子配对重采样 5000 次。未对相邻窗口独立抽样。
- 每种学习策略每个种子使用相同的 46080 个负载时点，种子为 17、29、43。单动作组获取执行动作的反馈。AdaChain、IQL、XQL 共用随机和规划策略等概率产生的日志。神经策略或价值更新 1920 次，MR.Q 另有编码器更新。更新次数不意味着浮点运算量相同。AdaChain 保存抽样索引，按同一随机种子恢复森林。学习策略权重及选模记录见 [fit](archive/fit)。
- SA-DW-DQN 使用 20 档全反馈。AllDDQN、AllMINTO 是同输入和全反馈的单步对照，AllZero 移除单步双 Q 的先验。已知节点合成负载下，完整方法与 AllDDQN 的配对分差为 −0.000073，95% 区间跨零。等权奖励、移除预测或屏蔽场景编码在该条件下也未稳定落后。不能把主表中相对单动作方法的全部差距归因于网络结构。
- 原同源曲线的 [96 条合成轨迹](../replay/totals.csv) 单列。原 80 份权重及训练记录已归档到 replay 的 models、augmodels、logs、auglogs。不同算法可能产生完全相同的动作，详见[诊断](archive/legacy.csv)。

## 可复核材料

逐窗动作以容量除以 10 再减 1 的整数保存。每个 NPZ 按方法命名数组，维度为种子、回放实例、时间。实例依次按轨迹、排序节点、初始档位排列。确定性方法只保存一份。

- [Reserve](archive/Reserve.npz)、[BTCUSDT](archive/BTCUSDT.npz)、[Mempool](archive/Mempool.npz)、[合成轨迹](archive/NewPaths.npz)、[未见节点](archive/Order9.npz)
- [种子明细](archive/seed.csv)、[逐日指标](archive/days.csv)、[负载区间](archive/load.csv)、[观测异常](archive/perturb.csv)、[推断计时](archive/timing.csv)
- [六步预测消融](archive/chapter3/six.csv) 与 [BPD1 融合消融](archive/chapter3/fusion.csv)。后者的绝对误差和均方根误差以秒计。原始预测和训练文件在同目录。

## 复核与重新训练

从仓库根目录使用 Python 3.12 和根目录 requirements.txt。核对归档无需安装 Fabric。第一条命令只校验本地文件，第二条仅在缺少输入时下载两份原始 CSV。

```sh
shasum -a 256 -c study/control/SHA256SUMS
python study/control/inputs.py
python study/control/audit.py --legacy
```

[复核脚本](audit.py)从逐窗动作复算 135 行汇总的延迟、吞吐量、评分和最小档占比，同时复算 27 组六步误差。加上 --legacy 后，用归档权重在 Reserve 末 6 天重放全部 80 份历史基线，逐项核对容量和性能。执行记录见 [audit.txt](audit.txt)。

如需从头训练，在独立工作副本执行 `bash study/control/reproduce.sh`。训练将覆盖同名权重和数值结果。脚本不运行实链代码。表格摘录、合并验证曲线和校验清单对应已提交版本，重新训练后可用 `python study/control/export.py` 更新。跨环境的计时、浮点末位和序列化摘要可能不同。
