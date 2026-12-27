# SA-DW-DQN

[第四章 SA-DW-DQN 实验与复核](study/control/refine/README.md) · [原回放与第三章补充消融](study/control/README.md) · [基线论文与代码](study/control/baselines.csv) · [表 4-5(a)](study/control/refine/results/table_4_5_a.csv) · [表 4-5(b)](study/control/refine/results/table_4_5_b.csv) · [表 4-11 交易回执、实测结果与负载来源](study/fabric/README.md)

[以太坊主网公开交易池实验](study/mempool/README.md)收录 2025 年 3 月的[五分钟到达率](study/inputs/Mempool_5min.csv)、[表 3-2](study/cfad/table_3_2.csv)及[表 3-8 和表 4-10](study/mempool/transfer.csv)。当前三组负载为 Reserve、BTCUSDT 和 Mempool。早期 HTTP 日志及其结果仅作历史存档。

用于 Hyperledger Fabric 区块大小调优的场景感知动态权重强化学习实现。代码根据历史负载预测下一窗口的性能，用相邻档位约束下的滚动规划估计长期收益，再通过双网络学习价值修正量。每次决策可保持区块大小，或向上、向下调整 10 笔。区块大小范围为 10 至 200 笔。

除表 4-11 的独立 Fabric 网络测量外，控制策略实验基于公开测量数据做离线回放。无需部署 Fabric，回放不模拟跨窗口排队、共识细节和重配置时间。

[实验记录与复核说明](study/README.md)收录六步预测对照、逐窗口预测、模型权重及第四章离线回放结果。

[第三章表 3-4 协同预测实验](study/regression/README.md)提供确认延迟与吞吐量的九种基线、分组划分、逐样本预测和复核脚本。

[CFAD 六步直接预测及第三章表 3-2](study/cfad/README.md) 提供模型、验证配置、测试预测和误差计算脚本。第四章回放使用独立的单步模型。

## 快速开始

在仓库根目录使用 Python 3.12 及 CPU 运行。以下命令适用于 macOS 和 Linux。若系统缺少中文字体，可安装 Noto Sans CJK SC 用于绘图。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_core
python run.py all --dry-run
```

只训练并核对 SA-DW-DQN 时，依次执行以下命令。首步会联网获取两份公开数据，核对 SHA-256 后训练预测器并建立回放环境。其余步骤使用本地文件。

```bash
python run.py prepare
python sa_dw_dqn.py main
python evaluate.py static SA-DW-DQN
python independent_check.py
```

如需复现同源曲线实验的数据准备、原对照、消融、绘图及追加迁移试验，运行 `python run.py all`。命令会重建同名输出文件。仅检查某个种子的训练可在准备数据后运行 `python sa_dw_dqn.py main --seed 17`。完整评估需要十个种子。

## 分阶段复现

| 命令 | 功能 |
| --- | --- |
| `python run.py prepare` | 下载并校验公开数据，训练七个性能估计器和 CFAD，生成环境数组 |
| `python run.py train` | 训练 4 个强化学习基线、4 个增强基线、SA-DW-DQN 与 7 个需重训的消融变体 |
| `python run.py evaluate` | 回放 8 组场景，计算动态上界、规划对照与段首历史敏感性，独立核对动作及插值结果 |
| `python run.py report` | 生成统计表、配对区间以及三幅图的 PNG 和 PDF |
| `python run.py transfer` | 在验证集选在线修正参数，使用另一批合成路径检验 9 节点迁移 |
| `python run.py search` | 可选，在准备数据后复现 32 组候选训练、128 项验证组合和 36 组 MPC 搜索 |

常规流程使用 [config.json](config.json) 中预先选定的配置。可选搜索写入 `validation.csv`、`mpc_scan.csv` 和 `selection_result.json`，不自动更改配置。搜索会重训同名主模型，建议在独立副本运行。跨平台训练可能产生微小浮点差异。严格复核使用当前权重重建每一个动作，并按原始测量点重新插值。

## 代码与数据

- [sa_dw_dqn.py](sa_dw_dqn.py) 实现场景编码、动态调权、18 步规划、4 步双网络目标、价值差分损失和训练。模型只在执行时从可达档位中选择动作。
- [simulator.py](simulator.py) 构建回放环境。[bench.py](bench.py) 生成相互独立的训练、验证和测试路径。主测试含 4 类负载，每类 24 条，每条计分 288 窗。
- [train.py](train.py) 与 [augmented.py](augmented.py) 实现统一动作空间下的 Actor–Critic、DDQN、PPO、循环 PPO 及其增强训练。局部和全局评分参考 LearningChain，文献条目见 [references.bib](references.bib)。
- [evaluate.py](evaluate.py) 负责批量回放。[bounds.py](bounds.py) 在已知未来负载条件下分别求解延迟、吞吐量和综合评分的可达界限。上界仅用于诊断。
- [report.py](report.py) 对负载路径按类别分层抽样，并配对重抽训练种子，共 5,000 次。[independent_check.py](independent_check.py) 单独实现可达动作筛选和原始测量插值。

测量记录和停车预约请求量来自 [LearningChain 的固定版本](https://github.com/JiShuWang/LearningChain/tree/5086d6a5635bd3d3e05de73b7ab3cfc9a69a020d)。停车预约请求量按 5 分钟窗口除以 300 作为到达率代理。30 天序列按 18 天、6 天、6 天分为训练、验证与自然负载复核。性能校准只用 3、5、7 个排序节点的记录，9 节点用于迁移评价。数据文件、训练权重和回放输出由脚本生成，不随仓库分发。

## 指标和输出

主表按综合评分 `J = 0.5 × (T / 200 − L)` 从高到低排列。T 为平均吞吐量，单位 TPS。L 为平均确认延迟，单位秒。固定配置从第一窗口即使用设定档位，动态策略从 50、100、150、200 笔四种初值开始。

| 文件 | 内容 |
| --- | --- |
| `中文主表.csv` | 主测试的 13 种动态策略与 20 种固定档位 |
| `totals.csv`、`paired.csv` | 各测试均值、种子间标准差、配对差值及 95% 区间 |
| `groups.csv`、`switching.csv` | 分组统计与调档比例 |
| `seed_results.csv`、`path_results.csv` | 逐种子和逐路径统计 |
| `oracle.csv`、`transfer/summary.csv` | 事后动态上界、追加迁移试验汇总 |
| `results/`、`plots/` | 各条件下的输入、逐窗区块选择、每条轨迹的性能均值和图形 |

每种子用 46,080 个训练时点。SA-DW-DQN 可查询全部 20 档的反事实训练标签，普通强化学习基线接收执行动作的反馈。常规节点的测试与校准使用同源性能测量，独立的是负载轨迹。比较时应同时考虑输入信息量、吞吐量、延迟与未校准节点上的表现。
