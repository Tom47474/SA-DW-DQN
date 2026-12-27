# 第三、四章实验记录

[第四章 SA-DW-DQN 实验与复核](control/refine/README.md) · [原回放与第三章补充消融](control/README.md) · [基线论文与代码](control/baselines.csv) · [表 4-5(a)](control/refine/results/table_4_5_a.csv) · [表 4-5(b)](control/refine/results/table_4_5_b.csv) · [表 4-11 交易回执、实测结果与负载来源](fabric/README.md)

[以太坊主网公开交易池实验](mempool/README.md)收录 2025 年 3 月的[五分钟到达率](inputs/Mempool_5min.csv)、[表 3-2](cfad/table_3_2.csv)及[表 3-8 和表 4-10](mempool/transfer.csv)。当前三组负载为 Reserve、BTCUSDT 和 Mempool。早期 HTTP 日志及其结果仅作历史存档。

[第三章表 3-2](cfad/table_3_2.csv) · [CFAD 代码与复核](cfad/README.md) · [表 3-4 与协同预测复核](regression/README.md) · [历史预测汇总](summary.csv) · [第四章主回放](replay/中文主表.csv) · [跨场景汇总](replay/totals.csv) · [方法与原始论文](rows.json) · [BibTeX](references.bib)

## 数据覆盖范围

| 任务 | 已保存的证据 | 解读范围 |
| --- | --- | --- |
| 六步直接预测 | 9 个基线及 CFAD 多步模型，3 组序列，各 3 个种子，共 90 份记录 | 各数据集独立训练、同源测试 |
| 单步预测与递归外推 | 单步模型、历史输出和补充脚本 | 与六步直接预测分开比较 |
| 配置回归 | 9 个基线与协同预测，3 个主实验数据集、2 个补充数据集，各 3 个种子 | 同一来源的配置内插，另含等权消融 |
| 性能估计与容量决策 | 性能网格、离线回放、模型参数和逐轨迹记录 | 已有控制器之间的对照，未测量真实链上部署性能 |

[方法索引](rows.json)中的部分强化学习候选方案尚无统一评测结果。候选清单、固定档位和组件消融均不计入新增实测算法数。这里未收录早期小论文全部原始训练工程。

## 第三章 · 六步预测历史归档

当前表 3-2 使用 [cfad](cfad/README.md) 的多尺度门控模型。以下内容记录早期线性输出头与九个基线，保留用于核对原始历史结果。

在仓库根目录使用 Python 3.12 与 NumPy 执行以下命令，仅核对文件并重新汇总指标。该过程不加载模型、不训练、不执行推断。

```sh
python study/audit.py
```

每份 [outputs](outputs) 文件的 arr[0] 为真实序列，arr[1] 为预测序列，每个数组为 1723 个起点 × 6 步。[metrics](metrics) 保存每个种子的误差、验证损失、轮次和计时，[weights](weights) 保存相应的参数。核对脚本逐项比对真实序列、全部六步以及第 1 和第 6 步的 MAE、RMSE。核对权重文件是否存在，未重放模型。汇总表的每个指标先在单个种子内计算，再取三个种子的平均值，后缀 _sd 表示种子间样本标准差。seconds 包含训练和验证，forward_ms 为单样本前向计算预热 5 次后 40 次计时的中位数。各模型使用单线程 CPU，计时受并行作业影响。

输入为 [inputs](inputs) 中每五分钟的事件数除以 300。三组数据依次来自 [LearningChain 的 Reserve 请求计数](https://github.com/JiShuWang/LearningChain/tree/5086d6a5635bd3d3e05de73b7ab3cfc9a69a020d)、[币安 2024 年 1 月现货 BTCUSDT 分钟数据第九列](https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01.zip)、[NASA 1995 年 7 月 HTTP 日志的总体请求数](https://ita.ee.lbl.gov/html/contrib/NASA-HTTP.html)。NASA 无记录分钟按零计，可能包括采集缺口。聚合表不含请求内容或主机标识。外部流量不等于 Fabric 实测吞吐量。

[训练脚本](ts.py) 以过去 48 个窗口预测未来 6 个窗口。前 5184 个窗口用于训练并拟合标准化参数，最后 1728 个用于测试，中间用于验证。每一段的目标全部落在本段，输入可包含前一段已观测的历史。种子为 17、29、43。训练至多 12 轮，验证均方误差连续 3 轮不再改善即停止。统一训练预算下使用各模型适配配置，未逐一搜索最优超参数。TimesNet 评估时逐起点推断。CFAD 在卷积主干后使用 48 到 6 的直接预测头，与第四章所用的单步网络分开保存。

BTCUSDT 上 CFAD 的平均 RMSE 最低（9.5230），PatchTST 的平均 MAE 最低（5.2499）。Reserve 和 NASA 上两项指标均以 TimeMixer 最低。仅在同一列内比较，不跨业务合并排名。

### 代码与依赖

[sources.json](sources.json) 保存上游来源与提交号。[sources.py](sources.py) 仅恢复六步实验所用的五个仓库，优先读取 study/archives 下同名快照，缺少时从上游下载。解压时逐文件核对 [原始摘要](code_hashes.json)，然后将 xPatch 的固定 CUDA 设备改为输入设备，并移除 Time-Series-Library 中未用的 Reformer 导入。上游代码适用各自许可。训练时使用仓库根目录的 requirements.txt，额外依赖单独安装以兼容小波模块。

```sh
python -m pip install -r requirements.txt
python study/sources.py
python -m pip install --no-deps --target study/upstream/deps einops==0.8.2 PyWavelets==1.10.0 setuptools==80.9.0
```

[launch.sh](launch.sh) 为每个模型启动独立进程，避免同名模块相互覆盖。仅在另行复现实验的独立副本中使用。已有同名指标时自动跳过。可在新目录复制根目录 forecast.py 和 study 下的脚本与 inputs、upstream 目录，保留原始输出。训练入口为 bash study/launch.sh ts WPMixer TimeKAN xPatch FreqMoE TimeMixer PatchTST TimesNet DLinear NS-Transformer CFAD。

## 第四章 · 表 4-5(c) 同源回放及补充分析

[主表](replay/中文主表.csv) 汇总 3、5、7 个节点下的离线回放。13 种动态策略含本文方法，另有 20 个固定容量档位。SA-DW-DQN 的平均延迟为 0.220120 秒，吞吐量为 107.103699 TPS，综合评分为 0.157699，MPC 为 0.155608。在留出的 9 节点条件下，SA-DW-DQN 与 MPC 分别为 0.161938 和 0.163598。结论受性能曲面校准范围限制。

- [totals.csv](replay/totals.csv) 中 fresh 为主回放，fresh9 为留出节点。[paired.csv](replay/paired.csv) 给出配对差异，[seed_results.csv](replay/seed_results.csv) 和 [path_results.csv](replay/path_results.csv) 分别保留种子与路径级结果。
- [results](replay/results)、[fit](replay/fit)、[transfer](replay/transfer) 保存历史输出、检查点与迁移记录。[verification.txt](replay/verification.txt) 为原实验的独立核验记录。
- [supplement](supplement) 中 check.py 对应 test.log，extra.py 和 ablate.py 对应各自同名日志。脚本从仓库根目录工作，读取根目录下的 cfad.pt、perf.npy、env.npz、fit 与 data。前四项保存在 replay 下，公开输入由根目录 fetch_data.py 按固定版本和校验和获取。extra.py 已将本地数据路径改为随仓库提供的聚合表。
- 根目录脚本对应原实验版本 [5601699](https://github.com/Tom47474/SA-DW-DQN/commit/56016991f2263261fc28558cfbde512dcd66c969)。本次归档未重新运行这些实验。
