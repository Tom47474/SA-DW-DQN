# Ethereum Mempool 交易到达率

[五分钟输入](../inputs/Mempool_5min.csv) · [来源及 SHA-256](sources.csv) · [逐日计数](daily.csv) · [六步预测](../cfad/table_3_2.csv) · [迁移与回放](transfer.csv) · [控制器种子结果](control_seeds.csv)

## 观测口径

来源为 ethPandaOps 的 [Xatu 主网 mempool_transaction](https://github.com/ethpandaops/xatu-data/blob/master/schema/mempool_.md#mempool_transaction)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用。这里将原始观测去重并汇总为时间序列。仓库保存实验输入，32 份原始 Parquet 可从清单按日还原。

以 UTC 为准，对 2025-02-28 至 2025-03-31 的记录按完整交易哈希跨节点、跨日去重，取最早的 event_date_time。2 月 28 日用作缓冲，剔除该日已经出现的交易。3 月共 80,241,693 条上报，得到 25,574,994 笔在观测期内首次出现于 3 月的交易。按五分钟左闭右开窗口统计 count，除以 300 得到 events_per_second，共 8,928 行。empty_minutes 统计完全没有节点上报的分钟数，本月各窗口均为 0。

首次观测时间受节点覆盖、传播和缓冲期长度影响。数据不覆盖所有私有交易，不能据此确定全网最早广播时刻、上链时间或以太坊确认性能。

## 实验与结果

- 表 3-2 使用 3 月 1–18 日训练、19–25 日验证、26–31 日测试。输入 48 个窗口，直接预测后 6 个。种子 17、29、43 各汇总 1,723 个起点，再平均各指标。MAE 和 RMSE 除以训练段极差 23.7833 笔/秒。九种基线沿用原配置，CFAD 从 22 组配置中按验证误差选择 log_mix_full。详见 [CFAD](../cfad/README.md)、[逐种子结果](../cfad/per_seed.csv)、[未舍入结果](../cfad/summary.csv)。CFAD 的两项误差为 0.0308 和 0.0469，TimeKAN 为 0.0318 和 0.0476。调参预算不等，重叠窗口间存在相关性。
- 表 3-8 将各序列前 18 日的第 1 和第 99 百分位映射到 15 和 185 TPS，线性插值并截断。固定 Reserve 单步模型，取测试前 24 个历史点，预测末 1,728 个窗口。以 170 TPS 归一化，Mempool 上持续性预测和 CFAD 的 MAE 分别为 0.1075 和 0.0859。
- 表 4-10 在上述映射负载和 HFBTP 校准的 Fabric 性能曲线上连续回放。使用原有控制器权重，10 个策略种子、12 组初始条件。SA-DW-DQN 和 MPC 的综合评分分别为 0.143657 和 0.142475。评分为 0.5 × (吞吐量 / 200 − 延迟秒数)。[回放轨迹](replay.npz) 保存 Mempool 输入、预测、策略种子及两种控制器的逐步记录。这些指标只适用于该离线回放。

## 复核

在仓库根目录使用 Python 3.12 和根目录 requirements.txt。前三个脚本可直接复核已存结果，无需原始 Parquet。最后两行用于从公开的 HFBTP 数据与原有权重重新运行回放。

```sh
python study/mempool/check.py
python study/cfad/audit.py
python study/cfad/test_cfad.py
python fetch_data.py
python study/mempool/replay.py --output "$(mktemp -d)"
```

原始数据复核需 curl 和 DuckDB。download.py 校验每个文件，aggregate.py 按首次观测所在分钟聚合，check.py 另以原始哈希和毫秒时间戳复算各窗口。

```sh
python -m pip install -r study/mempool/requirements.txt
work=$(mktemp -d)
python study/mempool/download.py "$work/raw"
python study/mempool/aggregate.py "$work/raw" "$work/agg"
cmp "$work/agg/Mempool_5min.csv" study/inputs/Mempool_5min.csv
cmp "$work/agg/daily.csv" study/mempool/daily.csv
python study/mempool/check.py --raw "$work/raw"
```

## 重新训练

experiment.sh 只为 Mempool 训练六步模型，另两组使用归档权重。已有同名指标时跳过基线训练。以下命令在临时副本中移走已存的 Mempool 基线指标，以复现全部 27 次基线训练及 66 次 CFAD 训练。请先激活安装根目录依赖的环境。

```sh
set -eu
tmp=$(mktemp -d)
mkdir "$tmp/repo" "$tmp/archived"
git archive HEAD | tar -x -C "$tmp/repo"
cd "$tmp/repo"
mv study/metrics/ts_*_Mempool_*.json "$tmp/archived/"
python study/sources.py
python -m pip install --no-deps --target study/upstream/deps einops==0.8.2 PyWavelets==1.10.0 setuptools==80.9.0
python fetch_data.py
OUT="$tmp/run" bash study/mempool/experiment.sh
echo "$tmp/run"
```

临时副本中的 study/metrics、study/weights 和 study/outputs 保存各基线的验证记录、权重和测试输出。OUT 包含 CFAD 的验证与测试记录、表格、回放结果和运行日志。
