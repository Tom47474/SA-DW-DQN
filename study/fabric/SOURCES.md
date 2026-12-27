# 表 4-11 数据来源与复核

本表以三组历史事件计数生成发送计划，在独立的 Hyperledger Fabric 测试通道中提交新建资产交易。确认延迟和吞吐量取自 Fabric Gateway 的提交回执。三组公开数据只提供负载的时间分布。表内数值不能用于推断币安的撮合性能或以太坊主网的确认性能。

## 负载原始记录

|序列|原始资料与处理|五分钟输入|选中时段（左闭右开）|平均计划速率（笔/s）|
|---|---|---|---|---:|
|Reserve|[LearningChain 停车业务请求计数](https://github.com/JiShuWang/LearningChain/blob/5086d6a5635bd3d3e05de73b7ab3cfc9a69a020d/TransactionArrivalRatePrediction/code/data/transaction_send_rates/ReserveSendRates_5minutes.csv)，将窗口结束时间前移五分钟记录为起始时间|[8,640 窗](../inputs/Reserve_5min.csv)|2014-09-27 23:00 至次日 00:00，源文件未注明时区|165.6450|
|BTCUSDT|[Binance 现货一分钟 K 线](https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01.zip)，取第九列成交笔数，每五分钟求和，参见[字段说明](https://github.com/binance/binance-public-data#klines)|[8,928 窗](../inputs/BTCUSDT_5min.csv)|2024-01-29 16:00 至 17:00 UTC|67.6511|
|Mempool|[ethPandaOps Xatu 主网交易池观测](https://github.com/ethpandaops/xatu-data/blob/master/schema/mempool_.md#mempool_transaction)，按完整交易哈希跨日、跨节点去重。2 月 28 日作为缓冲，排除当天已出现的交易，3 月首次观测 25,574,994 笔。[处理和署名说明](../mempool/README.md)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)|[8,928 窗](../inputs/Mempool_5min.csv)|2025-03-31 14:00 至 15:00 UTC|155.0351|

Reserve 原始 CSV 的 SHA-256 为 `a3fc1396adf967dcfb6962d119a1484c47f9c2812ab9171b24ed8f0e7fb178c4`。BTCUSDT 压缩包的 SHA-256 为 `40b78258091a468f8756843f207f5913eafc1d6e756c40a78711320d93fa5e75`，见[官方校验文件](https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01.zip.CHECKSUM)。Mempool 的 32 份 Parquet 文件逐日地址、字节数和 SHA-256 见[原始文件清单](../mempool/sources.csv)。

## 发送速率与区块容量

1. 每个窗口的事件数除以 300 得到每秒事件数 x。以该来源前 18 天的 5,184 个窗口估计第 1 和第 99 百分位数 L 和 H。按 `15 + 170 × clip((x − L)/(H − L), 0, 1)` 映射至 15～185 笔/s。[映射实现](../control/design.py)中的 path 函数给出计算过程。
2. 每组取末 6 天，共 1,728 窗。按时间顺序分成 144 个互不重叠的小时，选取平均映射速率最高的一小时，分别是第 72、89、135 段。每窗按均匀间隔发送，计划笔数为 300 乘以速率后四舍五入。各方法共用相同的发送计划。
3. [八种策略的 288 条调度记录](schedule.csv)由[生成脚本](plan.py)从[控制器决策归档](../control/refine/results/)提取。动态方法取训练种子 17、3 个排序节点、六天回放起点容量为 50 笔的轨迹，恢复所选小时开始前一窗的容量，再按约定顺序逐窗调档。固定策略全程为 50 笔。[基线文献及适配说明](../control/baselines.csv)。这里验证给定容量序列的执行效果，实验期间不依据链上反馈重选动作。
4. 本次运行的计划文件 SHA-256 为 `5cb627a65777cee88df5da77f028a0ebfbe617915bc54eea57f71bcbaf90dc40`。历史 [HFBTP 插值估计](projections.csv)带有 PROJECTION_ONLY 标签，和 Gateway 回执分开保存。

## 测量平台与原始凭证

- [300 笔交易的独立连通性检查](https://github.com/Tom47474/SA-DW-DQN/actions/runs/52064546242)检验变更配置和取得有效回执的流程。验证数据不参与统计。
- [正式任务 52083526769](https://github.com/Tom47474/SA-DW-DQN/actions/runs/52083526769)使用[固定版本的工作流](https://github.com/Tom47474/SA-DW-DQN/blob/082bfceff6a2472594ed23fe28dcbb61ec7f4566/.github/workflows/fabric-live.yml)。每个策略与负载组合分配一台 GitHub 托管的 Ubuntu 24.04 x64 虚拟机。每台部署 3 个 Raft 排序进程、1 个 Peer、1 个链码服务和 1 个客户端，共用主机资源和回环网络。每组独立部署，组间存在虚拟机性能波动。
- [Fabric v2.5.17](https://github.com/hyperledger/fabric/releases/tag/v2.5.17) 二进制校验与链码构建见 [prepare.sh](ci/prepare.sh)。使用 [asset-transfer-basic 的 Go 实现](https://github.com/hyperledger/fabric-samples/tree/5789681b4f4d24e58fa40f19a69f5496892374b6/asset-transfer-basic/chaincode-go)，每笔 CreateAsset 使用独立键。[通道配置](ci/configtx.yaml)固定 BatchTimeout 为 2 s，首选区块字节上限为 2 MB，绝对上限为 10 MB，只调整 MaxMessageCount。
- [客户端](client.mjs)从发起请求计时至 Gateway 报告有效提交，单位为秒。每窗按有效回执计算平均延迟，含排空期间返回的有效回执。窗口吞吐量仅计入本窗请求在 300 s 内收到的有效回执，除以 300 s。配置变更、排空和重启客户端时暂停发压。最后按 12 个窗口等权平均。吞吐量受输入速率限制，不能据此判定系统的最大处理能力。
- 原始记录见正式任务的 raw 数据包，文件名含负载、策略和窗号。登录 GitHub 可从任务页下载，工作流设定保留 90 天，实际以平台到期时间为准。每笔记录含序号、交易 ID、块号、结果及相对窗口起点的发起和确认时间。summary 数据包另存 12 窗统计、逐窗日志校验值、首尾有效回执、三份排序节点通道状态、任务版本与时间。证书和私钥不归档。
- 同一负载下，动作相同的策略仍各自独立发压。BTCUSDT 上七种动态策略每窗均为 10 笔。Mempool 上 LearningChain、MPC 和 MINTO-DQN 的逐窗容量相同。同动作序列间的观测差异反映运行波动。每种组合仅回放一次，无法据此推断显著性、跨主机网络效果或在线闭环决策收益。
