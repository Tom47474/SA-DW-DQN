# 表 4-11 · Fabric 三排序节点实测

[汇总 CSV](live/52083526769-1/table411.csv) · [逐窗统计及回执样本](live/52083526769-1/) · [完整日志归档](https://github.com/Tom47474/SA-DW-DQN/releases/tag/data-fabric-52083526769) · [来源与方法](SOURCES.md) · [云端运行记录](https://github.com/Tom47474/SA-DW-DQN/actions/runs/52083526769)

三组负载分别回放 8 种策略，每组 12 个五分钟窗口。24 组计划提交 11,183,952 笔交易，最终均取得有效提交回执。未确认、无效及客户端丢弃数均为 0。由于窗口末尾发起的部分请求在排空阶段才确认，窗口内吞吐量略低于计划发送速率。

|容量策略|Reserve 延迟 (s)|Reserve TPS|BTCUSDT 延迟 (s)|BTCUSDT TPS|Mempool 延迟 (s)|Mempool TPS|
|---|---:|---:|---:|---:|---:|---:|
|固定 50 笔|0.1687|165.583|0.4295|67.583|0.1818|154.931|
|LearningChain|0.1166|165.587|**0.0830**|**67.639**|0.0836|154.994|
|MPC|0.1250|165.597|0.0872|67.636|0.0766|154.994|
|RLChain|0.0832|165.603|0.0881|67.636|0.0738|154.994|
|ROBB|**0.0428**|**165.625**|0.0883|67.636|**0.0463**|**155.011**|
|BTR|0.0669|165.611|0.0876|67.636|0.0643|154.997|
|MINTO-DQN|0.0887|165.608|0.0873|67.636|0.0820|154.994|
|SA-DW-DQN|0.0697|165.611|0.1033|67.636|0.0659|154.997|

粗体为每列的最优观测值。与固定 50 笔相比，SA-DW-DQN 在三组负载上的确认延迟分别降低 58.66%、75.95% 和 63.72%。在 Reserve 和 Mempool 上，ROBB 在所选时段均采用每块 10 笔的容量，延迟最低，吞吐量最高。各方法在同一负载上的吞吐量极差均小于 0.081 TPS，当前负载下吞吐量主要受发送速率限制。

在 BTCUSDT 上，七种动态策略的容量序列完全一致。Mempool 上 LearningChain、MPC 和 MINTO-DQN 也具有相同的容量序列。各组在独立虚拟机上分别运行一次，三个排序进程在同一主机。相同容量下的差异体现了运行波动。本实验只检验存档调度计划的执行效果。

## 复核

在仓库根目录执行 `python study/fabric/aggregate.py study/fabric/live/52083526769-1`，由 288 条窗口记录重建汇总表。完整日志复核步骤见[数据归档说明](RELEASE.md)和[归档工作流](../../.github/workflows/fabric-data.yml)。[日志索引](live/52083526769-1/artifacts.csv)列出对应原包的 SHA-256。

## 实验设计

[基线说明及文献](../control/baselines.csv) · [通道配置](ci/configtx.yaml) · [自动部署与发压](../../.github/workflows/fabric-live.yml)

[负载和动作计划](schedule.csv)取自[第四章分离测量点回放](../control/refine/README.md)。将每个来源的最后六天分成 144 个不重叠的小时，按平均映射到达率选最高的一段，段号从 1 起依次为 Reserve 72、BTCUSDT 89、Mempool 135。所有方法共用逐窗发送速率。动态方法取三节点、整段起始容量 50、种子 17 的决策轨迹，保留高负载小时开始前一窗的档位。Fixed50 恒为 50。每组 12 窗，每窗 300 秒。高负载子集用于检验给定调档计划能否在测试网络上执行，不代表完整六天的平均表现。这是预定配置序列的回放，不使用运行中的交易反馈重训或重新选档。

历史 [projections.csv](projections.csv) 仅用于实验设计，不参与实测统计。只使用仓库里已有数据和 Python 环境重新生成计划和预估时，在仓库根目录运行 `python study/control/inputs.py` 及 `python study/fabric/plan.py`。实链脚本直接读取计划，无需 PyTorch、网络模型或 HFBTP。

## 另备实验机上的测试环境

下述手工方式假定网络已建好。云端任务通过 [start.sh](ci/start.sh) 创建独立网络。使用专用、可清空、无其他写入和管理员并发操作的测试通道。它会实际写入唯一资产并更新通道配置，通道上原有资产不会被脚本删除。每次全套重复的发压时间为 24 小时，另有通道配置和等待确认的时间。

- 使用 Fabric 2.5 系列的 `peer`、`configtxlator`，通道使用三个 etcdraft 排序节点。保持批次超时、字节上限、背书策略和资源配置一致。排序端口使用服务器 TLS。单排序节点的默认示例网络与本计划不匹配。
- 部署 [Fabric Samples 的 asset-transfer-basic](https://github.com/hyperledger/fabric-samples/tree/main/asset-transfer-basic) 并启用 Gateway。要求支持 AssetExists 和 CreateAsset。每笔交易创建不同资产键。先在没有其他写入的专用测试网络验证权限、时钟和磁盘容量。
- 运行机需要 Python 3.10+、Node.js 20+ 及 npm。在本目录执行 `npm install`，保留生成的依赖锁文件。密钥留在测试机上。下面的环境变量示例使用绝对路径，请按实际网络设置。

```sh
export TEST_ONLY=YES CHANNEL=bench CHAINCODE=basic
export FABRIC_CFG_PATH=/opt/fabric/config
export ORDERER=localhost:7050 ORDERER_HOST=orderer.example.com ORDERER_CA=/opt/lab/orderer-tls-ca.pem
export CORE_PEER_LOCALMSPID=OrdererMSP CORE_PEER_MSPCONFIGPATH=/opt/lab/orderer-admin/msp
export ENDPOINT=localhost:7051 PEER_HOST=peer0.org1.example.com PEER_CA=/opt/lab/peer-tls-ca.pem
export USER_MSP=Org1MSP USER_CERT=/opt/lab/user/cert.pem USER_KEY=/opt/lab/user/key.pem
python run.py --test-channel bench --repeat 1
```

若排序组织的修改策略要求多管理员签名，通过 `EXTRA_SIGNERS` 传入附加签名者的 JSON 数组，例如 `[{"msp":"Orderer2MSP","dir":"/opt/lab/admin2/msp"}]`，不重复加入最终提交身份。通道名称与 `--test-channel` 必须一致。可加 `--dataset Mempool --method SA-DW-DQN` 只运行一组。各次重复按固定种子随机排列各组。注意长时间运行中账本会增长，重复时应记录网络快照、节点配置及初始高度。

[run.py](run.py) 参照 [Fabric 通道更新流程](https://hyperledger-fabric.readthedocs.io/en/release-2.5/channel_update_tutorial.html) 读取配置、计算差分、签名并提交，仅修改 Orderer.BatchSize.MaxMessageCount。每次调档读回配置序号与容量再发压。在正常退出和可处理异常时尝试恢复初值。断电、强制终止、配置已提交但读回超时等情况下，需核对初始清单与链上配置，必要时由管理员恢复。不要在生产网络执行。

## 测量口径

[客户端](client.mjs)使用 [Fabric Gateway](https://hyperledger.github.io/fabric-gateway/main/api/node/interfaces/Contract.html) 提交，等待有效提交状态。每窗的日志逐笔保留交易标识、块号、提交状态和时间，另记客户端丢弃数、无效与未确认数。每窗最多 512 笔并发，最后一次发送后等待已有请求返回。客户端到确认的延迟按有效交易取均值，计量单位为秒。吞吐量为本窗口内收到有效确认的本窗请求数除以 300 秒。排空期间的有效确认计入延迟和有效总数。配置更新、排空和客户端重启时间不计入窗口内 TPS。

完成后在此目录执行 `python report.py runs/<id>`，将占位路径换为控制台打印的目录。它会检查完整标记、计划摘要、窗口覆盖与交易计数。按窗口等权平均后输出延迟、TPS 和 J，另有包含排空与调档耗时的处理率（不含切换组和客户端启动）。检查无效、未确认及丢弃数后再使用。
