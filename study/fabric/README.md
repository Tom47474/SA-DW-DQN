# 三排序节点 Fabric 的验证方案

**尚未运行实链实验。** [表 4-11 的预估值](projections.csv)标有 `PROJECTION_ONLY`，沿用表 4-5 的 HFBTP 留出曲线，先按 1 TPS 间隔生成网格，再按各窗的到达率、容量查值并线性插值，最后对 12 个窗口取平均。它们只服务于实验设计。后续网络测量单独写入 `runs/<id>/measured.csv`，代码不会用估算补齐缺失的测量。

## 实验设计

表 4-11 对比固定 50 笔、LearningChain、MPC、RLChain、ROBB、BTR、MINTO-DQN 和 SA-DW-DQN。在每组来源负载上，所有策略使用相同的时间窗口。全套包含 24 个组合、288 个五分钟窗口。逐行结果见 [projections.csv](projections.csv)，方法及文献见 [baselines.csv](../control/baselines.csv)。

在 BTCUSDT 的所选小时，七种动态策略均连续 12 窗选择 10 笔。在 Mempool 的所选小时，LearningChain、MPC 和 MINTO-DQN 的动作完全一致。相同负载与容量在同一留出曲线上给出相同预估。表中并列最优值均加粗。

[负载和动作计划](schedule.csv)取自[第四章分离测量点回放](../control/refine/README.md)。将每个来源的最后六天分成 144 个不重叠的小时，按平均映射到达率选最高的一段，段号从 1 起依次为 Reserve 72、BTCUSDT 89、Mempool 135。所有方法共用逐窗发送速率。动态方法取三节点、整段起始容量 50、种子 17 的决策轨迹，保留高负载小时开始前一窗的档位。Fixed50 恒为 50。每组 12 窗，每窗 300 秒。高负载子集用于检验给定调档计划能否在测试网络上执行，不代表完整六天的平均表现。这是预定配置序列的回放，不使用运行中的交易反馈重训或重新选档。

只使用仓库里已有数据和 Python 环境重新生成计划和预估时，在仓库根目录运行 `python study/control/inputs.py` 及 `python study/fabric/plan.py`。实链脚本直接读取计划，无需 PyTorch、网络模型或 HFBTP。

## 另备实验机上的测试环境

脚本不会创建网络。使用专用、可清空、无其他写入和管理员并发操作的测试通道。它会实际写入唯一资产并更新通道配置，通道上原有资产不会被脚本删除。每次全套重复的发压时间为 24 小时，另有通道配置和等待确认的时间。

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

## 测量与替换

[客户端](client.mjs)使用 [Fabric Gateway](https://hyperledger.github.io/fabric-gateway/main/api/node/interfaces/Contract.html) 提交，等待有效提交状态。每窗的日志逐笔保留交易标识、块号、提交状态和时间，另记客户端丢弃数、无效与未确认数。每窗最多 512 笔并发，最后一次发送后等待已有请求返回。客户端到确认的延迟按有效交易取均值，计量单位为秒。吞吐量为本窗口内收到有效确认的本窗请求数除以 300 秒。排空期间的有效确认计入延迟和有效总数。配置更新、排空和客户端重启时间不计入窗口内 TPS。

完成后在此目录执行 `python report.py runs/<id>`，将占位路径换为控制台打印的目录。它会检查完整标记、计划摘要、窗口覆盖与交易计数。按窗口等权平均后输出延迟、TPS 和 J，另有包含排空与调档耗时的处理率（不含切换组和客户端启动）。检查无效、未确认及丢弃数后再使用。测满全部 24 个组合后，以 measured.csv 逐项替换表 4-11，把中英文表题、上下文和实验条件同步改为实际测量口径。原始日志默认不进入 Git。
