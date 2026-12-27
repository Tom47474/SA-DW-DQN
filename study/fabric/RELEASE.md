表 4-11 的三排序节点 Fabric 测量数据。每个 ZIP 对应一个负载和一种策略，共 24 个原始数据包，包含 288 个五分钟窗口的交易日志。实验回放已记录的容量决策，每组独立部署在一台云端虚拟机上。原始负载只用于生成发送计划。

- [测量任务](https://github.com/Tom47474/SA-DW-DQN/actions/runs/52083526769)与[来源、处理及实验条件](https://github.com/Tom47474/SA-DW-DQN/blob/main/study/fabric/SOURCES.md)
- table411.csv 为基于有效提交回执复算的 24 组指标。artifacts.csv 含原始压缩包的 GitHub Actions 编号、大小和 SHA-256。
- 复算时，将每个 ZIP 解压到 raw 下与文件同名的子目录（去掉 .zip），从本版本仓库根目录执行 `python study/fabric/aggregate.py study/fabric/live/52083526769-1 --raw raw`。该命令只读取日志和计划，无需部署 Fabric。

本次发布仅归档实验数据。
