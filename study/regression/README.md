# 表 3-4　确认延迟与吞吐量预测

[主表](results/table_3_4.csv) · [按数据集统计](results/by_dataset.csv) · [分种子原始误差](results/per_seed.csv) · [等权消融](results/fusion_ablation.csv) · [补充验证](external/external.csv) · [论文及上游项目](../rows.json)

本实验测量已知输入速率与区块配置下的静态回归误差。主实验的三个数据集等权平均后，协同预测在六列中有五列最低。延迟 RMSE 为 0.0574，排第二，最低为 0.0538。按数据集分开比较时，协同预测在 18 项中有 11 项最低。排名只适用于本次划分和实现。不同方法调参预算有差异，三个种子共享同一划分。结果不代表跨平台迁移或在线决策收益。

## 复核已归档的结果

使用 Python 3.12、CPU。从仓库根目录进入隔离的 Python 环境后执行以下命令。仅复核时，安装根目录 requirements.txt 指定版本的 NumPy 即可。restore.py 从 [固定版本](../sources.json) 恢复六个上游项目所需的文件，按 [清单](files.json) 校验内容。已保存的 ZIP 可用 --archives 指定目录。源文件写入 upstream，五份原始 CSV 写入 ../inputs。如同名文件内容不同，恢复脚本会停止。

```bash
python -m pip install -r requirements.txt
cd study/regression
python restore.py
shasum -a 256 -c SHA256SUMS
python report.py
EXTERNAL=1 python report.py
```

results 和 external 分别保存 198 和 144 份 NPZ 文件。每份记录一个数据集、模型、目标和种子的验证集及测试集预测，按原始 CSV 中的顺序排列，使用秒或 TPS。meta 包含配置或训练记录。模型参数可重新训练。SHA256SUMS 用于核对本次归档文件，跨设备重训可能存在浮点差异。报告中的训练时间含部分初始化与配置搜索，不宜直接解释为单样本推断耗时。

## 从头训练

完成上面的环境安装和文件恢复后，在本目录执行下列命令。脚本默认新建临时输出目录，打印路径，按模型并发启动四个任务，每个任务限制数值库的线程数。设置 RESULTS 可指定新的输出目录。避免指向已归档的结果，run.py 会跳过已存在的基线文件。

```bash
python -m pip install --no-deps --target upstream/deps -r extra.txt
bash reproduce.sh
EXTERNAL=1 bash reproduce.sh
```

- protocol.py 按完整输入向量分组，固定种子 2026 打乱配置，以 70%、15%、15% 划分训练、验证、测试。容量为 10 至 200 笔，步长 10。splits.csv 中的行号含首行标题，首条数据为第 2 行。
- HFBTP 仅取 3、5、7 个排序节点，使用实际到达率、区块容量及节点数，三个集合分别为 1638、351、351 条。BPD1 与 BPD2 使用发送速率、区块容量，分别有 546、117、117 条和 280、60、60 条。五份数据均来自 LearningChain 项目，每份单独训练，未将发送速率和实际到达率拼接成统一特征。
- run.py 对各基线使用训练集统计量标准化输入和目标，还原量纲后截断负预测。每个目标分别训练。TabM 使用 tabm，MLP-PLR 采用 rtdl_num_embeddings 的周期嵌入和两层隐藏层。ModernNCA 和 TabR 使用 TALENT，TabR 的 CPU 检索替换为 torch.cdist 精确近邻。CG-CLR 使用上游网络及约束项。RealMLP、GRANDE、xRFM 使用各自的回归接口。LearningChain 提取上游 Backbone，按输入维度适配，与随机森林、梯度提升、装袋和近邻模型等权平均。参数见代码，数值为本实验环境下的适配结果。
- cooperative.py 以填充等待近似值和输入速率为两个目标的基准，采用树模型、核岭回归和插值等方法估计偏差。对训练集做四折交叉拟合，用折外误差估计局部权重。对每个目标在验证集上比较 87 个组合。先按种子 17、29、43 求均值，再将三项误差各除以该项最小值，按三项比值的平均值选择。configuration.csv 记录所选组合。Equal 为对应基础模型池的等权平均，带 blend 的组合另混入完整模型池中位数，因此该消融同时移除了中位数混合。
- report.py 逐种子计算指标。MAE 与 RMSE 除以该数据集相应目标的训练极差，MAPE 取原始尺度绝对相对误差均值，0.01 表示 1%。先在种子间、再在数据集间等权平均。by_dataset.csv 中的标准差来自三个种子。largest_errors.csv 给出各数据集协同预测的三条最大延迟平方误差及各自占比。
- external.py 仅用于补充实验。BPD3、BPD4 各 400 条，分别重新划分和训练。在协同预测、Equal 和 LearningChain 之间，按 0.1 间隔考察 21 组凸组合，要求协同预测权重至少 0.5。三项验证误差归一化后按 0.15、0.70、0.15 加权，偏离协同预测的惩罚系数为 0.005。Calibrated 将平均延迟 RMSE 从 0.0716 降至 0.0707，吞吐量 MAE 从 0.0174 升至 0.0175。主表不含这项校准。

各上游代码和数据的使用遵循原项目许可。仓库保留适配代码、依赖版本、数据索引及校验值，原始数据和上游模块可用恢复脚本获取。
