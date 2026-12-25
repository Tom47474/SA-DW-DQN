# CFAD 六步直接预测

[表 3-2](table_3_2.csv) · [原始误差与归一化误差](summary.csv) · [与最低误差基线的差距](comparison.csv) · [各随机种子结果](per_seed.csv) · [验证集配置选择](validation.csv) · [NASA 分组](nasa_segments.csv)

给定过去 48 个五分钟窗口的事件速率，一次输出后续 6 个窗口的速率。下表为测试集归一化误差，括号内为相对于该指标下最优外部基线的降幅。降幅按未舍入值计算。

| 序列 | CFAD MAE | MAE 对照 | CFAD RMSE | RMSE 对照 |
| --- | ---: | --- | ---: | --- |
| Reserve | 0.0248（2.17%） | TimeMixer | 0.0325（2.69%） | TimeMixer |
| BTCUSDT | 0.0110（3.56%） | PatchTST | 0.0208（1.07%） | TimeKAN |
| NASA | 0.0118（4.76%） | TimeMixer | 0.0244（3.05%） | TimeMixer |

## 适用范围

- 本轮仅训练 CFAD。九种外部基线来自 [d8a9983](https://github.com/Tom47474/SA-DW-DQN/commit/d8a9983999dab7d703386b2be7e7d76a374a7bbb)。每个种子的真实目标均已逐点核对。旧版六步 CFAD 记录见 [原汇总](../summary.csv)，保留用于版本追溯。BTCUSDT 的原尺度 RMSE 从 9.52297 变为 9.52880，略有上升。本轮六项均值均低于外部基线。
- 九个基线沿用归档配置，CFAD 另做了配置选择。各方法训练预算不等。历史测试汇总曾用于定位问题，测试段不属于独立盲测。相邻目标重叠，均值排名不表示统计显著或普遍最优。
- [单步预测器](../../forecast.py) 用于第四章控制器，其输入为 24 个窗口。本次未重训单步模型或强化学习策略，也未替换原有回放数据。

## 模型与验证方案

[model.py](model.py) 的四组滤波器分别取最近五组宽度为 1、2、4、8 的均值。对每组用共享的两个三点卷积聚合，将最后一个分组的嵌入与聚合向量拼接，逐通道门控。线性输出预测相对最近四个窗口均值的偏差。周期分支在训练段一阶差分上搜索滞后 6 至 44，最大相关系数超过 0.2 时使用对应滞后。线性残差的岭回归初始化仅使用训练窗口。对连续三个零计数的历史，六步输出均取零。

| 数据集 | 选定配置 | 处理 | 绝对误差损失权重 |
| --- | --- | --- | ---: |
| Reserve | phase_l1_ridge | 24 窗口周期修正与全历史线性残差 | 0.40 |
| BTCUSDT | log_robust | log1p 与窗口标准差缩放 | 0.50 |
| NASA | log_mix | log1p | 0.25 |

[train.py](train.py) 中的配置共 22 项。周期检验不通过时，若干配置的计算路径会重合。记录包含最终配置集合的 198 份训练日志与权重。每次训练以 Adam 更新，初始学习率 0.002，批量 128，梯度范数上限 1，最多 12 轮，验证 RMSE 连续 3 轮未下降时停止。混合损失为标准化空间的绝对误差与平方误差加权和。单次计时不含初始化和数据准备。

每条序列的前 5184 个点训练，最后 1728 个点测试，中间验证。训练阶段的输入文件读取到验证段末为止。各配置在随机种子 17、29、43 下分别取验证 RMSE 最低的轮次。对两个验证指标分别求三种子均值，除以该指标在所有候选中的最低均值并减一。以两个相对增幅的最大值最小为选择准则，逐数据集固定一个配置。[selection.json](selection.json) 保存测试前确定的配置和权重哈希。

每个种子合并 1723 个起点的全部六步误差计算指标，再对三个种子取均值。以各自前 5184 个点的极差归一化。NASA 有 981 个起点的前三个窗口连续为零。其余 742 个起点上，CFAD 的归一化 MAE、RMSE 为 0.02733、0.03714，DLinear 为 0.02749、0.03731。日志缺失可能被误认为真实空闲。

## 复核与调用

使用根目录 requirements.txt 的 Python 3.12 环境。在仓库根目录执行下列命令。audit 和 segments 仅读取归档预测，测试脚本还会用九份选定的 CFAD 权重重放预测并核验结果。

```sh
python study/cfad/audit.py
python study/cfad/segments.py
python study/cfad/test_cfad.py
```

传入原始的每秒事件数，无需手工标准化。默认种子为 17。单次调用只载入一个模型。

```python
import numpy as np
from study.cfad.predict import predict

x = np.loadtxt("study/inputs/Reserve_5min.csv", delimiter=",", skiprows=1, usecols=4)
print(predict("Reserve", x[-48:]))
```

若需从头复现，请在单独目录生成结果，防止覆盖归档。

```sh
set -eu
OUT=$(mktemp -d)
for ds in Reserve BTCUSDT NASA
do
    python study/cfad/train.py "$ds" --folder "$OUT/validation"
done
python study/cfad/select_model.py --root "$OUT"
python study/cfad/evaluate.py --root "$OUT"
python study/cfad/audit.py --root "$OUT"
python study/cfad/segments.py --root "$OUT"
echo "$OUT"
```
