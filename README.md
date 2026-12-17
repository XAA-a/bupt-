# DPO 中的参数几何与奖励歧义

本项目是一项人工智能研究生课程研究，通过六个离散动作组成的可控环境，分析直接偏好优化（Direct Preference Optimization，DPO）的优化机制。

研究的核心问题是，偏好动作的概率下降在什么情况下会伴随期望奖励下降。实验考察参数几何、模型表达能力、偏好比较的覆盖范围，以及未观测动作的奖励信息对这一判断的影响。核心计算使用本地 CPU 和 NumPy float64，无需下载语言模型或使用 GPU。

## 主要功能

- 实现标准 DPO、加入偏好动作负对数似然（NLL）锚定项的 DPO，以及固定系数的 DPO-Shift。
- 比较独立满秩、耦合满秩和双参数三类特征矩阵。双参数条件同时改变几何结构和表达能力。
- 在三种奖励向量、三种比较覆盖范围及不同额外标签翻转率下，生成固定的 Bradley–Terry 偏好数据。
- 保持训练策略轨迹完全相同，仅改变未观测动作的奖励，进行反事实评估。
- 精确计算期望奖励、各动作概率、优质动作集合的概率质量、KL 散度、熵、偏好交叉熵和 KL 正则化奖励目标。
- 生成配对 Bootstrap 置信区间、敏感性分析，以及标明未达到和越过目标情况的匹配 KL 比较。

所使用的优化目标和似然位移现象均已有相关研究。本项目提供可控实现和机制分析，合成环境中的结果不构成语言模型性能提升的证据。

## 仓库结构

```text
configs/suite.json       已冻结的实验配置
src/core.py             策略、损失函数、解析梯度与评估指标
src/run_suite.py        CPU 实验运行与续跑校验
src/analyze.py          标量结果、配对统计与诊断分析
src/check_artifacts.py  对重新生成的原始数据及标量结果进行独立校验
src/figures.py          诊断图与主实验汇总 CSV
src/control_report.py   各项对照实验的结果表
tests/test_core.py      自动微分、有限差分与恒等式检查
requirements.txt        固定版本的 Python 依赖
results/raw/            567 个正式实验原始数据批次
results/                完整统计结果、环境信息与校验记录
figures/                三组实验图表的 PDF 和 PNG 文件
```

仓库包含实验代码、配置、正式实验数据和图表。论文文件及研究工作流工具未上传。数据对应 11,226 次训练运行，包括 4,860 次主实验、6,360 次对照实验和 6 条确定性训练轨迹。原始批次保留记录步数、动作概率、损失、最终参数、比较计数、随机种子、特征、参考策略、奖励、配置及实测训练耗时。

`results/data_manifest.json` 列出已发布数据与图表的大小和 SHA-256 校验值。小规模检查数据、运行队列和临时日志仍由 Git 忽略。环境记录来自原始实验，安装的 PyTorch 带有 CUDA 版本标记，但核心计算与正确性测试使用 CPU float64。

## 查看实验图表

![同一策略轨迹在不同奖励环境下的表现](figures/counterfactual.png)

反事实实验保持策略轨迹相同，展示未观测奖励变化如何改变期望奖励后果。

![主实验的奖励结果](figures/primary.png)

主实验比较不同奖励、特征结构、比较覆盖范围和优化目标。

![几何结构、标签噪声和参考策略的对照实验](figures/controls.png)

对照图展示特征相关性、额外标签翻转率和参考策略的影响。同目录下提供对应的矢量 PDF。

## 环境安装

建议使用 Python 3.11，所有命令均在仓库根目录执行。

```bash
git clone https://github.com/XAA-a/bupt-.git
cd bupt-
python -m venv .venv
```

在 PowerShell 中执行 `.venv\Scripts\Activate.ps1` 激活环境，在 Linux 或 macOS 中执行 `source .venv/bin/activate`。

```bash
python -m pip install -r requirements.txt
```

PyTorch 仅用于独立的正确性测试，测试明确使用 CPU float64。如需安装 CPU 专用版本，可先执行以下命令，再安装其余依赖。

```bash
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 正确性测试与小规模检查

```bash
python -m unittest discover -s tests -v
python -m src.run_suite --sanity
python -m src.analyze --sanity
```

测试通过 PyTorch 自动微分和有限差分核对解析梯度，验证计数聚合与逐样本损失的等价性、相关目标退化为标准 DPO 时的一致性，以及局部梯度预测。小规模检查在一个主实验场景中使用两个随机种子，结果写入独立的检查目录。

## 运行完整实验

```bash
python -m src.run_suite
python -m src.analyze
python -m src.check_artifacts
python -m src.figures
python -m src.control_report
```

冻结配置共包含 4,860 次主实验、6,360 次对照实验和 6 条确定性训练轨迹，训练记录按方法和配置批次保存为 567 个 NPZ 文件。随机实验设置使用 20 组配对数据集。主实验采用 512 条比较、2,000 次全批量梯度更新和 0.01 的学习率，每 20 次更新记录一次状态，以最后一次迭代作为主要比较结果。重复比较通过整数计数进行精确聚合，保持全批量优化目标不变。

续跑时，程序会核对配置、数据、特征、参考策略、随机种子和轨迹信息，再复用已完成的批次。如需独立重跑，可重新克隆仓库，或先保留并移走已有的生成结果。随仓库提供的配置已经冻结，无需执行 `--freeze`，该选项仅用于配置文件尚不存在时生成新配置。

分析覆盖所有已记录的对照设置。配对 Bootstrap 置信区间使用 10,000 次重采样，固定随机种子为 20261215。匹配 KL 比较使用首次越过目标值的已记录检查点，并报告未达到目标或越过容差范围的情况。这类比较可能存在配对覆盖不完整、更新次数不一致的问题。

主要生成结果均位于 `results/` 目录，包括 `runs.csv`、`summary.csv`、`paired_effects.csv`、`matched_kl.csv`、`matched_kl_pairs.csv`、`counterfactual.csv`、`geometry.csv`、`completeness.json` 和 `artifact_checks.json`。图表以 PDF 和 PNG 格式保存到 `figures/` 目录。

## 结果解读与研究局限

当偏好比较未覆盖其他动作的奖励信息时，仅凭偏好动作的概率变化无法判断奖励后果。在所有已观测比较上保持一致的不同奖励环境中，同一策略轨迹可能带来期望奖励上升，也可能带来下降。锚定项和偏移项的收益与代价依赖具体实验设置。

梯度符号分析和锚定阈值属于局部诊断，无法保证整个训练过程的行为。满秩特征矩阵进行了尺度匹配，但几何结构仍会影响有限步优化。低容量条件同时改变几何与表达能力，无法单独归因。受限目标的数值参考值是多次搜索找到的最好结果，未经全局最优性认证。本项目未提出新算法，也未评估自然语言回答的正确性。

## 相关研究

- [直接偏好优化 DPO](https://arxiv.org/abs/2305.18290)
- [DPO-Positive 与偏好回答似然下降](https://arxiv.org/abs/2402.13228)
- [偏好优化中的似然位移](https://arxiv.org/abs/2410.08847)
- [DPO-Shift](https://arxiv.org/abs/2502.07599)
