# DPO 中的概率位移与奖励可辨识性

**偏好动作的概率下降，是否意味着期望奖励也下降了？** 在六动作实验中，同一条 DPO 训练轨迹使偏好动作的概率从 1/6 降至 0.047280。只改变未被比较的动作的奖励，期望奖励的变化就可以从 −0.238774 变成 +0.044474。

这个仓库提供两组可复现的实验。第一组研究参数几何如何影响概率分配，第二组研究已知的偏好比较能否确定一次策略更新的奖励变化方向。

[查看比较图结果](results/graph/table.csv) · [逐次实验数据](results/graph/runs.csv) · [诊断算法](src/contrast.py) · [复现步骤](#复现实验)

## 比较图能告诉我们什么

假设每个动作是一个节点，有比较信息的两个动作之间连一条边。即使每个动作都参与了相同次数的比较，两个互不连通的组之间仍缺少相对奖励信息。

在已知各条边的 Bradley–Terry 总体偏好概率、奖励不受额外限制时，**当且仅当每个连通分量内的总概率保持不变，期望奖励变化才能被唯一确定**。若再给定奖励范围，就可以计算所有相容奖励下的变化上下界。区间完全为正表示收益上升，完全为负表示收益下降，包含零时保留判断。

![比较图结构、奖励区间宽度差及六动作双环案例](figures/graph.png)

单环和双环的每个节点都有两个邻居，每条边采样 32 次。虚线表示评估时额外提供的跨组比较信息，策略保持不变。右图的橙点为真实奖励变化，灰色区间表示无法确定方向。

| 比较结构 | 训练轨迹 | 实际奖励下降 | 能判断方向 | 无法判断 | 确认下降 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单边 | 120 | 53 | 26 | 94 | 0 |
| 链式 | 120 | 1 | 120 | 0 | 1 |
| 星形 | 120 | 0 | 120 | 0 | 0 |
| 单环 | 120 | 0 | 120 | 0 | 0 |
| 两个不连通的环 | 120 | 1 | 101 | 19 | 0 |
| **合计** | **600** | **55** | **487** | **113** | **1** |

奖励范围取 `[-1, 2]` 时，487 次可判断的更新中有 360 次来自连通图。双环条件下，固定策略并提供一条跨组边的**精确偏好概率**后，剩余 19 次的方向也能确定。

**无法判断不代表安全。** 实际奖励下降的 55 次更新中，54 次落在无法判断的区间里。训练使用有限样本，诊断使用合成环境已知的总体比较概率。一次额外标注不能提供精确概率，奖励可行区间也不具有统计置信水平。

## 六动作机制实验

对比标准 DPO、加入偏好动作负对数似然（NLL）锚定项的 DPO 和固定系数的 DPO-Shift。实验改变奖励向量、特征几何、比较覆盖范围和标签翻转率，并记录每个动作的概率、期望奖励、偏好间隔、KL 散度及正则化目标。

![同一训练轨迹在三种奖励环境中的表现](figures/counterfactual.png)

[反事实数据](results/counterfactual.csv)保留同一策略在三种奖励环境下的完整评估。锚定和 Shift 的效果随场景变化。一阶阈值只适用于局部单对更新，低容量条件同时改变了特征结构和表达能力。合成实验无法说明真实语言模型的性能变化。

<details>
<summary>查看主实验与对照实验图表</summary>

![不同奖励、特征结构、比较覆盖范围和优化目标下的结果](figures/primary.png)

![特征相关性、额外标签翻转率和参考策略的影响](figures/controls.png)

图表的矢量 PDF 与 PNG 均在 [figures](figures/) 中。

</details>

## 实验与文件

| 实验 | 配置 | 训练运行 | 原始批次 | 汇总 |
| --- | --- | ---: | ---: | --- |
| 六动作机制实验 | [suite.json](configs/suite.json) | 11,226 | [567 个 NPZ](results/raw/) | [按场景汇总](results/summary.csv) |
| 比较图实验 | [graph.json](configs/graph.json) | 600 | [30 个 NPZ](results/graph/) | [按图结构汇总](results/graph/summary.csv) |

共 **11,826 次训练**。机制实验包含 4,860 次主实验、6,360 次对照和 6 条确定性轨迹。同一轨迹的反事实评估不重复计数。比较图实验使用 6、20、50 个动作，五种图结构，两种满秩特征和 20 个配对种子。每条轨迹训练 2,000 步，每 20 步记录一次，包含初始状态。

- [核心算法](src/core.py)和[实验运行器](src/run_suite.py)实现三种目标函数、解析梯度及按比较计数聚合的全批量更新。
- [统计分析](src/analyze.py)按种子计算[配对差异](results/paired_effects.csv)及 10,000 次重采样区间。[匹配 KL 结果](results/matched_kl_pairs.csv)保留可配对数量和步数差异。
- [比较图训练](src/graph_suite.py)和[分析](src/graph_analysis.py)使用相同边上的配对随机数，并用独立线性规划逐条核对奖励区间端点。
- [逐次图实验记录](results/graph/runs.csv)中，`oracle` 使用范围 `[-1, 2]`，`wide` 使用 `[-2, 3]`，`empty` 隐去全部比较。三者均用 1、−1、0 表示上升、下降和无法判断。`probe` 使用动作 0 的概率变化，`centered` 把每个连通分量的平均分设为零。
- [发布清单](results/data_manifest.json)记录数据与图表的文件大小和 SHA-256。重新绘制 PDF 后，时间戳等元数据可能改变文件哈希。

## 复现实验

使用 Python 3.11。在仓库根目录执行命令。核心实验采用 NumPy float64，PyTorch 用于独立梯度测试。

```bash
git clone https://github.com/XAA-a/bupt-.git
cd bupt-
python -m venv .venv
```

在 PowerShell 中执行 `.venv\Scripts\Activate.ps1`，或在 Linux 和 macOS 中执行 `source .venv/bin/activate`。安装依赖并运行 8 项测试。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 直接复核已发布数据

以下命令使用已有的原始批次，重新计算比较图统计、表格和图像。输出会写入同名文件。

```bash
python -m src.check_artifacts
python -m src.graph_analysis
python -m src.graph_figure
python -m src.verify_graph_claims
```

### 从头训练

建议在独立副本中操作。比较图训练会重写 `results/graph/` 中的 30 个原始批次。六动作运行器会校验并复用已有批次。如需从头运行，先将副本中的 `results/raw/` 移到其他位置。已提供冻结配置，无需执行 `--freeze`。

```bash
python -m src.run_suite --sanity
python -m src.analyze --sanity
python -m src.run_suite
python -m src.analyze
python -m src.check_artifacts
python -m src.figures
python -m src.control_report
python -m src.graph_suite
python -m src.graph_analysis
python -m src.graph_figure
python -m src.verify_graph_claims
```

## 相关研究

- [直接偏好优化 DPO](https://arxiv.org/abs/2305.18290)
- [DPO-Positive 与偏好回答似然下降](https://arxiv.org/abs/2402.13228)
- [偏好优化中的似然位移](https://arxiv.org/abs/2410.08847)
- [DPO-Shift](https://arxiv.org/abs/2502.07599)
- [比较图拓扑与成对比较的估计误差](https://arxiv.org/abs/1505.01462)
- [奖励学习中的不变性与部分可辨识性](https://arxiv.org/abs/2203.07475)
- [数据覆盖与偏好微调](https://arxiv.org/abs/2406.01462)
