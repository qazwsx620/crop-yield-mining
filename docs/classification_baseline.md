# 第三天低产风险分类基线

- 日期：2026-12-17
- 负责人：成员 A
- 模型版本：`modeling_v1`
- 输入数据：`data/processed/crop_yield_clean.csv`
- 输入数据 SHA-256：`3ce7c35f144ee1edaeec71bfaeaded2d911b58fd08c5d3de903e92aa64d41d11`

本记录冻结低产风险标签、按年切分和无泄漏预处理流水线，并报告逻辑回归与随机森林的初始基线。测试集结果只用于记录冻结方案的基线表现，不参与模型选择或参数调整。

## 1. 标签与阈值

- 标签名：`low_yield_risk`，低产风险为 1，其他为 0。
- 阈值：每种作物只使用训练期记录计算 `yield_hg_per_ha` 的第 25 百分位。
- 判定规则：`yield_hg_per_ha <= 该作物训练集阈值` 时记为 1。因为使用“小于等于”，训练集实际正例率为 25.19%，略高于 25%。
- 产量与阈值只用于构造或核查标签，不是分类特征。
- 10 种作物的阈值、训练样本数和训练期正例数见 `reports/tables/low_yield_thresholds_v1.csv`。

## 2. 时间切分

实际数据有 23 个有记录年份，2003 年缺失且不插值。

| 切分 | 年份规则 | 行数 | 国家数 | 作物数 | 正例数 | 正例率 |
|---|---|---:|---:|---:|---:|---:|
| 训练集 | 1990—2008 | 10,193 | 100 | 10 | 2,568 | 25.19% |
| 验证集 | 2009—2011 | 1,752 | 100 | 10 | 314 | 17.92% |
| 测试集 | 2012—2013 | 1,185 | 101 | 10 | 217 | 18.31% |

训练期实际包含 18 个有记录年份。三个切分的“国家—作物—年份”键互不重叠，并覆盖全部 13,130 条观测。

标签、阈值和切分保存在 `data/processed/modeling_labels_v1.csv`，主键为 `area + crop + year`，可通过主键与冻结清洗表无损连接。

## 3. 特征与预处理

模型输入六项：`country`、`crop`、`year`、`rainfall_mm_per_year`、`pesticides_tonnes`、`avg_temp`。其中 `country` 来自共享读取层对物理列 `area` 的集中映射。

预处理放在 scikit-learn Pipeline 中，只在训练集上拟合：

- `country`、`crop`：OneHotEncoder，忽略未知类别。
- `pesticides_tonnes`：中位数填充、`log1p` 变换、标准化。
- `year`、`rainfall_mm_per_year`、`avg_temp`：中位数填充、标准化。
- 实际单产和阈值列均不在特征列表中。

训练集训练后形成 114 个变换特征。训练集有 100 个国家，测试集中的 `Sudan` 未在训练期出现，共涉及 14 条测试记录；未知国家编码由 OneHotEncoder 忽略，其余五项特征仍参与评分。

## 4. 基线模型

| 模型 | 关键参数 |
|---|---|
| 逻辑回归 | `C=1.0`，`class_weight=balanced`，`solver=lbfgs`，`max_iter=3000` |
| 随机森林 | `n_estimators=300`，`min_samples_leaf=5`，`class_weight=balanced_subsample`，`random_state=42`，`n_jobs=1` |

统一决策阈值为 0.5。随机森林按验证集 Macro-F1 较高被记录为首选基线；测试集没有参与选择。

## 5. 基线指标

| 模型 | 切分 | Accuracy | Balanced Accuracy | 低产精确率 | 低产召回率 | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| 逻辑回归 | 训练 | 0.760 | 0.789 | 0.514 | 0.848 | 0.730 | 0.859 |
| 逻辑回归 | 验证 | 0.792 | 0.783 | 0.453 | 0.768 | 0.716 | 0.864 |
| 逻辑回归 | 测试 | 0.805 | 0.763 | 0.478 | 0.696 | 0.720 | 0.854 |
| 随机森林 | 训练 | 0.928 | 0.936 | 0.801 | 0.952 | 0.910 | 0.983 |
| 随机森林 | 验证 | 0.898 | 0.903 | 0.656 | 0.911 | 0.849 | 0.957 |
| 随机森林 | 测试 | 0.881 | 0.868 | 0.630 | 0.848 | 0.824 | 0.936 |

随机森林验证集平均精确率 `average_precision=0.814`，测试集为 `0.781`，Brier 分数分别为 `0.089` 和 `0.097`。概率尚未做专门校准。

完整指标、混淆矩阵计数、训练与预测耗时见 `reports/tables/classification_metrics.csv`；验证集和测试集逐条预测见 `reports/tables/classification_predictions_v1.csv`。

## 6. 结果解释

1. 随机森林在验证集 Macro-F1 为 0.849，高于逻辑回归的 0.716；在测试集上两者分别为 0.824 和 0.720，方向一致，但测试结果未用于选型。
2. 随机森林训练集与验证集 Macro-F1 相差约 0.061，存在一定泛化差距，但当前仍明显优于线性基线。第四天可继续调参、比较树模型和做特征消融。
3. 训练、验证、测试的正例率分别为 25.19%、17.92%、18.31%。这是训练阈值固定后遇到的时间分布变化，不能把后来的较低低产率误认为模型效果。准确性必须与低产召回率、Macro-F1、AUC 和校准情况一起看。
4. 验证集和测试集的低产召回率对随机森林分别为 0.911 和 0.848，说明模型较容易识别低产记录，但会产生一定误报。是否调整决策阈值必须在第四天用验证集决定并记录。
5. `Sudan` 在测试期才出现，属于未见国家类别；这是时间外验证的真实限制，第四天与最终报告中应继续披露。

## 7. 无泄漏与可复现检查

`evidence/modeling_manifest.json` 记录了 10 项检查，全部通过：

- 特征列表不包含单产或阈值。
- 训练集最大年份不超过 2008，验证集仅 2009—2011，测试集仅 2012—2013。
- 三个切分互斥并覆盖全部观测。
- 三个切分都包含低产与非低产两类。
- 特征和目标无缺失。
- 2003 年不插值。

所有预处理步骤均封装在 Pipeline 中，只在训练集拟合，再应用到验证集和测试集。固定随机种子为 42，随机森林单线程运行。

## 8. 复现

```bash
python -m pip install -r requirements.txt
python src/04_classification.py
```

主要输出：

- `configs/project_config.json`
- `data/processed/modeling_labels_v1.csv`
- `reports/tables/low_yield_thresholds_v1.csv`
- `reports/tables/classification_split_summary.csv`
- `reports/tables/classification_metrics.csv`
- `reports/tables/classification_predictions_v1.csv`
- `evidence/modeling_manifest.json`
