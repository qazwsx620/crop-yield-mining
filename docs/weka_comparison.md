# Weka 分类对照记录

- 日期：2026-12-19
- 负责人：成员 A
- 对照版本：`weka_classification_v1`

本记录用 Weka 3.8.6 在冻结的同一数据切分上复核随机森林与 J48，并与 Python 主模型和调优随机森林进行描述性比较。Weka 只用于工具对照，不改变第四天按验证集 Macro-F1 冻结的 Python 主模型。

## 1. 工具与校验

| 项目 | 值 |
|---|---|
| Weka 版本 | 3.8.6 |
| Java | 21.0.6 |
| 官方压缩包 SHA-1 | `08c9c88f24fa26db875853dfc43e349e7dd7ba52` |
| `weka.jar` SHA-1 | `e3efde5c09eafa1968cb49506acdcbee852573eb` |
| `weka.jar` SHA-256 | `b89ae14ee7bf97627b07e8a932b3bebcd3a1288d2d25ebb348a04326f7cd0fd9` |
| 官方下载入口 | `https://downloads.sourceforge.net/project/weka/weka-3-8/3.8.6/weka-3-8-6.zip` |

Weka 压缩包与 jar 保存在项目外的临时工具目录，没有提交进仓库。脚本用 `--weka-jar` 接收工具路径。

Java 21 运行 Weka 3.8.6 时加入：

```text
--add-opens=java.base/java.lang=ALL-UNNAMED
-Dfile.encoding=UTF-8
```

第一条避免 Weka 包管理器在 Java 21 下的反射访问异常，第二条保证带重音符号的国家名称按 UTF-8 读取。

## 2. ARFF 导出

目录：`data/weka/classification_v1/`

| 文件 | 行数 | 用途 |
|---|---:|---|
| `crop_yield_train.arff` | 10,193 | 训练期拟合 |
| `crop_yield_validation.arff` | 1,752 | 验证集比较 |
| `crop_yield_test.arff` | 1,185 | 留出测试 |
| `crop_yield_train_validation.arff` | 11,945 | 冻结后最终重训 |

属性顺序与 Python 输入一致：

1. `country`：名义变量，101 个值；训练期未见国家仅在测试文件中有记录。
2. `crop`：名义变量，10 个值。
3. `year`：数值。
4. `rainfall_mm_per_year`：数值。
5. `pesticides_tonnes`：数值。
6. `avg_temp`：数值。
7. `low_yield_risk`：类别 `{0,1}`，放在最后一列。

ARFF 的哈希、大小和逐文件行数见 `evidence/weka_comparison_manifest.json`。

## 3. 评估协议与模型参数

- 验证阶段：用训练集 ARFF 拟合，用验证集 ARFF 评估。
- 测试阶段：主模型和阈值已经冻结后，用训练+验证 ARFF 重训，用测试集 ARFF 评估。
- Python 行来自冻结的 `final_model_metrics.csv` 与 `model_comparison.csv`，没有重算或改写。
- Weka 指标从每个测试实例导出的预测类别和类别 1 概率重新计算，因此 Macro-F1、低产召回率、AUC、AP、Brier 的口径与 Python 一致。

Weka 随机森林：

```text
-I 300 -K 2 -M 2 -S 42 -num-slots 1 -depth 0
```

300 棵树、每节点随机考察 2 个特征（接近 Python 六特征的 `sqrt`）、最小叶节点 2、随机种子 42、单线程。Weka RandomForest 没有与 Python `class_weight=balanced` 对应的同类权重设置。

Weka J48：

```text
-C 0.25 -M 2
```

使用 Weka 3.8.6 默认剪枝 J48 设置。J48 与随机森林直接输出最大类别概率对应的类别，不与 Python 的冻结阈值 0.68 对齐。

## 4. 结果对比

### 验证集

| 工具与模型 | Accuracy | Balanced Accuracy | 低产召回率 | Macro-F1 | ROC-AUC | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python ExtraTrees 主模型，阈值 0.68 | 0.945 | 0.918 | 0.876 | **0.909** | 0.970 | 0.857 | 0.062 |
| Python 调优随机森林，阈值 0.62 | 0.942 | 0.912 | 0.866 | 0.903 | 0.967 | 0.843 | 0.067 |
| Weka RandomForest | 0.941 | 0.921 | **0.889** | 0.904 | **0.972** | **0.871** | **0.046** |
| Weka J48 | 0.939 | 0.893 | 0.822 | 0.896 | 0.952 | 0.821 | 0.052 |

### 留出测试集

| 工具与模型 | Accuracy | Balanced Accuracy | 低产召回率 | Macro-F1 | ROC-AUC | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python ExtraTrees 主模型，阈值 0.68 | **0.953** | **0.909** | **0.839** | **0.919** | 0.966 | 0.901 | 0.055 |
| Weka RandomForest | 0.946 | 0.903 | 0.834 | 0.908 | **0.970** | **0.919** | **0.041** |
| Weka J48 | 0.944 | 0.889 | 0.802 | 0.903 | 0.934 | 0.843 | 0.049 |

图：`reports/figures/weka_model_comparison.png`。完整指标与运行时间见 `reports/tables/weka_comparison.csv`，逐实例预测见 `reports/tables/weka_predictions.csv`。

## 5. 结果解释

1. **两种树集成结果接近。** 验证集上 Python ExtraTrees 的 Macro-F1 0.909 略高于 Weka RandomForest 的 0.904，Weka RF 的 AUC 0.972 略高于 Python 的 0.970。差异很小，说明树集成规律不是某个库或某次实现的偶然结果。
2. **测试集侧重点不同。** Python ExtraTrees 在冻结阈值下 Macro-F1 更高；Weka RandomForest 的 AUC、AP 和 Brier 更好，排序和概率分布更占优。由于 Weka RF 未使用相同类别权重、阈值和预处理，这不是严格控制变量后的“库优劣”结论。
3. **J48 较弱但可解释。** J48 的单树在验证/测试上的 AUC 和 AP 均低于两个森林模型，测试低产召回率 0.802 也较低；其 Accuracy 仍超过 0.94，说明类别不平衡时只看 Accuracy 会掩盖差异。
4. **主模型不变。** 第四天已按验证 Macro-F1 冻结 Python ExtraTrees 与阈值 0.68；Weka 对照用于复核，不在看到测试结果后替换主模型。
5. **Weka RF 的 Brier 较低不等于已校准。** Brier 较低只说明当前留出集上的平方误差较小；系统仍按未校准风险分数展示，并保留非因果声明。

## 6. 口径差异

- Python：国家/作物 OneHot、农药 `log1p`、数值标准化、类别权重、概率阈值 0.68。
- Weka：国家/作物直接作为名义变量，数值原始尺度，RandomForest 无同类类别权重，分类由最大类别概率决定。
- Weka ARFF 保留了所有名义取值，包括只在测试期出现的 `Sudan`；训练实例中没有该国记录，因此 Weka 测试指标仍包含未知国家，口径与 Python 全测试集一致。
- Weka 的类别声明为 `{0,1}`，Weka 汇总默认可能把第 1 个名义值当作正类，因此本文不使用 Weka 默认汇总的正类指标，而是按类别 1 的概率和显式预测标签重新计算。

## 7. 复现

```bash
python src/08_weka_classification.py --weka-jar "C:/path/to/weka.jar"
```

脚本生成：

- `data/weka/classification_v1/crop_yield_*.arff`
- `data/weka/classification_v1/logs/*.log`
- `reports/tables/weka_comparison.csv`
- `reports/tables/weka_predictions.csv`
- `reports/figures/weka_model_comparison.png`
- `evidence/weka_comparison_manifest.json`
