# 第三天交接单 成员 A 至成员 B

交接日期：2026-12-17

成员 A 已冻结低产标签、按年切分和分类基线预处理。成员 B 第三天开展国家画像聚类和关联规则准备时，应只使用 `split=train` 的记录拟合画像、标准化参数、离散阈值、事务和规则；验证集、测试集只能用于后续稳定性检查，不参与拟合。

## 冻结的建模标签

- 文件：`data/processed/modeling_labels_v1.csv`
- 行数：13,130
- 连接键：`area + crop + year`
- 字段：`area`、`crop`、`year`、`yield_hg_per_ha`、`threshold_hg_per_ha`、`split`、`low_yield_risk`
- 标签：每种作物训练集单产第 25 百分位；满足 `yield_hg_per_ha <= threshold_hg_per_ha` 时为 1
- 训练集：1990—2008，10,193 行，18 个有记录年份
- 验证集：2009—2011，1,752 行
- 测试集：2012—2013，1,185 行
- 2003 年仍然缺失，不插值

该文件与冻结清洗表 `crop_yield_clean.csv` 无损连接。清洗表用物理列 `area`，需求文档中的逻辑字段 `country` 仍由 `src/data_access.py` 集中映射。

## 分类基线

- 配置：`configs/project_config.json`
- 阈值表：`reports/tables/low_yield_thresholds_v1.csv`
- 指标表：`reports/tables/classification_metrics.csv`
- 验证与测试预测：`reports/tables/classification_predictions_v1.csv`
- 说明文档：`docs/classification_baseline.md`
- 校验清单：`evidence/modeling_manifest.json`

当前首选基线为随机森林，依据验证集 Macro-F1 选择；测试集没有参与选择。它仍是未调优基线，不是第五天交给系统的最终模型。

## 对成员 B 直接有用的结果

1. 聚类和规则的训练边界为 `year <= 2008`、`split == "train"`；不要使用 2009 年以后的数据拟合。
2. 正例率从训练集 25.19% 降到验证集 17.92%、测试集 18.31%，说明按训练阈值定义的低产风险存在时间分布变化。
3. `Sudan` 在测试期才出现，共 14 条；分类的 OneHotEncoder 对未知国家采用忽略策略。聚类和系统下拉选项也应注意国家支持范围。
4. `pesticides_tonnes` 分布右偏，分类预处理使用 `log1p`；聚类与规则可参考，但具体变换参数仍必须在训练期确定。
5. 平均气温单位仍未确认，标签和界面只写“平均气温”。

## 成员 B 请确认

- [x] 读取 `modeling_labels_v1.csv`，确认 13,130 行和三个切分人数。
- [x] 确认第三天聚类和规则拟合只使用 `split=train`。
- [x] 如使用 `low_yield_risk` 作为规则目标，直接按 `area + crop + year` 连接，不重新计算阈值。
- [x] 如需调整标签、切分或规则中的目标定义，先在 `docs/design_log.md` 记录原因和影响。

成员 B 已于 2026-12-17 完成回执：标签表 13,130 行、0 缺失、0 重复键；训练/验证/测试分别为 10,193/1,752/1,185 行，标签由冻结阈值全部复现。国家画像、标准化、K=2–6 比较、最终 K-Means 与 PCA 只拟合 `split=train`，共 100 个训练期可见国家；`low_yield_risk` 仅在簇形成后作解释，没有进入聚类特征或重算阈值。验证、测试年份只做事后稳定性投影，Sudan 未分配簇。详细结果见 `docs/clustering_notes.md`、`reports/tables/cluster_assignments.csv` 和 `evidence/cluster_manifest.json`。
