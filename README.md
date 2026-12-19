# 全球主要作物产量模式挖掘与低产风险决策支持系统

本项目是两人小组的数据挖掘应用开发项目，使用 Kaggle 数据集 `patelris/crop-yield-prediction-dataset`。目标是把气候、农业投入和作物产量数据组织成可复现的分析流水线，并通过低产风险分类、国家画像聚类、关联规则和应用系统形成可解释的稳产决策支持结果。

当前状态：**成员 A 与成员 B 的第 4 天任务均已完成，成员 A 的第 5 天 Weka 对照和预测接口已完成**。Weka 3.8.6 随机森林/J48 已与 Python 主模型对照；可复用预测接口和三例演示已通过 7 项自动化测试。成员 B 可据此完成第五天单页系统和后续系统测试。

## 当前进度

- [x] 按 Version 7 下载原始数据并解压 5 个 CSV 文件
- [x] 保存 Kaggle 页面截图和资格核验记录
- [x] 记录数据来源、版本、更新时间、许可和奖牌
- [x] 计算原始文件和压缩包的 SHA-256
- [x] 核验 `yield_df.csv` 为 28,242 条、101 个国家、10 种作物
- [x] 建立项目目录和共享设计日志
- [x] 与成员 B 确认三个研究问题、低产标签、时间切分、目录命名和下一步交接
- [x] 成员 B 完成需求分析、功能模块与数据流图、19 条参考文献和第 1 天设计日志
- [x] 从四张原始表重建并冻结清洗数据 v1
- [x] 将温度按国家—年份取非缺失记录算术平均
- [x] 识别并处理降雨中的 6 个 `..` 无效值
- [x] 验证清洗数据为 13,130 条唯一记录、0 缺失、0 重复键
- [x] 生成数据质量表、描述统计、温度聚合审计和数据字典
- [x] 成员 B 独立复核冻结表：45 项检查，39 PASS、4 INFO、2 WARNING、0 FAIL
- [x] 在共享读取层统一把物理列 `area` 映射为逻辑字段 `country`
- [x] 成员 B 完成五张核心 EDA 图、六张支撑表、三条主要发现和两条数据限制
- [x] 发现并记录 2003 年因原始降雨表无记录而完全缺失，图表不插值
- [x] 只用训练期为 10 种作物冻结第 25 百分位低产阈值
- [x] 冻结训练集 10,193 行、验证集 1,752 行、测试集 1,185 行
- [x] 建立只在训练集拟合的分类预处理流水线，排除单产和阈值特征
- [x] 跑通逻辑回归与随机森林基线，验证 Macro-F1 分别为 0.716、0.849
- [x] 记录测试集基线、未见国家、类别分布漂移和全部无泄漏检查
- [x] 成员 B 确认标签与三切分：13,130 行、0 缺失、0 重复，三类为 10,193/1,752/1,185 行
- [x] 只用训练期 100 个可见国家构造四维画像并拟合标准化、K-Means 与 PCA
- [x] K=2–6 比较：K=4 轮廓系数最高 0.3387，同时为 Inertia 肘部，国家数 21/12/33/34
- [x] 输出四类名称、关键特征、PCA 解释与事后稳定性；Sudan 未分配簇
- [x] 用验证集比较 41 个分类候选配置，选择 ExtraTrees 并冻结阈值 0.68
- [x] 训练+验证重训后完成测试集一次性评估：Macro-F1 0.919、ROC-AUC 0.966
- [x] 完成置换重要性、树不纯度重要性、特征组消融和阈值曲线
- [x] 完成训练期按国家 5 折分组稳健性检查，识别模型不能外推到未知国家
- [x] 保存主模型、元数据、特征模式、模型比较表、模型卡和第四天交接单
- [x] 成员 B 只用训练期 10,193 条记录离散降雨、农药、平均气温与低产/高产结果
- [x] Apriori 最小支持度 0.03 得到 92 个频繁项集；41 条候选经正提升、去冗余和排序保留 15 条
- [x] 最终规则低产 7 条、高产 8 条，逐条记录支持度、置信度、提升度、杠杆率和确信度
- [x] 完成规则图、阈值表、候选审计、关联规则说明与校验清单，不把关联写成因果
- [x] 导出 4 个冻结 ARFF 文件，保持与 Python 相同的六项特征和训练/验证/测试边界
- [x] 用 Weka 3.8.6 完成 RandomForest、J48 的验证集与测试集对照
- [x] 完成可复用预测接口、支持范围/外推/非法输入校验和三例 CLI 演示
- [x] 通过 7 项模型接口自动化测试，形成 Weka 清单和第五天交接单

## 项目结构

```text
crop_yield_project/
├─ configs/                  配置文件和固定切分参数
├─ data/
│  ├─ raw/                   原始压缩包与原始 CSV，只读不改
│  ├─ processed/             清洗后的分析数据
│  └─ weka/                  Weka 使用的 ARFF 和事务文件
├─ demo_backup/              演示截图或录屏备份
├─ docs/                     来源说明、研究问题、设计日志和交接单
├─ evidence/                 页面截图、元数据和校验清单
├─ models/                   最佳模型与特征模式
├─ reports/
│  ├─ figures/               图表
│  ├─ screenshots/           应用截图
│  └─ tables/                指标表、规则表和测试表
├─ src/                      数据处理和分析脚本
├─ submission/               最终提交包
├─ tests/                    系统和模型测试
└─ README.md
```

## 核心文件

- 数据来源说明：`docs/data_source.md`
- 已确认的三个研究问题：`docs/research_questions.md`
- 成员 B 需求与接口约定：`docs/requirements.md`
- 功能模块与数据流图：`docs/architecture.png`
- 参考文献与资料来源：`docs/references.md`
- 共享设计日志：`docs/design_log.md`
- 第一日交接单：`docs/day1_handoff.md`
- 未修改 Kaggle 页面截图：`evidence/kaggle_dataset_page.png`
- 资格核验合并图：`evidence/kaggle_qualification_evidence.png`
- 自动核验结果：`evidence/kaggle_qualification_metadata.json`
- 原始文件哈希和结构：`evidence/raw_data_manifest.json`
- 清洗后数据：`data/processed/crop_yield_clean.csv`
- 清洗脚本：`src/01_clean_data.py`
- 数据字典：`docs/data_dictionary.md`
- 数据质量表：`reports/tables/data_quality.csv`
- 描述统计：`reports/tables/feature_summary.csv`
- 温度聚合审计：`reports/tables/temperature_aggregation_audit.csv`
- 清洗数据清单：`evidence/clean_data_manifest.json`
- 第二日交接单：`docs/day2_handoff.md`
- 独立复核脚本：`src/02_review_clean_data.py`
- 成员 B 集中读取层：`src/data_access.py`
- EDA 主脚本：`src/03_eda.py`
- EDA 口径、发现与限制：`docs/eda_notes.md`
- 五张核心 EDA 图：`reports/figures/eda_crop_distribution.png`、`eda_year_trend.png`、`eda_country_differences.png`、`eda_climate_relationships.png`、`eda_quality_summary.png`
- 复核证据：`reports/tables/eda_review_checks.csv`、`evidence/eda_review_summary.json`
- EDA 运行摘要：`evidence/eda_run_summary.json`
- 分类配置：`configs/project_config.json`
- 冻结标签与切分：`data/processed/modeling_labels_v1.csv`
- 分作物低产阈值：`reports/tables/low_yield_thresholds_v1.csv`
- 分类脚本：`src/04_classification.py`
- 分类基线指标：`reports/tables/classification_metrics.csv`
- 分类切分汇总：`reports/tables/classification_split_summary.csv`
- 分类验证/测试预测：`reports/tables/classification_predictions_v1.csv`
- 分类基线说明：`docs/classification_baseline.md`
- 第三天交接单：`docs/day3_handoff.md`
- 建模校验清单：`evidence/modeling_manifest.json`
- 国家聚类脚本：`src/05_clustering.py`
- 聚类方法、画像、PCA 与限制：`docs/clustering_notes.md`
- 逐国聚类分配：`reports/tables/cluster_assignments.csv`
- 国家群体画像：`reports/tables/cluster_profile.csv`
- K 比较：`reports/tables/cluster_k_selection.csv`
- PCA 载荷：`reports/tables/cluster_pca_loadings.csv`
- 事后稳定性：`reports/tables/cluster_stability.csv`
- 聚类图表：`reports/figures/cluster_k_selection.png`、`cluster_pca.png`、`cluster_profiles.png`
- 聚类清单：`evidence/cluster_manifest.json`
- 调优配置：`configs/tuned_model_config_v1.json`
- 主模型：`models/main_model_v1.joblib`
- 模型元数据：`models/model_metadata_v1.json`
- 模型输入模式：`models/feature_schema_v1.json`
- 调优脚本：`src/06_tuning_classification.py`
- 41 个候选比较：`reports/tables/model_comparison.csv`
- 最终模型指标：`reports/tables/final_model_metrics.csv`
- 验证集阈值曲线：`reports/tables/threshold_curve_main_candidate.csv`
- 置换重要性：`reports/tables/feature_importance_validation.csv`
- 特征消融：`reports/tables/feature_ablation_validation.csv`
- 按国家分组稳健性：`reports/tables/country_group_robustness.csv`
- 模型图：`reports/figures/model_threshold_tuning.png`、`model_validation_comparison.png`、`model_roc_curves.png`、`model_confusion_matrix.png`、`model_feature_importance.png`、`model_ablation.png`、`model_country_robustness.png`
- 模型卡：`docs/model_card.md`
- 第四天交接单：`docs/day4_handoff.md`
- 调优校验清单：`evidence/tuning_manifest.json`
- 关联规则脚本：`src/07_association_rules.py`
- 关联规则说明：`docs/association_rules_notes.md`
- 最终 15 条规则：`reports/tables/association_rules.csv`
- 候选规则与冗余审计：`reports/tables/association_candidates.csv`
- 频繁项集：`reports/tables/association_frequent_itemsets.csv`
- 环境变量离散阈值：`reports/tables/association_thresholds.csv`
- 作物低产/高产阈值：`reports/tables/association_yield_thresholds.csv`
- 规则图：`reports/figures/rules_lift.png`、`rules_support_confidence.png`
- 关联规则校验清单：`evidence/association_manifest.json`
- Weka 分类脚本：`src/08_weka_classification.py`
- Weka ARFF：`data/weka/classification_v1/crop_yield_train.arff`、`crop_yield_validation.arff`、`crop_yield_test.arff`、`crop_yield_train_validation.arff`
- Weka 原始日志：`data/weka/classification_v1/logs/`
- Python/Weka 分类对比：`reports/tables/weka_comparison.csv`
- Weka 逐实例预测：`reports/tables/weka_predictions.csv`
- 工具对比图：`reports/figures/weka_model_comparison.png`
- Weka 对照说明：`docs/weka_comparison.md`
- Weka 清单：`evidence/weka_comparison_manifest.json`
- 预测接口：`src/model_interface.py`
- 三例演示：`predict_demo.py`
- 接口说明：`docs/model_interface.md`
- 接口测试：`tests/test_model_interface.py`
- 第五天交接单：`docs/day5_handoff.md`

## 复现数据准备

项目使用 Python 3.10 及以上版本。第一日脚本只依赖 Python 标准库；生成合并证据图需要 Pillow；数据清洗需要 pandas 和 numpy；分类与调优需要 scikit-learn、SciPy、joblib 和 matplotlib。

```bash
python -m pip install -r requirements.txt
python src/00_capture_kaggle_evidence.py
python src/00_validate_raw_data.py
python src/00_build_qualification_evidence.py
python src/01_clean_data.py
python src/04_classification.py
python src/05_clustering.py
python src/06_tuning_classification.py
python src/07_association_rules.py
python src/08_weka_classification.py --weka-jar "C:/path/to/weka.jar"
python predict_demo.py
python tests/test_model_interface.py
```

`evidence/kaggle_dataset_page.png` 是通过浏览器捕获的 Kaggle 原页面截图。`kaggle_qualification_evidence.png` 保留该截图并在下方附加 API 元数据和本地 CSV 校验结果，便于报告直接引用。

Weka 对照需要 Java 21 和官方 Weka 3.8.6。`weka.jar` 不提交进项目仓库，运行时通过 `--weka-jar` 或环境变量 `WEKA_JAR` 指定；所用版本、SHA-1/SHA-256、命令和日志已写入 `evidence/weka_comparison_manifest.json`。

## 数据口径

`data/raw/` 保持原始状态，不在原文件上修改。清洗数据 v1 位于 `data/processed/crop_yield_clean.csv`，粒度为一行对应一个“国家—作物—年份”组合。

清洗结果：13,130 条、101 个国家、10 种作物、1990 至 2013 年，缺失单元格为 0，主键重复为 0。SHA-256 为 `3ce7c35f144ee1edaeec71bfaeaded2d911b58fd08c5d3de903e92aa64d41d11`。

发布者的 `yield_df.csv` 有 28,242 行，但只有 13,130 个唯一国家—作物—年份键。差异来自同一国家—年份的多条温度记录；本项目的 v1 按有效温度取平均，再与单产、降雨和农药数据合并，逐值复核后与发布者数据聚合结果一致。

## 下一日目标

第六天成员 B 完成单页 Streamlit 应用集成、Weka 关联规则复核和正常/极端/非法输入测试，保存截图并回报接口一致性；成员 A 支持联调，核对系统输出与 `predict_demo.py`、模型元数据和测试记录一致。所有报告和系统继续只引用冻结结果；主模型只对训练期支持的 100 个国家和 21 个有记录年份开放，未知国家与不支持年份必须拒绝。

