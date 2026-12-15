# 全球主要作物产量模式挖掘与低产风险决策支持系统

本项目是两人小组的数据挖掘应用开发项目，使用 Kaggle 数据集 `patelris/crop-yield-prediction-dataset`。目标是把气候、农业投入和作物产量数据组织成可复现的分析流水线，并通过低产风险分类、国家画像聚类、关联规则和应用系统形成可解释的稳产决策支持结果。

当前状态：**成员 A 与成员 B 的第 1 天任务已完成**。原始数据、资格证据、来源说明、研究问题确认、需求与接口约定、功能模块与数据流图、参考文献和共享设计日志均已建立。下一步由 A 在清洗冻结时确认共享表的物理列名、温度单位和预测入口。

## 当前进度

- [x] 按 Version 7 下载原始数据并解压 5 个 CSV 文件
- [x] 保存 Kaggle 页面截图和资格核验记录
- [x] 记录数据来源、版本、更新时间、许可和奖牌
- [x] 计算原始文件和压缩包的 SHA-256
- [x] 核验 `yield_df.csv` 为 28,242 条、101 个国家、10 种作物
- [x] 建立项目目录和共享设计日志
- [x] 与成员 B 确认三个研究问题、标签、时间切分、目录命名和下一步交接
- [x] 成员 B 完成需求分析、功能模块与数据流图、参考文献清单和第 1 天设计日志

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

## 第一日核心文件

- 数据来源说明：`docs/data_source.md`
- 三个待确认研究问题：`docs/research_questions.md`
- 共享设计日志：`docs/design_log.md`
- 第一日交接单：`docs/day1_handoff.md`
- 已确认的研究问题：`docs/research_questions.md`
- 成员 B 需求与接口约定：`docs/requirements.md`
- 功能模块与数据流图：`docs/architecture.png`
- 参考文献与资料来源：`docs/references.md`
- 未修改 Kaggle 页面截图：`evidence/kaggle_dataset_page.png`
- 资格核验合并图：`evidence/kaggle_qualification_evidence.png`
- 自动核验结果：`evidence/kaggle_qualification_metadata.json`
- 原始文件哈希和结构：`evidence/raw_data_manifest.json`

## 复现第一日检查

项目使用 Python 3.10 及以上版本。第一日脚本只依赖 Python 标准库，生成合并证据图还需要 Pillow。

```bash
python src/00_capture_kaggle_evidence.py
python src/00_validate_raw_data.py
python src/00_build_qualification_evidence.py
```

`evidence/kaggle_dataset_page.png` 是通过浏览器捕获的 Kaggle 原页面截图。`kaggle_qualification_evidence.png` 保留该截图并在下方附加 API 元数据和本地 CSV 校验结果，便于报告直接引用。

## 数据口径

`data/raw/` 保持原始状态，不在原文件上修改。后续清洗结果统一写入 `data/processed/crop_yield_clean.csv`。目前确认的关键质量问题是 `yield_df.csv` 有 28,242 行，但只有 13,130 个唯一“国家—作物—年份”键；第二天应基于原始文件确认重复来源并形成可复现的清洗脚本。

## 下一日目标

第二天由成员 A 完成清洗脚本、清洗后数据、数据字典和数据质量表，并确认 `docs/requirements.md` 第 5 节的物理字段与预测接口。成员 B 先独立复核冻结数据，再使用同一数据口径完成核心探索性分析，不得各自修改原始数据。

