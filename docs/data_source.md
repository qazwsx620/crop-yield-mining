# 数据来源与资格核验

核验日期：2026-12-15（Asia/Shanghai）

本文件记录项目数据集的来源、版本、许可、资格条件和原始文件检查结果，作为后续数据清洗与报告的来源依据。

## 数据集身份

| 项目 | 核验结果 |
|---|---|
| 数据集名称 | Crop Yield Prediction Dataset |
| Kaggle 路径 | `patelris/crop-yield-prediction-dataset` |
| 页面地址 | https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset |
| 创建者 | Rishi Patel |
| 当前版本 | Version 7 |
| 最近更新时间 | 2026-05-18T12:15:37.357Z |
| Kaggle 奖牌 | Gold |
| 许可 | World Bank Dataset Terms of Use |
| 页面标注来源 | FAO 与 World Bank |
| 原始快照下载 | `data/raw/crop-yield-prediction-dataset-v7.zip` |
| 原始数据包 SHA-256 | `cd9360e68cb884a6d98a884c78ded0d98f34f949d2fd14c1c1f5aa2cbddceee0` |

## 作业资格检查

| 要求 | 核验证据 | 结论 |
|---|---|---|
| 使用 Kaggle 真实数据集 | 数据集为公开 Kaggle Dataset，且给出 FAO 与 World Bank 来源 | 通过 |
| 近一年更新过 | 当前版本更新时间为 2026-05-18；距 2026-12-15 在一年内 | 通过 |
| 获得金、银或铜奖牌 | Kaggle 页面可见奖牌图标；元数据 `medalUrl` 为 Gold | 通过 |
| 数据不少于 10,000 条 | `yield_df.csv` 实测 28,242 条 | 通过 |
| 适合三个方向之一 | 数值型结构化数据，属于方向一 | 通过 |

资格核验图见 `evidence/kaggle_qualification_evidence.png`，原页面截图见 `evidence/kaggle_dataset_page.png`。

## 原始文件清单

| 文件 | 行数 | 列数 | 大小 | 缺失单元格 | 完全重复行 | SHA-256 前 12 位 |
|---|---:|---:|---:|---:|---:|---|
| `yield.csv` | 56,717 | 12 | 4,042,934 B | 0 | 0 | `ddd4855e82cc` |
| `yield_df.csv` | 28,242 | 8 | 1,565,376 B | 0 | 0 | `3d47d3fdc359` |
| `pesticides.csv` | 4,349 | 7 | 447,677 B | 0 | 0 | `913fa4d98285` |
| `rainfall.csv` | 6,727 | 3 | 136,712 B | 774个空值加6个字面量`..` | 0 | `684df19bb1bd` |
| `temp.csv` | 71,311 | 3 | 1,421,414 B | 2,547 | 6,958 | `0635487775a8` |

完整文件哈希、列名和统计信息见 `evidence/raw_data_manifest.json`。

## 数据内容与单位

`yield_df.csv` 包含以下字段：

- 空表头列（用 pandas 读取时显示为 `Unnamed: 0`）：原始行索引，不应作为建模特征。
- `Area`：国家或地区。
- `Item`：作物种类。
- `Year`：年份。
- `hg/ha_yield`：单位面积产量，原始单位为 hg/ha。
- `average_rain_fall_mm_per_year`：年平均降雨量，单位为 mm。
- `pesticides_tonnes`：农药使用总量，单位为 tonnes。
- `avg_temp`：平均气温，数据卡未给出单位说明，后续报告不得未经核实自行标注。

当前核验结果：101 个国家或地区、10 种作物、年份范围为 1990 至 2013。

## 第一日发现的数据质量问题

`yield_df.csv` 虽然没有完全重复行，但只有 13,130 个唯一“国家—作物—年份”组合，意味着有 15,112 行属于同一组合的多次出现。原始温度文件 `temp.csv` 在同一国家、同一年存在多条平均气温记录，这很可能来自直接连接温度表。第二天应回到 `yield.csv`、`rainfall.csv`、`pesticides.csv` 和 `temp.csv` 追踪连接过程，在不查看测试集结果的前提下确定温度聚合规则，并形成可复现脚本。

`rainfall.csv` 中 pandas 初次读取时有 774 个空值，数值转换后还发现 6 个字面量 `..`，因此共有 780 个无法使用的降水值；`temp.csv` 存在 2,547 个缺失单元格。这些行不参与需要对应变量的内连接，第二天的数据质量表记录具体排除数量。

## 许可与使用边界

Kaggle 页面标注许可为 **World Bank Dataset Terms of Use**。项目仅用于课程学习与分析，不重新发布原始数据作为自有数据。引用和报告应同时写明 Kaggle 页面及 FAO、World Bank 来源，并保留原始快照和版本号。

## 建议引用

Patel, R. (2026). *Crop Yield Prediction Dataset* (Version 7) [Data set]. Kaggle. https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset

数据卡声明 pesticides 与 yield 来自 FAO，rainfall 与 average temperature 来自 World Bank。

## 证据文件

- `evidence/kaggle_dataset_page.png`：Kaggle 页面原始截图。
- `evidence/kaggle_qualification_evidence.png`：页面截图与自动核验记录合并图。
- `evidence/kaggle_public_metadata.json`：Kaggle 公共元数据接口返回。
- `evidence/kaggle_qualification_metadata.json`：项目所需字段摘录和资格判断。
- `evidence/raw_data_manifest.json`：原始压缩包与 CSV 的哈希、行列和缺失检查。

