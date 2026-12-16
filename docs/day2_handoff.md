# 第二天交接单 成员 A 至成员 B

交接日期：2026-12-16

成员 A 已从四张原始表重建并冻结清洗数据 v1。成员 B 的探索性分析、聚类和关联分析统一使用该文件，不再直接读取 `data/raw/yield_df.csv`。

## 冻结数据

- 文件：`data/processed/crop_yield_clean.csv`
- 行数：13,130
- 列数：7
- 主键：`area` + `crop` + `year`
- 国家数：101
- 作物数：10
- 年份：1990 至 2013
- 缺失单元格：0
- 重复主键：0
- SHA-256：`3ce7c35f144ee1edaeec71bfaeaded2d911b58fd08c5d3de903e92aa64d41d11`

## 文件用途

| 文件 | 用途 |
|---|---|
| `data/processed/crop_yield_clean.csv` | 唯一允许用于后续建模与可视化的分析数据 |
| `docs/data_dictionary.md` | 字段含义、单位、异常值和建模注意事项 |
| `reports/tables/data_quality.csv` | 缺失、连接漏斗、输出校验和异常值记录 |
| `reports/tables/feature_summary.csv` | 数值特征描述统计 |
| `reports/tables/temperature_aggregation_audit.csv` | 温度重复记录的聚合审计 |
| `evidence/clean_data_manifest.json` | 机器可读的哈希和验证结果 |

## 成员 B 请先复核

- [x] 读取 `data/processed/crop_yield_clean.csv`，确认为 13,130 行、7 列。
- [x] 确认主键 `area + crop + year` 无重复。
- [x] 确认缺失单元格为 0。
- [x] 确认读数与 `docs/data_dictionary.md` 的字段名、单位说明一致。
- [x] 在读取层统一把物理列 `area` 映射为 `docs/requirements.md` 的逻辑字段 `country`，不要在各脚本重复改名。
- [x] 如需核对温度均值，可查看 `temperature_aggregation_audit.csv`。

成员 B 已于 2026-12-16 独立复核以上各项：冻结文件哈希与交接记录一致，单产、降雨、农药和气温均逐值回到原始来源重算；`area -> country` 映射集中在 `src/data_access.py`。机器可读检查见 `reports/tables/eda_review_checks.csv`（45 项记录，39 PASS、4 INFO、2 WARNING、0 FAIL）。

复核新增一项需同步给成员 A 的数据事实：数据跨度为 1990–2013，但实际只有 23 个不同年份，**2003 年完全缺失**。原因是原始 `rainfall.csv` 没有 2003 年记录，发布者 `yield_df.csv` 和冻结表也都没有 2003 年；这不是清洗脚本误删。数据字典的年份范围无需改变，但后续时间序列、切分说明和报告必须明确“23 个有记录年份，2003 缺口”，不要插值伪造该年。该问题已记录在 `docs/eda_notes.md` 与共享设计日志中。

## 成员 B 第二日产出

- 使用清洗数据 v1 完成不超过五张核心探索性图表。
- 每张图说明数据口径和一句结论。
- 输出三条主要发现和两条数据限制。
- 完成 `docs/eda_notes.md`。
- 复核 `docs/design_log.md` 中对第一天接口确认项的回应，第 3 天标签、切分或模型接口如有接口问题在设计日志中集中记录。

## 不要做的事

- 不要修改 `data/raw/`。
- 不要直接复制或覆盖 `data/processed/crop_yield_clean.csv`。
- 不要把 `yield_df.csv` 的 28,242 行直接用于训练，因为同一国家、作物和年份被温度记录重复展开。
- 不要删除单产、降雨或农药的高值点；这些值已标记但保留。
- 如发现数据问题，请写入 `docs/design_log.md` 并联系成员 A，不要各自生成不同清洗版本。
