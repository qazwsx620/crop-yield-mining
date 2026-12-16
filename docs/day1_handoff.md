# 第一天交接单 成员 A 至成员 B

交接日期：2026-12-15

成员 A 已完成第一日的目录、数据、证据和说明文件。请成员 B 复核下列事项，并在 `docs/design_log.md` 中记录确认结果或修改意见。

## 成员 A 已完成

| 项目 | 结果 | 位置 |
|---|---|---|
| 下载 Version 7 原始数据 | 压缩包和 5 个原始 CSV 已保存 | `data/raw/` |
| 保存页面截图 | 可见数据集名称、奖牌图标、Version 7 和许可 | `evidence/kaggle_dataset_page.png` |
| 保存资格核验图 | 补充具体更新时间、行数、国家和许可 | `evidence/kaggle_qualification_evidence.png` |
| 记录元数据 | Gold、2026-05-18、Version 7、28,242 条 | `evidence/kaggle_qualification_metadata.json` |
| 校验原始文件 | 记录哈希、行列、缺失和重复 | `evidence/raw_data_manifest.json` |
| 编写来源说明 | 资格、文件、质量问题和引用均记录 | `docs/data_source.md` |
| 建立项目日志 | 第一日完成项、问题和决策已记录 | `docs/design_log.md` |

## 需要成员 B 确认

- [x] 三个研究问题是否同意，见 `docs/research_questions.md`。
- [x] 是否同意低产风险暂时只用训练集内每种作物的第 25 百分位定义。
- [x] 是否同意时间切分草案：训练至 2008 年、验证 2009 至 2011 年、测试 2012 至 2013 年。
- [x] 是否同意原始数据只读，统一清洗输出为 `data/processed/crop_yield_clean.csv`。
- [x] 是否同意项目目录结构、文件命名和表图目录规则。
- [x] 是否同意每天收工前更新共享设计日志。

成员 B 已于 2026-12-15 逐项确认上述六项。聚类口径补充为：画像变量、标准化参数和最终簇中心只用训练期记录估计，验证期和测试期仅做稳定性检查；最终样本数以 A 的冻结清洗结果为准，不预先写死为 13,130。详细回执见 `docs/design_log.md`。

## 成员 B 第一日需要回传

- 对上述问题的“确认”或具体修改意见。
- 需求分析材料位置 `docs/requirements.md`。
- 项目流程和功能模块图位置 `docs/architecture.png`。
- 不少于 12 条参考文献清单位置 `docs/references.md`。
- 在 `docs/design_log.md` 中补充自己的第一天记录。

## 当前风险

`yield_df.csv` 有 28,242 行，但唯一“国家—作物—年份”键只有 13,130 个。第二天应先确认温度文件的重复记录和聚合方法。任何人不得直接删除重复行或随意选择某一条温度记录。

成员 B 不需要修改 `data/raw/`。如需验证数据，请读取同一原始文件；后续探索性分析应使用成员 A 第二日冻结的清洗数据 v1。

