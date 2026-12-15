# 项目设计日志

本日志由成员 A 和成员 B 共同维护。每天至少记录一次，写明实际完成内容、真实问题或失败尝试、决策依据和下一步。最终报告中的设计日志以本文件为基础整理，不能事后编造。

## 日志规则

- 原始数据只读，所有清洗输出写入 `data/processed/`。
- 会阻塞对方的工作应在当天中午前提供初版，收工前给冻结版。
- 涉及标签、切分、接口和指标口径的修改必须写明日期和原因。
- 报告、PPT 和系统只引用冻结结果，不混用不同版本数字。

## 2026-12-15 第 1 天

### 已完成

| 成员 | 完成内容 | 输出 |
|---|---|---|
| 成员 A | 建立项目目录骨架 | `configs/`、`data/`、`docs/`、`evidence/`、`models/`、`reports/`、`src/`、`tests/` 等 |
| 成员 A | 固定下载 Version 7 原始压缩包并解压 | `data/raw/` |
| 成员 A | 捕获未修改 Kaggle 页面截图 | `evidence/kaggle_dataset_page.png` |
| 成员 A | 通过 Kaggle 元数据补充精确更新时间、奖牌和版本 | `evidence/kaggle_qualification_metadata.json` |
| 成员 A | 计算原始文件 SHA-256 并校验行列、缺失和重复 | `evidence/raw_data_manifest.json` |
| 成员 A | 编写数据集来源、资格和许可说明 | `docs/data_source.md` |
| 成员 A | 起草三个研究问题供成员 B 确认 | `docs/research_questions.md` |
| 成员 A | 生成资格证据合并图和第一天交接单 | `evidence/kaggle_qualification_evidence.png`、`docs/day1_handoff.md` |

### 真实问题与处理

| 问题 | 观察 | 处理 | 结果 |
|---|---|---|---|
| Kaggle 页面在普通命令行截屏中未加载 | 页面依赖前端动态渲染，直接命令没有生成截图 | 使用当前环境自带的 Playwright 调用 Microsoft Edge 打开真实页面并等待渲染 | 成功获得包含标题、奖牌图标、Version 7 和许可的页面截图 |
| 页面只显示“Updated 7 months ago” | 页面相对时间不足以精确到日期 | 查询 Kaggle 公共元数据与数据集详情接口交叉核验 | 确认最近更新为 2026-05-18T12:15:37.357Z，奖牌为 Gold |
| `yield_df.csv` 行数与唯一键数量差异明显 | 共 28,242 行，但仅 13,130 个唯一“国家—作物—年份”组合 | 保存清单并把温度重复问题列为第二日优先核查项 | 第二日回到原始文件追踪连接和聚合，不直接任意删除行 |
| `temp.csv` 存在大量重复和缺失 | 71,311 行中有 6,958 条完全重复行、2,547 个缺失单元格 | 先保留原始快照，不在第一天清洗 | 第二日写脚本确认重复结构后再聚合 |
| 页面显示 Expected update frequency 为 Never | 页面同时显示 2026-05-18 实际更新记录 | 资格判断使用实际 `lastUpdated` 和版本记录，不使用更新频率标签 | 当前版本仍在近一年内，资格有效 |

### 当日决策

1. 全组固定使用 Version 7，任何后续结果必须能够追溯到该原始快照。
2. `data/raw/` 中的压缩包和 CSV 不直接编辑。
3. 三个研究问题、低产标签、时间切分和输出路径属于待成员 B 确认项；确认前不开始模型训练。
4. 第二日清洗必须从原始文件开始，不能把 `yield_df.csv` 当作无需检查的最终数据。
5. 资格证明同时保留原页面截图和元数据验证记录，避免只凭相对更新时间判断。

### 待成员 B 完成

- 确认或修改 `docs/research_questions.md` 中的问题与方案。
- 提交需求分析、项目流程、功能模块图和不少于 12 条参考文献清单。
- 在设计日志中补充成员 B 第一天的实际记录。
- 回复 `docs/day1_handoff.md` 中的确认清单。

### 第 2 天准备

- 成员 A 从 `yield.csv`、`rainfall.csv`、`pesticides.csv`、`temp.csv` 追踪清洗过程。
- 重点处理温度文件在同国家、同年份的多条记录，并验证清洗后是否得到 13,130 条唯一记录。
- 输出 `src/01_clean_data.py`、`data/processed/crop_yield_clean.csv`、`docs/data_dictionary.md` 和 `reports/tables/data_quality.csv`。

