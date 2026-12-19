# 证据文件说明

所有证据均用于证明数据集资格和原始数据完整性，核验日期为 2026-12-15。

- `kaggle_dataset_page.png`：未修改的 Kaggle 数据集页面截图。
- `kaggle_qualification_evidence.png`：页面截图与资格核验信息合并图。
- `kaggle_public_metadata.json`：Kaggle 公共元数据接口的完整返回。
- `kaggle_qualification_metadata.json`：奖牌、更新时间、版本、许可等字段摘录。
- `raw_data_manifest.json`：原始压缩包和 CSV 的哈希、行列、缺失和重复检查。
- `clean_data_manifest.json`：清洗数据 v1 的输出哈希、连接漏斗、规则和验证结果。
- `modeling_manifest.json`：第三天标签、时间切分、模型参数、基线选择和无泄漏检查。
- `tuning_manifest.json`：第四天候选搜索、阈值冻结、最终模型、重要性与分组稳健性清单。
- `weka_comparison_manifest.json`：Weka 版本、校验和、ARFF、命令、日志与分类对照清单。

重新生成元数据和原始文件清单：

```bash
python src/00_capture_kaggle_evidence.py
python src/00_validate_raw_data.py
python src/00_build_qualification_evidence.py
```

