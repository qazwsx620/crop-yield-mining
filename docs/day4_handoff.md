# 第四天交接单 成员 A 至成员 B

交接日期：2026-12-18

成员 A 已完成分类模型验证集调参、阈值冻结、最终重训、测试集评估、解释与稳健性检查。成员 B 可在第五天系统集成中加载主模型或基于冻结产物实现预测接口。

## 冻结主模型

- 模型版本：`main_model_v1`
- 模型文件：`models/main_model_v1.joblib`
- 模型类型：ExtraTreesClassifier
- 树数量：500
- 最小叶节点样本数：2
- 最大特征数：`sqrt`
- 类别权重：`balanced`
- 随机种子：42
- 决策阈值：0.68
- 模型文件 SHA-256：`92a23b54c57bac28e4f0c4b0d92217f717d6f48dfdddfb6a4ce08c6aba39953f`

模型文件同时保存预处理流水线和分类器，B 不应在界面中重写编码、标准化或 `log1p` 逻辑。

## 配置与接口文件

- `configs/tuned_model_config_v1.json`
- `models/model_metadata_v1.json`
- `models/feature_schema_v1.json`
- `reports/tables/final_model_metrics.csv`
- `reports/tables/final_model_test_predictions.csv`
- `docs/model_card.md`
- `evidence/tuning_manifest.json`

## 验证集与测试集结果

| 阶段 | Macro-F1 | ROC-AUC | 低产召回率 | 低产精确率 |
|---|---:|---:|---:|---:|
| 训练集拟合、验证集选择 | 0.909 | 0.970 | 0.876 | 0.828 |
| 训练+验证重训、测试集最终评估 | 0.919 | 0.966 | 0.839 | 0.897 |

测试集没有参与模型或阈值选择。概率尚未校准，界面显示概率时建议写成“低产风险分数”或同时注明“未校准概率”。

## B 在第五天集成时必须落实

1. 输入字段固定为 `country`、`crop`、`year`、`rainfall_mm_per_year`、`pesticides_tonnes`、`avg_temp`。
2. 只允许训练+验证期支持的 100 个国家和 10 种作物；`Sudan` 不在支持范围，必须给出“不支持该国家”，不能伪造概率。
3. 支持年份范围为 1990—2011；传入更晚年份应提示超出模型支持范围，不冒充可靠历史预测。
4. 数值输入必须为有限数值；负降雨、负农药或非数值应拒绝。
5. 分类阈值固定为 0.68，不在应用内自行调整。
6. 调用示例：

```python
import joblib
import pandas as pd

pipeline = joblib.load("models/main_model_v1.joblib")
X = pd.DataFrame([
    {
        "country": "India",
        "crop": "Rice, paddy",
        "year": 2010,
        "rainfall_mm_per_year": 1083,
        "pesticides_tonnes": 2172.2,
        "avg_temp": 20.62,
    }
])
probability = float(pipeline.predict_proba(X)[:, 1][0])
predicted = probability >= 0.68
```

7. 如输入值超出训练支持范围但为有限数，应保留结果并显示外推提示；国家或字段不支持时不得返回正常预测。
8. 界面提示必须说明：这是历史数据驱动的统计风险，不是因果关系，也不是田间处方或农户个体决策。

## 需要 B 注意的限制

- 模型主要依赖 `country` 和 `crop`；气候/投入变量的增量贡献有限。
- 按国家 5 折分组 OOF 的 ROC-AUC 只有 0.770、Macro-F1 约 0.470，固定阈值对未见国家召回很低。
- 因此系统只对训练期已支持国家开放预测，不把模型外推到新国家。
- 2003 年缺失，不插值；平均气温单位仍未确认。

## 请成员 B 回报

- [ ] 能否按要求加载 `main_model_v1.joblib` 并获得与测试预测一致的分数。
- [ ] 正常、极端、非法输入测试中，未知国家与超年份是否被正确提示或拒绝。
- [ ] 界面是否显示阈值 0.68、模型版本、未校准提示和非因果声明。
- [ ] 风险提示是否与聚类簇和规则结果正确整合。
