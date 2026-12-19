# 第五天交接单 成员 A 至成员 B

交接日期：2026-12-19

成员 A 已完成 Weka 分类对照、稳定预测接口、预测示例和接口测试。成员 B 可直接在 Streamlit 原型中调用 `src/model_interface.py`，不需要自行加载模型或重写预处理。

## 已完成

- ARFF 同口径导出：`data/weka/classification_v1/crop_yield_*.arff`
- Weka 3.8.6 随机森林与 J48 验证/测试对照：`reports/tables/weka_comparison.csv`
- Weka 逐实例预测：`reports/tables/weka_predictions.csv`
- Weka 对照图：`reports/figures/weka_model_comparison.png`
- Weka 对照说明：`docs/weka_comparison.md`
- 预测接口：`src/model_interface.py`
- 三例演示：`predict_demo.py`
- 接口说明：`docs/model_interface.md`
- 接口自动化测试：`tests/test_model_interface.py`，7 项全部通过
- Weka 清单：`evidence/weka_comparison_manifest.json`

## Weka 对照摘要

- 验证集：Python ExtraTrees Macro-F1 0.909、AUC 0.970；Weka RandomForest 0.904、0.972；Weka J48 0.896、0.952。
- 测试集：Python ExtraTrees Macro-F1 0.919、AUC 0.966；Weka RandomForest 0.908、0.970；Weka J48 0.903、0.934。
- 两种森林结果接近，互为交叉验证；J48 较弱。主模型仍为第四天按验证集 Macro-F1 冻结的 Python ExtraTrees，不因测试结果替换。

## B 接入模型只需

```python
from model_interface import predict_or_error

result = predict_or_error(user_input)
```

如果 `result["status"] == "rejected"`，展示 `result["error"]`，不要显示预测；否则展示 `low_yield_probability`、`predicted_low_yield`、`decision_threshold`、`warnings`、`probability_calibrated=False` 和非因果声明。

## 界面必须限制

- 国家仅提供 `model_metadata_v1.json` 中的 100 个支持国家，不含 `Sudan`。
- 作物仅提供 10 种支持作物。
- 年份仅提供 1990—2002、2004—2011；不含 2003、2012 及以后。
- 数值输入用 `predict_or_error` 检查；极端但合法有限数显示外推警告，负降雨/负农药/非数值明确拒绝。

## 请成员 B 完成后回报

- [ ] Streamlit 应用能正常导入并调用 `predict_or_error`。
- [ ] 三个内置示例与 `predict_demo.py` 结果一致。
- [ ] 未知国家、非法年份、缺失字段或负值不会导致页面崩溃。
- [ ] 极端数值显示外推提示而非静默当作正常支持范围。
- [ ] 界面显示模型版本、阈值 0.68、未校准概率和非因果声明。
- [ ] 完成正常、极端、非法三组系统测试并写入测试表与截图。
