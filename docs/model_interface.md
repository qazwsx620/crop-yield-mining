# 主模型预测接口说明

- 日期：2026-12-19
- 负责人：成员 A
- 模型版本：`main_model_v1`

本接口供成员 B 的单页应用和测试脚本调用。它加载冻结预处理+ExtraTrees 流水线，执行输入校验、支持范围判断、外推提示和冻结阈值分类。

## 1. 文件

- 接口模块：`src/model_interface.py`
- 命令行示例：`predict_demo.py`
- 自动化测试：`tests/test_model_interface.py`
- 模型：`models/main_model_v1.joblib`
- 元数据：`models/model_metadata_v1.json`
- 输入模式：`models/feature_schema_v1.json`
- 调优配置：`configs/tuned_model_config_v1.json`

## 2. Python 调用

在项目根目录或 `src/app.py` 中：

```python
from model_interface import predict_low_yield, predict_or_error

record = {
    "country": "Eritrea",
    "crop": "Maize",
    "year": 2009,
    "rainfall_mm_per_year": 383.0,
    "pesticides_tonnes": 27.63,
    "avg_temp": 25.3,
}

result = predict_low_yield(record)
```

`predict_low_yield` 遇到非法输入时抛出 `PredictionInputError`，异常含 `code`、`field` 和 `message`。`predict_or_error(record)` 始终返回可 JSON 序列化的字典：合法时包含预测，非法时返回 `status="rejected"` 和 `error`。

应用界面推荐使用 `predict_or_error`，避免异常处理遗漏；后端测试可捕获 `PredictionInputError` 并检查错误码。

## 3. 输入字段

| 字段 | 类型 | 约束 |
|---|---|---|
| `country` | 字符串 | 必须属于训练+验证期支持的 100 个国家 |
| `crop` | 字符串 | 必须属于支持 10 种作物，保留原始名称如 `Rice, paddy` |
| `year` | 整数 | 只能是 1990—2002 或 2004—2011 的 21 个有记录年份；2003 不在支持集 |
| `rainfall_mm_per_year` | 有限数值 | 非负；训练支持 51—3,240，超出则返回外推警告 |
| `pesticides_tonnes` | 有限数值 | 非负；训练支持 0.04—345,026，超出则返回外推警告 |
| `avg_temp` | 有限数值 | 训练支持 1.3—30.32；单位未核实；超出则返回外推警告 |

完整支持国家、作物、年份和各数值范围以 `models/model_metadata_v1.json` 为准。`Sudan` 只在测试期出现，不在支持国家中，必须拒绝。

## 4. 输出字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `model_version` | 字符串 | 固定为 `main_model_v1` |
| `status` | 字符串 | `supported`、`extrapolation_warning` 或 `rejected` |
| `low_yield_probability` | 浮点数 | 类别 1 的模型风险分数，范围 0—1 |
| `probability_calibrated` | 布尔值 | 当前固定为 `false` |
| `decision_threshold` | 浮点数 | 固定为 `0.68` |
| `predicted_low_yield` | 布尔值 | `low_yield_probability >= 0.68` |
| `prediction` | 字符串 | `low_yield_risk` 或 `not_identified_as_low_yield_risk` |
| `warnings` | 列表 | 每个超出训练数值范围的外推提示 |
| `input` | 字典 | 规范化后的输入 |
| `explanation` | 字符串 | 非因果、非田间诊断的固定说明 |

`predict_or_error` 拒绝非法输入时返回：

```json
{
  "status": "rejected",
  "error": {
    "code": "UNSUPPORTED_COUNTRY",
    "field": "country",
    "message": "Sudan is not supported by main_model_v1..."
  }
}
```

## 5. 错误码与警告码

| 代码 | 触发条件 |
|---|---|
| `INVALID_RECORD` | 输入不是 JSON 对象或字典 |
| `MISSING_FIELD` | 缺少六个必填字段之一 |
| `INVALID_TYPE` | 字符串/整数/数值类型错误 |
| `NON_FINITE_VALUE` | NaN 或无穷大 |
| `NEGATIVE_VALUE_NOT_ALLOWED` | 降雨或农药为负 |
| `UNSUPPORTED_COUNTRY` | 国家不在 100 国支持清单 |
| `UNSUPPORTED_CROP` | 作物不在 10 种支持清单 |
| `YEAR_OUT_OF_SUPPORT` | 年份不是冻结支持的 21 个有记录年份 |
| `EXTRAPOLATION_WARNING` | 合法有限数值超出训练数值范围，仍返回预测但要求界面提示 |

## 6. 三个内置示例

运行：

```bash
python predict_demo.py
```

当前冻结模型输出：

| 示例 | 输入摘要 | 结果 |
|---|---|---|
| 正常支持记录 | Eritrea / Maize / 2009 / 383 / 27.63 / 25.3 | 概率 `0.9960`，预测低产风险为真，无警告 |
| 极端有限外推 | Brazil / Cassava / 2011 / 5000 / 500000 / 35 | 概率 `0.0351`，预测为假，返回降雨、农药、气温三条外推警告 |
| 非法未知国家 | Sudan / Maize / 2010 | 被拒绝，错误码 `UNSUPPORTED_COUNTRY` |

也可传入自定义 JSON：

```bash
python predict_demo.py --input-json '{"country":"India","crop":"Rice, paddy","year":2010,"rainfall_mm_per_year":1083,"pesticides_tonnes":40093.69,"avg_temp":26.58}'
```

## 7. 自动化测试

```bash
python tests/test_model_interface.py
```

测试覆盖：正常支持记录、极端外推、未知国家、超支持年份、缺失的 2003 年、负降雨和缺字段，共 7 项。

## 8. 界面要求

成员 B 集成时应：

- 使用元数据生成国家、作物和年份选项，不提供 `Sudan`、2003 或 2012 年以后年份。
- 显示“低产风险分数（未校准）”、模型版本和阈值 0.68。
- 当 `warnings` 非空时逐条显示外推提示。
- 当 `status=="rejected"` 时显示错误原因，不展示概率或正常/低产结论。
- 始终显示“历史数据统计风险、非因果、非田间处方”的声明。
- 不自行调整阈值、不绕过接口直接调用模型、不改写类别编码或预处理。
