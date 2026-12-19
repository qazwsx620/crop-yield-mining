"""Exercise normal, extreme and illegal requests through the integrated app logic."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from application_logic import evaluate_record, make_record  # noqa: E402
from model_interface import predict_or_error  # noqa: E402


TABLE_PATH = PROJECT_ROOT / "reports" / "tables" / "system_tests.csv"
SUMMARY_PATH = PROJECT_ROOT / "evidence" / "system_test_summary.json"

NORMAL = make_record(
    country="Eritrea",
    crop="Maize",
    year=2009,
    rainfall_mm_per_year=383.0,
    pesticides_tonnes=27.63,
    avg_temp=25.3,
)
INDIA = make_record(
    country="India",
    crop="Rice, paddy",
    year=2010,
    rainfall_mm_per_year=1083.0,
    pesticides_tonnes=40093.69,
    avg_temp=26.58,
)
EXTREME = make_record(
    country="Brazil",
    crop="Cassava",
    year=2011,
    rainfall_mm_per_year=5000.0,
    pesticides_tonnes=500000.0,
    avg_temp=35.0,
)

CASES = [
    {
        "test_id": "N01",
        "group": "normal",
        "description": "A 内置正常记录：Eritrea / Maize / 2009，应返回支持范围内预测、C3群体和低产方向规则",
        "record": NORMAL,
        "expected_status": "supported",
        "expected_code": "",
        "expected_cluster": 3,
        "expected_rule_ids": ["R09"],
        "expected_warning_fields": [],
    },
    {
        "test_id": "N02",
        "group": "normal",
        "description": "另一正常支持记录：India / Rice, paddy / 2010，应得到有限分数、C1群体且无警告",
        "record": INDIA,
        "expected_status": "supported",
        "expected_code": "",
        "expected_cluster": 1,
        "expected_rule_ids": None,
        "expected_warning_fields": [],
    },
    {
        "test_id": "E01",
        "group": "extreme",
        "description": "A 内置极端有限值：Brazil / Cassava / 2011，三个数值均超训练支持范围，应返回三条外推警告而非拒绝",
        "record": EXTREME,
        "expected_status": "extrapolation_warning",
        "expected_code": "",
        "expected_cluster": 1,
        "expected_rule_ids": ["R13"],
        "expected_warning_fields": ["avg_temp", "pesticides_tonnes", "rainfall_mm_per_year"],
    },
    {
        "test_id": "E02",
        "group": "extreme",
        "description": "单变量高端外推：Eritrea 的降雨改为4000 mm/year，应只返回降雨外推警告并保留有限分数",
        "record": {**NORMAL, "rainfall_mm_per_year": 4000.0},
        "expected_status": "extrapolation_warning",
        "expected_code": "",
        "expected_cluster": 3,
        "expected_rule_ids": None,
        "expected_warning_fields": ["rainfall_mm_per_year"],
    },
    {
        "test_id": "I01",
        "group": "illegal",
        "description": "A 内置非法国家：Sudan 不在训练+验证支持范围，应拒绝且不展示概率或群体",
        "record": {**NORMAL, "country": "Sudan"},
        "expected_status": "rejected",
        "expected_code": "UNSUPPORTED_COUNTRY",
    },
    {
        "test_id": "I02",
        "group": "illegal",
        "description": "超出模型支持年份：2012，应拒绝",
        "record": {**NORMAL, "year": 2012},
        "expected_status": "rejected",
        "expected_code": "YEAR_OUT_OF_SUPPORT",
    },
    {
        "test_id": "I03",
        "group": "illegal",
        "description": "缺失日历年份：2003，不得插值或预测，应拒绝",
        "record": {**NORMAL, "year": 2003},
        "expected_status": "rejected",
        "expected_code": "YEAR_OUT_OF_SUPPORT",
    },
    {
        "test_id": "I04",
        "group": "illegal",
        "description": "非法负降雨 -1，应拒绝",
        "record": {**NORMAL, "rainfall_mm_per_year": -1.0},
        "expected_status": "rejected",
        "expected_code": "NEGATIVE_VALUE_NOT_ALLOWED",
    },
    {
        "test_id": "I05",
        "group": "illegal",
        "description": "非法负农药 -0.01，应拒绝",
        "record": {**NORMAL, "pesticides_tonnes": -0.01},
        "expected_status": "rejected",
        "expected_code": "NEGATIVE_VALUE_NOT_ALLOWED",
    },
    {
        "test_id": "I06",
        "group": "illegal",
        "description": "非数值平均气温字符串，应返回 INVALID_TYPE",
        "record": {**NORMAL, "avg_temp": "not-a-number"},
        "expected_status": "rejected",
        "expected_code": "INVALID_TYPE",
    },
    {
        "test_id": "I07",
        "group": "illegal",
        "description": "缺少 avg_temp 必填字段，应返回 MISSING_FIELD",
        "record": {key: value for key, value in NORMAL.items() if key != "avg_temp"},
        "expected_status": "rejected",
        "expected_code": "MISSING_FIELD",
    },
    {
        "test_id": "I08",
        "group": "illegal",
        "description": "平均气温为 NaN 非有限数值，应返回 NON_FINITE_VALUE",
        "record": {**NORMAL, "avg_temp": float("nan")},
        "expected_status": "rejected",
        "expected_code": "NON_FINITE_VALUE",
    },
]


def main() -> None:
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        record = case["record"]
        result = evaluate_record(record)
        direct_payload = predict_or_error(record)
        prediction = result["prediction"]
        actual_status = result["status"]
        error_code = result["error"]["code"] if result["error"] else ""
        warning_fields = sorted(
            warning["field"] for warning in prediction.get("warnings", [])
        )
        aligned_ids = [rule["rule_id"] for rule in result["aligned_rules"]]
        checks = [
            actual_status == case["expected_status"],
            error_code == case["expected_code"],
            prediction == direct_payload,
            result["non_causal_statement"].startswith("本页面展示历史数据驱动"),
        ]
        if case["expected_status"] == "rejected":
            checks.extend(
                [
                    "low_yield_probability" not in prediction,
                    result["cluster"] is None,
                    result["aligned_rules"] == [],
                ]
            )
        else:
            probability = float(prediction["low_yield_probability"])
            checks.extend(
                [
                    math.isfinite(probability) and 0.0 <= probability <= 1.0,
                    prediction["predicted_low_yield"] == (probability >= 0.68),
                    prediction["decision_threshold"] == 0.68,
                    prediction["probability_calibrated"] is False,
                    result["cluster"]["cluster_id"] == case["expected_cluster"],
                    warning_fields == case["expected_warning_fields"],
                ]
            )
            if case["expected_rule_ids"] is not None:
                checks.append(aligned_ids == case["expected_rule_ids"])
        passed = all(checks)
        rows.append(
            {
                "test_id": case["test_id"],
                "group": case["group"],
                "description": case["description"],
                "expected_status": case["expected_status"],
                "actual_status": actual_status,
                "expected_error_code": case["expected_code"],
                "actual_error_code": error_code,
                "low_yield_probability": prediction.get("low_yield_probability"),
                "decision_threshold": prediction.get("decision_threshold"),
                "predicted_low_yield": prediction.get("predicted_low_yield"),
                "probability_calibrated": prediction.get("probability_calibrated"),
                "cluster_id": result["cluster"]["cluster_id"] if result["cluster"] else None,
                "cluster_name": result["cluster"]["cluster_name"] if result["cluster"] else None,
                "aligned_rule_ids": ";".join(aligned_ids),
                "opposite_rule_ids": ";".join(
                    rule["rule_id"] for rule in result["opposite_direction_rules"]
                ),
                "warning_fields": ";".join(warning_fields),
                "risk_tip_count": len(result["risk_tips"]),
                "interface_payload_equal": prediction == direct_payload,
                "non_causal_statement_present": result["non_causal_statement"].startswith("本页面展示历史数据驱动"),
                "passed": passed,
                "input_json": json.dumps(record, ensure_ascii=False, allow_nan=True),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_PATH, index=False, encoding="utf-8")
    summary = {
        "total": len(table),
        "passed": int(table.passed.sum()),
        "failed": int((~table.passed).sum()),
        "by_group": table.groupby("group").agg(total=("test_id", "size"), passed=("passed", "sum")).to_dict(orient="index"),
        "all_interface_payloads_equal": bool(table.interface_payload_equal.all()),
        "all_non_causal_statements_present": bool(table.non_causal_statement_present.all()),
        "normal_probability_examples": table.loc[table.group.eq("normal"), ["test_id", "low_yield_probability", "predicted_low_yield"]].to_dict(orient="records"),
        "extreme_probability_examples": table.loc[table.group.eq("extreme"), ["test_id", "low_yield_probability", "predicted_low_yield"]].to_dict(orient="records"),
        "output": "reports/tables/system_tests.csv",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not table.passed.all():
        raise SystemExit("One or more system tests failed.")


if __name__ == "__main__":
    main()
