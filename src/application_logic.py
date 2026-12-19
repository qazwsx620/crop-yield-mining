"""Pure integration logic for the day-5 crop-yield decision-support app.

Streamlit rendering lives in app.py. Keeping validation, country-cluster
lookup, rule matching and risk-tip composition here makes them directly
testable without browser automation.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from model_interface import predict_or_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata_v1.json"
SCHEMA_PATH = PROJECT_ROOT / "models" / "feature_schema_v1.json"
CLUSTER_ASSIGNMENTS_PATH = PROJECT_ROOT / "reports" / "tables" / "cluster_assignments.csv"
CLUSTER_PROFILE_PATH = PROJECT_ROOT / "reports" / "tables" / "cluster_profile.csv"
RULES_PATH = PROJECT_ROOT / "reports" / "tables" / "association_rules.csv"
THRESHOLDS_PATH = PROJECT_ROOT / "reports" / "tables" / "association_thresholds.csv"

APP_VERSION = "app_v1"
NON_CAUSAL_STATEMENT = (
    "本页面展示历史数据驱动的统计风险与共现模式，不是因果关系、田间诊断、"
    "农事处方、信贷保险依据或对单个农户的自动决策。"
)


@lru_cache(maxsize=1)
def load_metadata() -> dict[str, Any]:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_cluster_lookup() -> dict[str, dict[str, Any]]:
    assignments = pd.read_csv(CLUSTER_ASSIGNMENTS_PATH)
    profiles = pd.read_csv(CLUSTER_PROFILE_PATH)
    merged = assignments.merge(
        profiles[
            [
                "cluster_id",
                "application_meaning",
                "training_low_yield_risk_rate_pct",
            ]
        ],
        on="cluster_id",
        how="left",
        validate="many_to_one",
    )
    lookup: dict[str, dict[str, Any]] = {}
    for row in merged.itertuples(index=False):
        lookup[str(row.country)] = {
            "country": str(row.country),
            "cluster_id": int(row.cluster_id),
            "cluster_name": str(row.cluster_name),
            "application_meaning": str(row.application_meaning),
            "cluster_training_low_yield_rate_pct": float(
                row.training_low_yield_risk_rate_pct
            ),
            "training_records": int(row.training_records),
            "country_years": int(row.country_years),
        }
    return lookup


@lru_cache(maxsize=1)
def load_rule_assets() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rules_frame = pd.read_csv(RULES_PATH)
    rules = []
    for row in rules_frame.itertuples(index=False):
        rules.append(
            {
                "rank": int(row.rank),
                "rule_id": str(row.rule_id),
                "antecedent_items": str(row.antecedent_items),
                "consequent_item": str(row.consequent_item),
                "outcome": str(row.outcome),
                "rule_text": str(row.rule_text),
                "short_rule": str(row.short_rule),
                "support": float(row.support),
                "confidence": float(row.confidence),
                "lift": float(row.lift),
                "support_count": int(row.support_count),
            }
        )
    thresholds_frame = pd.read_csv(THRESHOLDS_PATH)
    thresholds = []
    for row in thresholds_frame.itertuples(index=False):
        thresholds.append(
            {
                "variable": str(row.variable),
                "item_prefix": str(row.item_prefix),
                "field_name": str(row.field_name),
                "unit": str(row.unit),
                "lower_threshold": float(row.lower_threshold),
                "upper_threshold": float(row.upper_threshold),
            }
        )
    return rules, thresholds


def get_supported_options() -> dict[str, list[Any]]:
    metadata = load_metadata()
    return {
        "countries": list(metadata["supported_countries"]),
        "crops": list(metadata["supported_crops"]),
        "years": list(metadata["training_period"]["supported_years"]),
    }


def make_record(
    *,
    country: Any,
    crop: Any,
    year: Any,
    rainfall_mm_per_year: Any,
    pesticides_tonnes: Any,
    avg_temp: Any,
) -> dict[str, Any]:
    """Assemble the six-field request without silently coercing invalid values."""
    return {
        "country": country,
        "crop": crop,
        "year": year,
        "rainfall_mm_per_year": rainfall_mm_per_year,
        "pesticides_tonnes": pesticides_tonnes,
        "avg_temp": avg_temp,
    }


def environment_items(
    normalized_record: dict[str, Any],
    thresholds: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Map raw environmental inputs to frozen rule items using train-only cuts."""
    if thresholds is None:
        _, thresholds = load_rule_assets()
    items: list[str] = []
    for threshold in thresholds:
        value = float(normalized_record[threshold["variable"]])
        if value <= threshold["lower_threshold"]:
            level = "LOW"
        elif value > threshold["upper_threshold"]:
            level = "HIGH"
        else:
            level = "MID"
        items.append(f"{threshold['item_prefix']}_{level}")
    return items


def match_rules(
    normalized_record: dict[str, Any],
    rules: list[dict[str, Any]] | None = None,
    thresholds: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return all retained rules whose full environmental antecedent matches."""
    if rules is None or thresholds is None:
        loaded_rules, loaded_thresholds = load_rule_assets()
        rules = loaded_rules if rules is None else rules
        thresholds = loaded_thresholds if thresholds is None else thresholds
    active_items = set(environment_items(normalized_record, thresholds))
    matched = []
    for rule in rules:
        antecedent = set(rule["antecedent_items"].split("+"))
        if antecedent.issubset(active_items):
            matched.append({**rule, "matched_antecedent_items": sorted(antecedent)})
    matched.sort(key=lambda r: r["rank"])
    return {"active_environment_items": sorted(active_items), "matched_rules": matched}


def build_risk_tips(
    *,
    prediction: dict[str, Any],
    cluster: dict[str, Any],
    aligned_rules: list[dict[str, Any]],
) -> list[str]:
    """Compose data-grounded UI tips without causal or prescriptive claims."""
    probability = float(prediction["low_yield_probability"])
    threshold = float(prediction["decision_threshold"])
    if prediction["predicted_low_yield"]:
        model_tip = (
            f"模型风险分数 {probability:.1%} 达到冻结阈值 {threshold:.2f}，"
            "因此被识别为低产风险相对较高；这是模型排序结果，不是确定会发生低产。"
        )
    else:
        model_tip = (
            f"模型风险分数 {probability:.1%} 低于冻结阈值 {threshold:.2f}，"
            "因此未被识别为低产风险；这不等于高产保证或零风险。"
        )
    tips = [
        model_tip,
        (
            f"国家群体：{cluster['country']} 属于 C{cluster['cluster_id']} "
            f"“{cluster['cluster_name']}”。{cluster['application_meaning']}"
        ),
    ]
    if aligned_rules:
        strongest = aligned_rules[0]
        tips.append(
            f"条件共现：当前环境条件匹配 {len(aligned_rules)} 条与模型方向一致的规则，"
            f"其中优先级最高的是 {strongest['rule_id']}（提升度 {strongest['lift']:.3f}）。"
            "规则只表示训练记录中的共同出现，不能据此推断改变投入或气温会改变结果。"
        )
    else:
        tips.append(
            "条件共现：当前环境条件未匹配到与模型判断方向一致的已保留规则；"
            "系统不会强行推荐一条规则。"
        )
    if prediction["status"] == "extrapolation_warning":
        tips.append(
            f"数值范围：存在 {len(prediction['warnings'])} 项外推警告。"
            "风险分数仍为冻结模型对合法有限数的输出，但超出训练支持范围，只能作敏感性示意。"
        )
    return tips


def evaluate_record(
    record: Any,
    *,
    predictor: Callable[[Any], dict[str, Any]] = predict_or_error,
) -> dict[str, Any]:
    """Evaluate one request end-to-end: model -> cluster -> rules -> risk tips."""
    prediction = predictor(record)
    if prediction.get("status") == "rejected":
        return {
            "app_version": APP_VERSION,
            "status": "rejected",
            "prediction": prediction,
            "error": prediction["error"],
            "cluster": None,
            "active_environment_items": [],
            "matched_rules": [],
            "aligned_rules": [],
            "opposite_direction_rules": [],
            "risk_tips": ["输入已被拒绝，未生成风险分数、国家群体或规则提示。"],
            "non_causal_statement": NON_CAUSAL_STATEMENT,
        }

    normalized = prediction["input"]
    country = normalized["country"]
    cluster = load_cluster_lookup().get(country)
    if cluster is None:
        return {
            "app_version": APP_VERSION,
            "status": "rejected",
            "prediction": {"status": "rejected"},
            "error": {
                "code": "CLUSTER_LOOKUP_MISSING",
                "field": "country",
                "message": f"No frozen cluster affiliation is available for {country}.",
            },
            "cluster": None,
            "active_environment_items": [],
            "matched_rules": [],
            "aligned_rules": [],
            "opposite_direction_rules": [],
            "risk_tips": ["国家群体资产缺少该支持国家，系统未生成不完整的综合结果。"],
            "non_causal_statement": NON_CAUSAL_STATEMENT,
        }

    rule_match = match_rules(normalized)
    expected_item = "Y_LOW" if prediction["predicted_low_yield"] else "Y_HIGH"
    aligned = [
        rule
        for rule in rule_match["matched_rules"]
        if rule["consequent_item"] == expected_item
    ]
    opposite = [
        rule
        for rule in rule_match["matched_rules"]
        if rule["consequent_item"] != expected_item
    ]
    return {
        "app_version": APP_VERSION,
        "status": prediction["status"],
        "prediction": prediction,
        "error": None,
        "cluster": cluster,
        "active_environment_items": rule_match["active_environment_items"],
        "matched_rules": rule_match["matched_rules"],
        "aligned_rules": aligned,
        "opposite_direction_rules": opposite,
        "risk_tips": build_risk_tips(
            prediction=prediction, cluster=cluster, aligned_rules=aligned
        ),
        "non_causal_statement": NON_CAUSAL_STATEMENT,
    }
