"""Freeze labels/time splits and run leakage-safe classification baselines."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_access import read_clean_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "project_config.json"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "crop_yield_clean.csv"
LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "modeling_labels_v1.csv"
THRESHOLDS_PATH = (
    PROJECT_ROOT / "reports" / "tables" / "low_yield_thresholds_v1.csv"
)
SPLIT_SUMMARY_PATH = (
    PROJECT_ROOT / "reports" / "tables" / "classification_split_summary.csv"
)
METRICS_PATH = (
    PROJECT_ROOT / "reports" / "tables" / "classification_metrics.csv"
)
PREDICTIONS_PATH = (
    PROJECT_ROOT / "reports" / "tables" / "classification_predictions_v1.csv"
)
MANIFEST_PATH = PROJECT_ROOT / "evidence" / "modeling_manifest.json"

MODELING_VERSION = "modeling_v1"
GENERATED_ON = "2026-12-17"
SCRIPT_NAME = "src/04_classification.py"
SEED = 42
LABEL_QUANTILE = 0.25
LABEL_OPERATOR = "<="

TRAIN_END_YEAR = 2008
VALIDATION_YEAR_MIN = 2009
VALIDATION_YEAR_MAX = 2011
TEST_YEAR_MIN = 2012
TEST_YEAR_MAX = 2013

ID_COLUMNS = ["country", "crop", "year"]
FEATURE_COLUMNS = [
    "country",
    "crop",
    "year",
    "rainfall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]
CATEGORICAL_FEATURES = ["country", "crop"]
LOG_NUMERIC_FEATURES = ["pesticides_tonnes"]
STANDARD_NUMERIC_FEATURES = ["year", "rainfall_mm_per_year", "avg_temp"]
NUMERIC_FEATURES = LOG_NUMERIC_FEATURES + STANDARD_NUMERIC_FEATURES

MODEL_CONFIGS = {
    "logistic_regression": {
        "class": "LogisticRegression",
        "params": {
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 3000,
            "solver": "lbfgs",
            "random_state": SEED,
        },
    },
    "random_forest": {
        "class": "RandomForestClassifier",
        "params": {
            "class_weight": "balanced_subsample",
            "max_depth": None,
            "min_samples_leaf": 5,
            "n_estimators": 300,
            "n_jobs": 1,
            "random_state": SEED,
        },
    },
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assign_split(year):
    if year <= TRAIN_END_YEAR:
        return "train"
    if VALIDATION_YEAR_MIN <= year <= VALIDATION_YEAR_MAX:
        return "validation"
    if TEST_YEAR_MIN <= year <= TEST_YEAR_MAX:
        return "test"
    raise ValueError(f"Year {year} is outside the frozen split policy.")


def write_config():
    config = {
        "config_version": MODELING_VERSION,
        "seed": SEED,
        "clean_data_path": "data/processed/crop_yield_clean.csv",
        "labels_path": "data/processed/modeling_labels_v1.csv",
        "thresholds_path": "reports/tables/low_yield_thresholds_v1.csv",
        "id_columns": ID_COLUMNS,
        "features": FEATURE_COLUMNS,
        "excluded_columns": ["yield_hg_per_ha", "threshold_hg_per_ha"],
        "target": "low_yield_risk",
        "label": {
            "method": "per-crop training-set quantile",
            "quantile": LABEL_QUANTILE,
            "operator": LABEL_OPERATOR,
        },
        "split": {
            "train": {"max_year": TRAIN_END_YEAR},
            "validation": {
                "min_year": VALIDATION_YEAR_MIN,
                "max_year": VALIDATION_YEAR_MAX,
            },
            "test": {
                "min_year": TEST_YEAR_MIN,
                "max_year": TEST_YEAR_MAX,
            },
            "missing_calendar_years_are_not_imputed": [2003],
        },
        "preprocessing": {
            "categorical": {
                "columns": CATEGORICAL_FEATURES,
                "method": "OneHotEncoder(handle_unknown='ignore')",
            },
            "log_numeric": {
                "columns": LOG_NUMERIC_FEATURES,
                "method": "median imputer -> log1p -> StandardScaler",
            },
            "standard_numeric": {
                "columns": STANDARD_NUMERIC_FEATURES,
                "method": "median imputer -> StandardScaler",
            },
        },
        "models": MODEL_CONFIGS,
        "decision_threshold": 0.5,
        "model_selection": {
            "primary_metric": "validation_macro_f1",
            "tie_breaker": "validation_roc_auc",
            "test_used_for_selection": False,
        },
    }
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return config


def freeze_labels(clean):
    clean = clean.copy()
    clean["split"] = clean["year"].map(assign_split)

    train = clean[clean["split"] == "train"].copy()
    threshold = (
        train.groupby("crop")["yield_hg_per_ha"]
        .quantile(LABEL_QUANTILE)
        .rename("q25_yield_hg_per_ha")
    )
    train_rows = train.groupby("crop").size().rename("train_rows")
    positive_rows = (
        clean[clean["split"] == "train"]
        .merge(
            threshold.rename("threshold").reset_index(),
            on="crop",
            how="left",
        )
        .assign(
            low=lambda x: x["yield_hg_per_ha"] <= x["threshold"]
        )
        .groupby("crop")["low"]
        .sum()
        .astype("int64")
        .rename("train_positive_rows")
    )

    thresholds = (
        pd.concat([train_rows, positive_rows, threshold], axis=1)
        .reset_index()
        .rename(columns={"crop": "crop"})
        .sort_values("crop")
        .reset_index(drop=True)
    )
    thresholds["quantile"] = LABEL_QUANTILE
    thresholds["label_operator"] = LABEL_OPERATOR
    thresholds["threshold_rule"] = (
        "yield_hg_per_ha <= training-set per-crop q25"
    )
    thresholds["script_version"] = MODELING_VERSION
    thresholds["source_data_sha256"] = sha256_file(CLEAN_DATA_PATH)
    thresholds = thresholds[
        [
            "crop",
            "train_rows",
            "train_positive_rows",
            "q25_yield_hg_per_ha",
            "quantile",
            "label_operator",
            "threshold_rule",
            "script_version",
            "source_data_sha256",
        ]
    ]

    labels = clean[["country", "crop", "year", "yield_hg_per_ha"]].rename(
        columns={"country": "area"}
    )
    labels = labels.merge(
        thresholds[["crop", "q25_yield_hg_per_ha"]],
        on="crop",
        how="left",
        validate="many_to_one",
    )
    if labels["q25_yield_hg_per_ha"].isna().any():
        raise ValueError("At least one crop has no training threshold.")
    labels["low_yield_risk"] = (
        labels["yield_hg_per_ha"] <= labels["q25_yield_hg_per_ha"]
    ).astype("int64")
    labels = labels.rename(
        columns={"q25_yield_hg_per_ha": "threshold_hg_per_ha"}
    )
    labels["split"] = labels["year"].map(assign_split)
    labels = labels[
        [
            "area",
            "crop",
            "year",
            "yield_hg_per_ha",
            "threshold_hg_per_ha",
            "split",
            "low_yield_risk",
        ]
    ].sort_values(["area", "crop", "year"])
    labels = labels.reset_index(drop=True)

    if labels.duplicated(["area", "crop", "year"]).any():
        raise ValueError("Modeling labels contain duplicate keys.")
    if labels.isna().any().any():
        raise ValueError("Modeling labels contain missing values.")

    THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    thresholds.to_csv(THRESHOLDS_PATH, index=False, encoding="utf-8")
    labels.to_csv(LABELS_PATH, index=False, encoding="utf-8")

    summary_rows = []
    for split_name in ["train", "validation", "test"]:
        subset = labels[labels["split"] == split_name]
        positive = int(subset["low_yield_risk"].sum())
        summary_rows.append(
            {
                "split": split_name,
                "rows": len(subset),
                "positives": positive,
                "negatives": len(subset) - positive,
                "positive_rate": positive / len(subset),
                "year_min": int(subset["year"].min()),
                "year_max": int(subset["year"].max()),
                "recorded_years": int(subset["year"].nunique()),
                "countries": int(subset["area"].nunique()),
                "crops": int(subset["crop"].nunique()),
            }
        )
    split_summary = pd.DataFrame(summary_rows)
    split_summary.to_csv(SPLIT_SUMMARY_PATH, index=False, encoding="utf-8")
    return clean, labels, thresholds, split_summary


def build_preprocessor():
    categorical = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float64,
    )
    log_numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "log1p",
                FunctionTransformer(
                    np.log1p,
                    inverse_func=np.expm1,
                    validate=True,
                    feature_names_out="one-to-one",
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    standard_numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("log_numeric", log_numeric, LOG_NUMERIC_FEATURES),
            ("standard_numeric", standard_numeric, STANDARD_NUMERIC_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_model(name):
    config = MODEL_CONFIGS[name]
    params = dict(config["params"])
    if name == "logistic_regression":
        classifier = LogisticRegression(**params)
    elif name == "random_forest":
        classifier = RandomForestClassifier(**params)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def calculate_metrics(name, split_name, y_true, probability, prediction):
    tn, fp, fn, tp = confusion_matrix(
        y_true, prediction, labels=[0, 1]
    ).ravel()
    return {
        "model": name,
        "split": split_name,
        "decision_threshold": 0.5,
        "n_samples": int(len(y_true)),
        "actual_positives": int(np.sum(y_true)),
        "actual_positive_rate": float(np.mean(y_true)),
        "predicted_positives": int(np.sum(prediction)),
        "predicted_positive_rate": float(np.mean(prediction)),
        "accuracy": accuracy_score(y_true, prediction),
        "balanced_accuracy": balanced_accuracy_score(y_true, prediction),
        "precision_low_yield": precision_score(
            y_true, prediction, pos_label=1, zero_division=0
        ),
        "recall_low_yield": recall_score(
            y_true, prediction, pos_label=1, zero_division=0
        ),
        "f1_low_yield": f1_score(
            y_true, prediction, pos_label=1, zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, prediction, average="macro", zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probability),
        "average_precision": average_precision_score(y_true, probability),
        "brier_score": brier_score_loss(y_true, probability),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    write_config()
    clean = read_clean_data(logical_names=True)
    clean, labels, thresholds, split_summary = freeze_labels(clean)

    labels_logical = labels.rename(columns={"area": "country"})
    modeling = clean.drop(columns=["split"], errors="ignore").merge(
        labels_logical[
            ["country", "crop", "year", "split", "low_yield_risk"]
        ],
        on=ID_COLUMNS,
        how="inner",
        validate="one_to_one",
    )
    if len(modeling) != len(clean):
        raise ValueError("Clean data and modeling labels do not align losslessly.")

    split_frames = {
        split_name: modeling[modeling["split"] == split_name].copy()
        for split_name in ["train", "validation", "test"]
    }
    for split_name, frame in split_frames.items():
        if frame.empty:
            raise ValueError(f"Split {split_name} is empty.")
        if frame["low_yield_risk"].nunique() != 2:
            raise ValueError(f"Split {split_name} does not contain both classes.")

    train = split_frames["train"]
    unseen_training_categories = {}
    for split_name in ["validation", "test"]:
        frame = split_frames[split_name]
        unseen_countries = sorted(
            set(frame["country"]) - set(train["country"])
        )
        unseen_crops = sorted(set(frame["crop"]) - set(train["crop"]))
        unseen_mask = frame["country"].isin(unseen_countries) | frame[
            "crop"
        ].isin(unseen_crops)
        unseen_rows = int(unseen_mask.sum())
        unseen_training_categories[split_name] = {
            "country": unseen_countries,
            "crop": unseen_crops,
            "rows_affected": unseen_rows,
            "handling": "ignored by OneHotEncoder(handle_unknown='ignore')",
        }
    metrics_rows = []
    prediction_frames = []

    for model_name in MODEL_CONFIGS:
        pipeline = build_model(model_name)
        start = time.perf_counter()
        pipeline.fit(train[FEATURE_COLUMNS], train["low_yield_risk"])
        training_seconds = time.perf_counter() - start

        transformed_feature_count = len(
            pipeline.named_steps["preprocess"].get_feature_names_out()
        )
        for split_name in ["train", "validation", "test"]:
            frame = split_frames[split_name]
            start_predict = time.perf_counter()
            probability = pipeline.predict_proba(frame[FEATURE_COLUMNS])[:, 1]
            prediction = (probability >= 0.5).astype("int64")
            prediction_seconds = time.perf_counter() - start_predict

            row = calculate_metrics(
                model_name,
                split_name,
                frame["low_yield_risk"].to_numpy(),
                probability,
                prediction,
            )
            row["training_seconds"] = training_seconds
            row["prediction_seconds"] = prediction_seconds
            row["transformed_feature_count"] = transformed_feature_count
            metrics_rows.append(row)

            if split_name in {"validation", "test"}:
                prediction_frame = frame[ID_COLUMNS].copy()
                prediction_frame["split"] = split_name
                prediction_frame["model"] = model_name
                prediction_frame["actual_low_yield"] = frame[
                    "low_yield_risk"
                ].to_numpy()
                prediction_frame["low_yield_probability"] = probability
                prediction_frame["predicted_low_yield"] = prediction
                prediction_frames.append(prediction_frame)

    metrics = pd.DataFrame(metrics_rows)
    column_order = [
        "model",
        "split",
        "decision_threshold",
        "n_samples",
        "actual_positives",
        "actual_positive_rate",
        "predicted_positives",
        "predicted_positive_rate",
        "accuracy",
        "balanced_accuracy",
        "precision_low_yield",
        "recall_low_yield",
        "f1_low_yield",
        "macro_f1",
        "roc_auc",
        "average_precision",
        "brier_score",
        "tn",
        "fp",
        "fn",
        "tp",
        "training_seconds",
        "prediction_seconds",
        "transformed_feature_count",
    ]
    metrics = metrics[column_order]
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False, encoding="utf-8")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions = predictions.sort_values(
        ["model", "split", "country", "crop", "year"]
    ).reset_index(drop=True)
    predictions.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8")

    validation_metrics = metrics[metrics["split"] == "validation"].copy()
    validation_metrics = validation_metrics.sort_values(
        ["macro_f1", "roc_auc"], ascending=[False, False]
    )
    preferred_model = validation_metrics.iloc[0]["model"]

    train_keys = set(
        map(tuple, train[ID_COLUMNS].to_numpy())
    )
    validation_keys = set(
        map(tuple, split_frames["validation"][ID_COLUMNS].to_numpy())
    )
    test_keys = set(map(tuple, split_frames["test"][ID_COLUMNS].to_numpy()))
    missing_calendar_years = [
        year
        for year in range(
            int(modeling["year"].min()), int(modeling["year"].max()) + 1
        )
        if year not in set(modeling["year"].unique())
    ]

    leakage_checks = {
        "feature_list_excludes_yield": "yield_hg_per_ha"
        not in FEATURE_COLUMNS,
        "train_max_year_le_2008": bool(
            train["year"].max() <= TRAIN_END_YEAR
        ),
        "validation_only_2009_2011": bool(
            set(split_frames["validation"]["year"]).issubset(
                {2009, 2010, 2011}
            )
        ),
        "test_only_2012_2013": bool(
            set(split_frames["test"]["year"]).issubset({2012, 2013})
        ),
        "split_key_sets_disjoint": not (
            train_keys & validation_keys
            or train_keys & test_keys
            or validation_keys & test_keys
        ),
        "every_row_assigned_exactly_once": (
            len(train_keys) + len(validation_keys) + len(test_keys)
            == len(modeling)
        ),
        "all_splits_have_both_classes": bool(
            all(
                frame["low_yield_risk"].nunique() == 2
                for frame in split_frames.values()
            )
        ),
        "no_missing_feature_values": bool(
            not clean[FEATURE_COLUMNS].isna().any().any()
        ),
        "no_missing_target_values": bool(
            not modeling["low_yield_risk"].isna().any()
        ),
        "missing_calendar_years_not_imputed": 2003
        in missing_calendar_years,
    }
    if not all(leakage_checks.values()):
        raise ValueError(f"Leakage/integrity checks failed: {leakage_checks}")

    class_balance = {}
    for row in split_summary.itertuples(index=False):
        class_balance[row.split] = {
            "rows": int(row.rows),
            "positives": int(row.positives),
            "positive_rate": float(row.positive_rate),
        }

    manifest = {
        "frozen_version": MODELING_VERSION,
        "generated_on": GENERATED_ON,
        "script": SCRIPT_NAME,
        "seed": SEED,
        "source_data": "data/processed/crop_yield_clean.csv",
        "source_data_sha256": sha256_file(CLEAN_DATA_PATH),
        "derived_files": {
            "config": "configs/project_config.json",
            "labels": "data/processed/modeling_labels_v1.csv",
            "labels_sha256": sha256_file(LABELS_PATH),
            "thresholds": "reports/tables/low_yield_thresholds_v1.csv",
            "thresholds_sha256": sha256_file(THRESHOLDS_PATH),
            "metrics": "reports/tables/classification_metrics.csv",
            "predictions": "reports/tables/classification_predictions_v1.csv",
            "split_summary": (
                "reports/tables/classification_split_summary.csv"
            ),
        },
        "label": {
            "name": "low_yield_risk",
            "quantile": LABEL_QUANTILE,
            "operator": LABEL_OPERATOR,
            "estimated_from": "training records only",
            "thresholds": {
                row.crop: float(row.q25_yield_hg_per_ha)
                for row in thresholds.itertuples(index=False)
            },
        },
        "split": {
            "train": "year <= 2008",
            "validation": "2009 <= year <= 2011",
            "test": "2012 <= year <= 2013",
            "recorded_years": int(modeling["year"].nunique()),
            "missing_calendar_years": missing_calendar_years,
        },
        "class_balance": class_balance,
        "features": FEATURE_COLUMNS,
        "excluded_from_model_features": [
            "yield_hg_per_ha",
            "threshold_hg_per_ha",
        ],
        "preprocessing": {
            "categorical_columns": CATEGORICAL_FEATURES,
            "log_numeric_columns": LOG_NUMERIC_FEATURES,
            "standard_numeric_columns": STANDARD_NUMERIC_FEATURES,
            "fit_scope": "training split only inside sklearn Pipeline",
            "unseen_training_categories": unseen_training_categories,
        },
        "models": MODEL_CONFIGS,
        "decision_threshold": 0.5,
        "preferred_baseline": {
            "model": preferred_model,
            "selection_metric": "validation_macro_f1",
            "selection_metric_value": float(
                validation_metrics.iloc[0]["macro_f1"]
            ),
            "test_used_for_selection": False,
        },
        "leakage_and_integrity_checks": leakage_checks,
        "notes": [
            "All learned preprocessing is fitted only on the training split.",
            "Test metrics are initial baseline evidence, not a final tuned model.",
            "The absent calendar year 2003 is not imputed.",
        ],
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "modeling_version": MODELING_VERSION,
        "rows": len(modeling),
        "class_balance": class_balance,
        "features": FEATURE_COLUMNS,
        "preferred_baseline": preferred_model,
        "leakage_checks_all_passed": all(leakage_checks.values()),
        "metrics_path": str(METRICS_PATH.relative_to(PROJECT_ROOT)),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    display_columns = [
        "model",
        "split",
        "n_samples",
        "accuracy",
        "balanced_accuracy",
        "precision_low_yield",
        "recall_low_yield",
        "macro_f1",
        "roc_auc",
        "average_precision",
    ]
    print(metrics[display_columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
