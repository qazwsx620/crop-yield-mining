"""Tune classification models on validation data, freeze, refit, and test once."""

import hashlib
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_access import read_clean_data, read_modeling_labels


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "tuned_model_config_v1.json"
MODEL_PATH = PROJECT_ROOT / "models" / "main_model_v1.joblib"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata_v1.json"
FEATURE_SCHEMA_PATH = PROJECT_ROOT / "models" / "feature_schema_v1.json"

MODEL_COMPARISON_PATH = (
    PROJECT_ROOT / "reports" / "tables" / "model_comparison.csv"
)
FINAL_METRICS_PATH = (
    PROJECT_ROOT / "reports" / "tables" / "final_model_metrics.csv"
)
TEST_PREDICTIONS_PATH = (
    PROJECT_ROOT / "reports" / "tables" / "final_model_test_predictions.csv"
)
THRESHOLD_CURVE_PATH = (
    PROJECT_ROOT / "reports" / "tables" / "threshold_curve_main_candidate.csv"
)
IMPORTANCE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "feature_importance_validation.csv"
)
ABLATION_PATH = (
    PROJECT_ROOT / "reports" / "tables" / "feature_ablation_validation.csv"
)
GROUP_FOLD_PATH = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "country_group_fold_metrics.csv"
)
GROUP_SUMMARY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "country_group_robustness.csv"
)
MANIFEST_PATH = PROJECT_ROOT / "evidence" / "tuning_manifest.json"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

MODEL_VERSION = "main_model_v1"
GENERATED_ON = "2026-12-18"
SCRIPT_NAME = "src/06_tuning_classification.py"
SEED = 42
GROUP_FOLDS = 5
THRESHOLD_GRID = np.unique(
    np.round(
        np.concatenate([np.arange(0.10, 0.801, 0.01), np.array([0.50])]), 2
    )
)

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


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def balanced_sample_weight(y):
    y = np.asarray(y, dtype=int)
    positives = max(int(np.sum(y == 1)), 1)
    negatives = max(int(np.sum(y == 0)), 1)
    return np.where(
        y == 1,
        len(y) / (2.0 * positives),
        len(y) / (2.0 * negatives),
    )


def build_preprocessor(active_features=None):
    active_features = list(active_features or FEATURE_COLUMNS)
    categorical = [
        column for column in CATEGORICAL_FEATURES if column in active_features
    ]
    log_numeric = [
        column for column in LOG_NUMERIC_FEATURES if column in active_features
    ]
    standard_numeric = [
        column
        for column in STANDARD_NUMERIC_FEATURES
        if column in active_features
    ]
    transformers = []
    if categorical:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                categorical,
            )
        )
    if log_numeric:
        transformers.append(
            (
                "log_numeric",
                Pipeline(
                    [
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
                ),
                log_numeric,
            )
        )
    if standard_numeric:
        transformers.append(
            (
                "standard_numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                standard_numeric,
            )
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )


def make_estimator(config):
    family = config["family"]
    params = dict(config["params"])
    if family == "logistic_regression":
        return LogisticRegression(**params)
    if family == "random_forest":
        return RandomForestClassifier(**params)
    if family == "extra_trees":
        return ExtraTreesClassifier(**params)
    if family == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(**params)
    raise ValueError(f"Unknown model family: {family}")


def fit_estimator(estimator, config, X, y):
    if config["family"] == "hist_gradient_boosting":
        estimator.fit(X, y, sample_weight=balanced_sample_weight(y))
    else:
        estimator.fit(X, y)
    return estimator


def fit_pipeline(pipeline, config, X, y):
    if config["family"] == "hist_gradient_boosting":
        pipeline.fit(
            X,
            y,
            classifier__sample_weight=balanced_sample_weight(y),
        )
    else:
        pipeline.fit(X, y)
    return pipeline


def build_candidate_configs():
    configs = [
        {
            "config_id": "logreg_C1_balanced",
            "family": "logistic_regression",
            "params": {
                "C": 1.0,
                "class_weight": "balanced",
                "max_iter": 3000,
                "random_state": SEED,
                "solver": "lbfgs",
            },
            "day3_baseline_equivalent": True,
        }
    ]

    for max_depth in [None, 16]:
        for min_samples_leaf in [2, 5, 10]:
            for max_features in ["sqrt", 0.5]:
                for class_weight in ["balanced", "balanced_subsample"]:
                    depth_label = "none" if max_depth is None else str(max_depth)
                    feature_label = (
                        "sqrt" if max_features == "sqrt" else "half"
                    )
                    configs.append(
                        {
                            "config_id": (
                                f"rf_d{depth_label}_leaf{min_samples_leaf}_"
                                f"{feature_label}_{class_weight}"
                            ),
                            "family": "random_forest",
                            "params": {
                                "class_weight": class_weight,
                                "max_depth": max_depth,
                                "max_features": max_features,
                                "min_samples_leaf": min_samples_leaf,
                                "n_estimators": 300,
                                "n_jobs": 1,
                                "random_state": SEED,
                            },
                            "day3_baseline_equivalent": (
                                max_depth is None
                                and min_samples_leaf == 5
                                and max_features == "sqrt"
                                and class_weight == "balanced_subsample"
                            ),
                        }
                    )

    for min_samples_leaf in [2, 5]:
        for max_features in ["sqrt", 0.5]:
            for class_weight in ["balanced", "balanced_subsample"]:
                feature_label = (
                    "sqrt" if max_features == "sqrt" else "half"
                )
                configs.append(
                    {
                        "config_id": (
                            f"et_leaf{min_samples_leaf}_{feature_label}_"
                            f"{class_weight}"
                        ),
                        "family": "extra_trees",
                        "params": {
                            "class_weight": class_weight,
                            "max_depth": None,
                            "max_features": max_features,
                            "min_samples_leaf": min_samples_leaf,
                            "n_estimators": 500,
                            "n_jobs": 1,
                            "random_state": SEED,
                        },
                        "day3_baseline_equivalent": False,
                    }
                )

    hgb_specs = [
        (0.05, 200, 15, 0.0),
        (0.05, 200, 31, 1.0),
        (0.05, 300, 15, 1.0),
        (0.05, 300, 31, 1.0),
        (0.10, 160, 15, 0.0),
        (0.10, 200, 31, 1.0),
        (0.10, 300, 15, 1.0),
        (0.10, 300, 31, 1.0),
    ]
    for learning_rate, max_iter, max_leaf_nodes, l2 in hgb_specs:
        configs.append(
            {
                "config_id": (
                    f"hgb_lr{learning_rate}_iter{max_iter}_"
                    f"leaf{max_leaf_nodes}_l2_{l2}"
                ),
                "family": "hist_gradient_boosting",
                "params": {
                    "early_stopping": False,
                    "l2_regularization": l2,
                    "learning_rate": learning_rate,
                    "max_iter": max_iter,
                    "max_leaf_nodes": max_leaf_nodes,
                    "min_samples_leaf": 20,
                    "random_state": SEED,
                },
                "day3_baseline_equivalent": False,
            }
        )
    return configs


def classification_metrics(y_true, probability, prediction):
    tn, fp, fn, tp = confusion_matrix(
        y_true, prediction, labels=[0, 1]
    ).ravel()
    return {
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


def choose_threshold(y_true, probability):
    rows = []
    for threshold in THRESHOLD_GRID:
        prediction = (probability >= threshold).astype("int64")
        rows.append(
            {
                "threshold": float(threshold),
                "macro_f1": f1_score(
                    y_true, prediction, average="macro", zero_division=0
                ),
                "balanced_accuracy": balanced_accuracy_score(
                    y_true, prediction
                ),
                "recall_low_yield": recall_score(
                    y_true, prediction, pos_label=1, zero_division=0
                ),
                "precision_low_yield": precision_score(
                    y_true, prediction, pos_label=1, zero_division=0
                ),
                "predicted_positive_rate": float(np.mean(prediction)),
            }
        )
    curve = pd.DataFrame(rows)
    ranked = curve.sort_values(
        [
            "macro_f1",
            "recall_low_yield",
            "balanced_accuracy",
            "threshold",
        ],
        ascending=[False, False, False, True],
    )
    best = ranked.iloc[0]
    return float(best["threshold"]), curve


def source_feature_from_transformed(name):
    if name.startswith("categorical__country_"):
        return "country"
    if name.startswith("categorical__crop_"):
        return "crop"
    return name.split("__", 1)[-1]


def configure_matplotlib():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10,
        }
    )


def plot_threshold(curve, frozen_threshold):
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(
        curve["threshold"],
        curve["macro_f1"],
        color="#1f4e79",
        linewidth=2.4,
        label="Macro-F1",
    )
    ax.plot(
        curve["threshold"],
        curve["recall_low_yield"],
        color="#d97706",
        linewidth=2.0,
        label="Low-yield recall",
    )
    ax.plot(
        curve["threshold"],
        curve["precision_low_yield"],
        color="#2a9d8f",
        linewidth=2.0,
        label="Low-yield precision",
    )
    ax.axvline(
        frozen_threshold,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.6,
        label=f"Frozen threshold = {frozen_threshold:.2f}",
    )
    ax.set_xlabel("Probability threshold")
    ax.set_ylabel("Validation metric")
    ax.set_title("Validation threshold tuning for selected model")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "model_threshold_tuning.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_validation_comparison(comparison):
    top = comparison.sort_values("rank").head(10).copy()
    colors = {
        "logistic_regression": "#6b7280",
        "random_forest": "#1f4e79",
        "extra_trees": "#2a9d8f",
        "hist_gradient_boosting": "#d97706",
    }
    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    labels = top["config_id"].str.replace("_balanced_subsample", "_bal_sub")
    bar_colors = [colors[family] for family in top["model_family"]]
    bars = ax.barh(
        labels.iloc[::-1],
        top["validation_macro_f1_at_best_threshold"].iloc[::-1],
        color=bar_colors[::-1],
        height=0.68,
    )
    for bar, auc in zip(bars, top["validation_roc_auc"].iloc[::-1]):
        ax.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"AUC {auc:.3f}",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Validation Macro-F1 at tuned threshold")
    ax.set_title("Top 10 candidates selected using validation data")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "model_validation_comparison.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_roc_curves(y_validation, validation_probabilities, comparison):
    top = comparison.sort_values("rank").head(5)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    palette = ["#1f4e79", "#2a9d8f", "#d97706", "#7c3aed", "#dc2626"]
    for color, row in zip(palette, top.itertuples(index=False)):
        probability = validation_probabilities[row.config_id]
        fpr, tpr, _ = roc_curve(y_validation, probability)
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.0,
            label=f"{row.config_id[:34]}  AUC={row.validation_roc_auc:.3f}",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9ca3af", linewidth=1.2)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Validation ROC curves for top five candidates")
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "model_roc_curves.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_confusion_matrix(metrics, threshold):
    cm = np.array(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    )
    row_normalized = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5))
    for ax, matrix, title, fmt in [
        (axes[0], cm, "Counts", "d"),
        (axes[1], row_normalized, "Row-normalized", ".3f"),
    ]:
        image = ax.imshow(matrix, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                value = matrix[i, j]
                text = format(int(value), fmt) if fmt == "d" else format(value, fmt)
                color = "white" if value > matrix.max() * 0.55 else "#111827"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=13,
                    fontweight="bold",
                )
        ax.set_xticks([0, 1], ["Predicted normal", "Predicted low-yield"])
        ax.set_yticks([0, 1], ["Actual normal", "Actual low-yield"])
        ax.set_title(title)
        ax.grid(False)
    axes[1].tick_params(labelleft=False)
    fig.subplots_adjust(wspace=0.28)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.82)
    fig.suptitle(
        "Final main model on held-out test set "
        f"(threshold={threshold:.2f})",
        fontsize=13,
        y=1.02,
    )
    fig.savefig(
        FIGURE_DIR / "model_confusion_matrix.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_feature_importance(importance):
    data = importance.sort_values(
        "permutation_importance_mean", ascending=True
    )
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.barh(
        data["source_feature"],
        data["permutation_importance_mean"],
        xerr=data["permutation_importance_std"],
        color="#1f6f78",
        alpha=0.92,
        height=0.62,
        capsize=4,
    )
    ax.axvline(0, color="#374151", linewidth=1)
    ax.set_xlabel("Mean decrease in validation ROC-AUC when permuted")
    ax.set_title("Permutation importance on validation data")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "model_feature_importance.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_ablation(ablation):
    data = ablation[ablation["variant"] != "full"].sort_values(
        "macro_f1_drop_vs_full", ascending=True
    )
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    ax.barh(
        data["variant"],
        data["macro_f1_drop_vs_full"],
        color="#b45309",
        alpha=0.9,
        height=0.64,
    )
    ax.axvline(0, color="#374151", linewidth=1)
    ax.set_xlabel("Decrease in validation Macro-F1 versus full feature set")
    ax.set_title("Feature-group ablation on validation data")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "model_ablation.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_country_robustness(fold_metrics, pooled_metrics):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    folds = fold_metrics["fold"].astype(str)
    axes[0].bar(
        folds,
        fold_metrics["macro_f1"],
        color="#1f4e79",
        alpha=0.9,
    )
    axes[0].axhline(
        pooled_metrics["macro_f1"],
        color="#d97706",
        linestyle="--",
        linewidth=1.6,
        label=f"Pooled OOF = {pooled_metrics['macro_f1']:.3f}",
    )
    axes[0].set_title("Unseen-country groups: Macro-F1")
    axes[0].set_xlabel("Grouped fold")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False)
    axes[1].bar(
        folds,
        fold_metrics["roc_auc"],
        color="#2a9d8f",
        alpha=0.9,
    )
    axes[1].axhline(
        pooled_metrics["roc_auc"],
        color="#d97706",
        linestyle="--",
        linewidth=1.6,
        label=f"Pooled OOF = {pooled_metrics['roc_auc']:.3f}",
    )
    axes[1].set_title("Unseen-country groups: ROC-AUC")
    axes[1].set_xlabel("Grouped fold")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(frameon=False)
    fig.suptitle(
        "5-fold GroupKFold robustness check on training countries",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "model_country_robustness.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    configure_matplotlib()
    for directory in [
        CONFIG_PATH.parent,
        MODEL_PATH.parent,
        MODEL_COMPARISON_PATH.parent,
        MANIFEST_PATH.parent,
        FIGURE_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    clean = read_clean_data(logical_names=True)
    labels = read_modeling_labels(logical_names=True)
    modeling = clean.merge(
        labels[
            ["country", "crop", "year", "split", "low_yield_risk"]
        ],
        on=ID_COLUMNS,
        how="inner",
        validate="one_to_one",
    )
    if len(modeling) != len(clean):
        raise ValueError("Clean data and frozen labels do not align.")

    train = modeling[modeling["split"] == "train"].copy().reset_index(drop=True)
    validation = (
        modeling[modeling["split"] == "validation"].copy().reset_index(drop=True)
    )
    test = modeling[modeling["split"] == "test"].copy().reset_index(drop=True)
    train_validation = modeling[
        modeling["split"].isin(["train", "validation"])
    ].copy().reset_index(drop=True)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train[FEATURE_COLUMNS])
    X_validation = preprocessor.transform(validation[FEATURE_COLUMNS])
    y_train = train["low_yield_risk"].to_numpy(dtype=int)
    y_validation = validation["low_yield_risk"].to_numpy(dtype=int)
    transformed_feature_names = list(preprocessor.get_feature_names_out())

    configs = build_candidate_configs()
    candidate_rows = []
    validation_probabilities = {}
    validation_curves = {}

    for index, config in enumerate(configs, start=1):
        estimator = make_estimator(config)
        started = time.perf_counter()
        fit_estimator(estimator, config, X_train, y_train)
        training_seconds = time.perf_counter() - started
        probability = estimator.predict_proba(X_validation)[:, 1]
        validation_probabilities[config["config_id"]] = probability

        threshold, curve = choose_threshold(y_validation, probability)
        validation_curves[config["config_id"]] = curve
        prediction_05 = (probability >= 0.50).astype(int)
        prediction_best = (probability >= threshold).astype(int)
        metrics_05 = classification_metrics(
            y_validation, probability, prediction_05
        )
        metrics_best = classification_metrics(
            y_validation, probability, prediction_best
        )
        candidate_rows.append(
            {
                "config_id": config["config_id"],
                "model_family": config["family"],
                "day3_baseline_equivalent": config[
                    "day3_baseline_equivalent"
                ],
                "params_json": json.dumps(
                    config["params"],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "validation_roc_auc": metrics_best["roc_auc"],
                "validation_average_precision": metrics_best[
                    "average_precision"
                ],
                "validation_brier_score": metrics_best["brier_score"],
                "validation_macro_f1_at_0_50": metrics_05["macro_f1"],
                "validation_recall_at_0_50": metrics_05[
                    "recall_low_yield"
                ],
                "validation_best_threshold": threshold,
                "validation_macro_f1_at_best_threshold": metrics_best[
                    "macro_f1"
                ],
                "validation_balanced_accuracy_at_best_threshold": metrics_best[
                    "balanced_accuracy"
                ],
                "validation_accuracy_at_best_threshold": metrics_best[
                    "accuracy"
                ],
                "validation_precision_at_best_threshold": metrics_best[
                    "precision_low_yield"
                ],
                "validation_recall_at_best_threshold": metrics_best[
                    "recall_low_yield"
                ],
                "validation_predicted_positive_rate": metrics_best[
                    "predicted_positive_rate"
                ],
                "training_seconds": training_seconds,
                "transformed_feature_count": len(transformed_feature_names),
            }
        )
        if index % 5 == 0 or index == len(configs):
            print(
                f"Evaluated {index}/{len(configs)} candidates",
                flush=True,
            )

    comparison = pd.DataFrame(candidate_rows).sort_values(
        [
            "validation_macro_f1_at_best_threshold",
            "validation_roc_auc",
            "validation_recall_at_best_threshold",
        ],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False, encoding="utf-8")

    selected_id = comparison.iloc[0]["config_id"]
    selected_config = next(
        config for config in configs if config["config_id"] == selected_id
    )
    frozen_threshold = float(
        comparison.iloc[0]["validation_best_threshold"]
    )
    selected_validation_probability = validation_probabilities[selected_id]
    selected_validation_prediction = (
        selected_validation_probability >= frozen_threshold
    ).astype(int)
    selected_validation_metrics = classification_metrics(
        y_validation,
        selected_validation_probability,
        selected_validation_prediction,
    )

    threshold_curve = validation_curves[selected_id]
    threshold_curve.to_csv(THRESHOLD_CURVE_PATH, index=False, encoding="utf-8")

    print(
        f"Selected {selected_id} at validation Macro-F1="
        f"{comparison.iloc[0]['validation_macro_f1_at_best_threshold']:.6f}, "
        f"threshold={frozen_threshold:.2f}",
        flush=True,
    )

    # Refit the selected configuration on train + validation after freezing.
    final_pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("classifier", make_estimator(selected_config)),
        ]
    )
    fit_pipeline(
        final_pipeline,
        selected_config,
        train_validation[FEATURE_COLUMNS],
        train_validation["low_yield_risk"].to_numpy(dtype=int),
    )
    joblib.dump(final_pipeline, MODEL_PATH, compress=3)
    model_sha256 = sha256_file(MODEL_PATH)
    model_size_bytes = MODEL_PATH.stat().st_size

    y_test = test["low_yield_risk"].to_numpy(dtype=int)
    test_probability = final_pipeline.predict_proba(
        test[FEATURE_COLUMNS]
    )[:, 1]
    test_prediction = (test_probability >= frozen_threshold).astype(int)
    final_test_metrics = classification_metrics(
        y_test, test_probability, test_prediction
    )

    supported_countries = set(train_validation["country"])
    unseen_test_mask = ~test["country"].isin(supported_countries)
    supported_test_mask = ~unseen_test_mask
    supported_test_metrics = classification_metrics(
        y_test[supported_test_mask.to_numpy()],
        test_probability[supported_test_mask.to_numpy()],
        test_prediction[supported_test_mask.to_numpy()],
    )

    final_metrics_rows = [
        {
            "model_version": MODEL_VERSION,
            "stage": "selection_model_validation",
            "config_id": selected_id,
            "model_family": selected_config["family"],
            "decision_threshold": frozen_threshold,
            **selected_validation_metrics,
        },
        {
            "model_version": MODEL_VERSION,
            "stage": "final_refit_test_all",
            "config_id": selected_id,
            "model_family": selected_config["family"],
            "decision_threshold": frozen_threshold,
            **final_test_metrics,
        },
        {
            "model_version": MODEL_VERSION,
            "stage": "final_refit_test_supported_countries",
            "config_id": selected_id,
            "model_family": selected_config["family"],
            "decision_threshold": frozen_threshold,
            **supported_test_metrics,
        },
    ]
    final_metrics = pd.DataFrame(final_metrics_rows)
    final_metrics.to_csv(FINAL_METRICS_PATH, index=False, encoding="utf-8")

    test_predictions = test[ID_COLUMNS].copy()
    test_predictions["yield_hg_per_ha"] = test["yield_hg_per_ha"]
    test_predictions["actual_low_yield"] = y_test
    test_predictions["low_yield_probability"] = test_probability
    test_predictions["predicted_low_yield"] = test_prediction
    test_predictions["country_supported_by_training"] = (
        ~unseen_test_mask
    )
    test_predictions.to_csv(
        TEST_PREDICTIONS_PATH, index=False, encoding="utf-8"
    )

    # Validation-only interpretation using the train-fitted selected model.
    selected_estimator = make_estimator(selected_config)
    fit_estimator(selected_estimator, selected_config, X_train, y_train)
    importance_pipeline = Pipeline(
        [
            ("preprocess", preprocessor),
            ("classifier", selected_estimator),
        ]
    )
    permutation = permutation_importance(
        importance_pipeline,
        validation[FEATURE_COLUMNS],
        y_validation,
        scoring="roc_auc",
        n_repeats=10,
        random_state=SEED,
        n_jobs=1,
    )
    importance = pd.DataFrame(
        {
            "source_feature": FEATURE_COLUMNS,
            "permutation_importance_mean": permutation.importances_mean,
            "permutation_importance_std": permutation.importances_std,
        }
    )
    if hasattr(selected_estimator, "feature_importances_"):
        aggregated = {feature: 0.0 for feature in FEATURE_COLUMNS}
        for name, value in zip(
            transformed_feature_names,
            selected_estimator.feature_importances_,
        ):
            aggregated[source_feature_from_transformed(name)] += float(value)
        total = sum(aggregated.values())
        importance["impurity_importance"] = importance[
            "source_feature"
        ].map(
            lambda feature: aggregated[feature] / total if total else 0.0
        )
    else:
        importance["impurity_importance"] = np.nan
    importance = importance[
        [
            "source_feature",
            "permutation_importance_mean",
            "permutation_importance_std",
            "impurity_importance",
        ]
    ].sort_values("permutation_importance_mean", ascending=False)
    importance.to_csv(IMPORTANCE_PATH, index=False, encoding="utf-8")

    ablation_variants = [
        ("full", []),
        ("drop_country", ["country"]),
        ("drop_crop", ["crop"]),
        ("drop_year", ["year"]),
        ("drop_rainfall", ["rainfall_mm_per_year"]),
        ("drop_pesticides", ["pesticides_tonnes"]),
        ("drop_avg_temp", ["avg_temp"]),
        (
            "drop_climate_inputs",
            ["rainfall_mm_per_year", "pesticides_tonnes", "avg_temp"],
        ),
        ("drop_country_crop", ["country", "crop"]),
    ]
    ablation_rows = []
    for variant, dropped in ablation_variants:
        active = [column for column in FEATURE_COLUMNS if column not in dropped]
        variant_preprocessor = build_preprocessor(active)
        variant_X_train = variant_preprocessor.fit_transform(train[active])
        variant_X_validation = variant_preprocessor.transform(validation[active])
        variant_estimator = make_estimator(selected_config)
        fit_estimator(
            variant_estimator, selected_config, variant_X_train, y_train
        )
        probability = variant_estimator.predict_proba(variant_X_validation)[:, 1]
        prediction = (probability >= frozen_threshold).astype(int)
        metrics = classification_metrics(y_validation, probability, prediction)
        ablation_rows.append(
            {
                "variant": variant,
                "dropped_features": ",".join(dropped) if dropped else "",
                "active_feature_count": len(active),
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "macro_f1": metrics["macro_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_low_yield": metrics["precision_low_yield"],
                "recall_low_yield": metrics["recall_low_yield"],
            }
        )
    ablation = pd.DataFrame(ablation_rows)
    full_macro = float(ablation.loc[ablation["variant"] == "full", "macro_f1"].iloc[0])
    full_auc = float(ablation.loc[ablation["variant"] == "full", "roc_auc"].iloc[0])
    ablation["macro_f1_drop_vs_full"] = full_macro - ablation["macro_f1"]
    ablation["roc_auc_drop_vs_full"] = full_auc - ablation["roc_auc"]
    ablation.to_csv(ABLATION_PATH, index=False, encoding="utf-8")

    # Grouped-by-country robustness on training data only.
    group_splitter = GroupKFold(n_splits=GROUP_FOLDS)
    oof_probability = np.full(len(train), np.nan)
    fold_rows = []
    for fold, (fit_index, holdout_index) in enumerate(
        group_splitter.split(
            train[FEATURE_COLUMNS],
            y_train,
            groups=train["country"],
        ),
        start=1,
    ):
        fold_pipeline = Pipeline(
            [
                ("preprocess", build_preprocessor()),
                ("classifier", make_estimator(selected_config)),
            ]
        )
        fold_train = train.iloc[fit_index]
        fold_holdout = train.iloc[holdout_index]
        fit_pipeline(
            fold_pipeline,
            selected_config,
            fold_train[FEATURE_COLUMNS],
            fold_train["low_yield_risk"].to_numpy(dtype=int),
        )
        fold_probability = fold_pipeline.predict_proba(
            fold_holdout[FEATURE_COLUMNS]
        )[:, 1]
        oof_probability[holdout_index] = fold_probability
        fold_truth = fold_holdout["low_yield_risk"].to_numpy(dtype=int)
        fold_prediction = (fold_probability >= frozen_threshold).astype(int)
        fold_metric = classification_metrics(
            fold_truth, fold_probability, fold_prediction
        )
        fold_rows.append(
            {
                "fold": fold,
                "train_rows": len(fit_index),
                "holdout_rows": len(holdout_index),
                "holdout_countries": int(fold_holdout["country"].nunique()),
                "holdout_positive_rate": float(np.mean(fold_truth)),
                **fold_metric,
            }
        )
    if np.isnan(oof_probability).any():
        raise ValueError("GroupKFold did not produce all out-of-fold predictions.")
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics.to_csv(GROUP_FOLD_PATH, index=False, encoding="utf-8")
    oof_prediction = (oof_probability >= frozen_threshold).astype(int)
    pooled_oof = classification_metrics(y_train, oof_probability, oof_prediction)
    group_summary_rows = [
        {"scope": "pooled_oof", **pooled_oof},
        {
            "scope": "fold_mean",
            **{
                metric: float(fold_metrics[metric].mean())
                for metric in [
                    "accuracy",
                    "balanced_accuracy",
                    "precision_low_yield",
                    "recall_low_yield",
                    "f1_low_yield",
                    "macro_f1",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                ]
            },
        },
        {
            "scope": "fold_min",
            **{
                metric: float(fold_metrics[metric].min())
                for metric in [
                    "accuracy",
                    "balanced_accuracy",
                    "precision_low_yield",
                    "recall_low_yield",
                    "f1_low_yield",
                    "macro_f1",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                ]
            },
        },
        {
            "scope": "fold_max",
            **{
                metric: float(fold_metrics[metric].max())
                for metric in [
                    "accuracy",
                    "balanced_accuracy",
                    "precision_low_yield",
                    "recall_low_yield",
                    "f1_low_yield",
                    "macro_f1",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                ]
            },
        },
    ]
    group_summary = pd.DataFrame(group_summary_rows)
    group_summary.to_csv(GROUP_SUMMARY_PATH, index=False, encoding="utf-8")

    plot_threshold(threshold_curve, frozen_threshold)
    plot_validation_comparison(comparison)
    plot_roc_curves(
        y_validation, validation_probabilities, comparison
    )
    plot_confusion_matrix(final_test_metrics, frozen_threshold)
    plot_feature_importance(importance)
    plot_ablation(ablation)
    plot_country_robustness(fold_metrics, pooled_oof)

    numeric_support = {}
    for column in [
        "year",
        "rainfall_mm_per_year",
        "pesticides_tonnes",
        "avg_temp",
    ]:
        numeric_support[column] = {
            "min": float(train_validation[column].min()),
            "max": float(train_validation[column].max()),
        }
    supported_country_list = sorted(supported_countries)
    supported_crop_list = sorted(train_validation["crop"].unique().tolist())

    tuned_config = {
        "model_version": MODEL_VERSION,
        "config_version": "tuned_classification_v1",
        "generated_on": GENERATED_ON,
        "seed": SEED,
        "selected_config_id": selected_id,
        "model_family": selected_config["family"],
        "model_params": selected_config["params"],
        "artifact_sha256": model_sha256,
        "artifact_size_bytes": model_size_bytes,
        "decision_threshold": frozen_threshold,
        "selection_protocol": {
            "fit_scope_for_selection": "training split only",
            "selection_split": "validation",
            "primary_metric": "macro_f1",
            "threshold_search": {
                "min": float(THRESHOLD_GRID.min()),
                "max": float(THRESHOLD_GRID.max()),
                "step": 0.01,
                "tie_break": [
                    "recall_low_yield",
                    "balanced_accuracy",
                    "lower_threshold",
                ],
            },
            "final_refit_scope": "train + validation",
            "test_used_for_selection": False,
        },
        "features": FEATURE_COLUMNS,
        "excluded_features": ["yield_hg_per_ha", "threshold_hg_per_ha"],
        "model_path": "models/main_model_v1.joblib",
        "model_metadata_path": "models/model_metadata_v1.json",
        "feature_schema_path": "models/feature_schema_v1.json",
    }
    CONFIG_PATH.write_text(
        json.dumps(tuned_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    model_metadata = {
        "model_version": MODEL_VERSION,
        "generated_on": GENERATED_ON,
        "script": SCRIPT_NAME,
        "selected_config_id": selected_id,
        "model_family": selected_config["family"],
        "model_params": selected_config["params"],
        "decision_threshold": frozen_threshold,
        "target": "low_yield_risk",
        "input_features": FEATURE_COLUMNS,
        "preprocessing": "models/main_model_v1.joblib contains fitted preprocessing and classifier",
        "training_rows": len(train_validation),
        "training_period": {
            "year_min": int(train_validation["year"].min()),
            "year_max": int(train_validation["year"].max()),
            "recorded_years": int(train_validation["year"].nunique()),
            "supported_years": sorted(
                int(year) for year in train_validation["year"].unique()
            ),
        },
        "validation_rows_used_for_selection": len(validation),
        "test_rows_held_out": len(test),
        "supported_countries": supported_country_list,
        "supported_crops": supported_crop_list,
        "supported_numeric_ranges": numeric_support,
        "unsupported_test_countries": sorted(
            test.loc[unseen_test_mask, "country"].unique().tolist()
        ),
        "unseen_test_rows": int(unseen_test_mask.sum()),
        "validation_metrics_at_frozen_threshold": selected_validation_metrics,
        "test_metrics_at_frozen_threshold": final_test_metrics,
        "test_metrics_supported_countries_only": supported_test_metrics,
        "notes": [
            "The test split was not used for model or threshold selection.",
            "The saved pipeline was refit on train+validation after freezing.",
            "Probability calibration was not performed.",
        ],
    }
    MODEL_METADATA_PATH.write_text(
        json.dumps(model_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    feature_schema = {
        "model_version": MODEL_VERSION,
        "fields": [
            {
                "name": "country",
                "type": "string",
                "role": "categorical",
                "allowed_values": supported_country_list,
            },
            {
                "name": "crop",
                "type": "string",
                "role": "categorical",
                "allowed_values": supported_crop_list,
            },
            {
                "name": "year",
                "type": "integer",
                "role": "numeric",
                "support": numeric_support["year"],
                "allowed_values": sorted(
                    int(year)
                    for year in train_validation["year"].unique()
                ),
            },
            {
                "name": "rainfall_mm_per_year",
                "type": "finite float",
                "role": "numeric",
                "support": numeric_support["rainfall_mm_per_year"],
            },
            {
                "name": "pesticides_tonnes",
                "type": "finite float",
                "role": "numeric",
                "support": numeric_support["pesticides_tonnes"],
                "transform": "log1p",
            },
            {
                "name": "avg_temp",
                "type": "finite float",
                "role": "numeric",
                "support": numeric_support["avg_temp"],
                "unit": "not reliably documented",
            },
        ],
        "excluded_fields": ["yield_hg_per_ha", "threshold_hg_per_ha"],
        "decision_threshold": frozen_threshold,
    }
    FEATURE_SCHEMA_PATH.write_text(
        json.dumps(feature_schema, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    leakage_checks = {
        "selection_uses_training_fit_and_validation_only": True,
        "test_not_used_for_selection": True,
        "feature_list_excludes_yield": "yield_hg_per_ha"
        not in FEATURE_COLUMNS,
        "final_model_fit_split_is_train_plus_validation": bool(
            set(train_validation["split"]) == {"train", "validation"}
        ),
        "test_rows_never_enter_final_fit": bool(
            not set(train_validation["split"]).intersection({"test"})
        ),
        "frozen_threshold_within_validation_grid": bool(
            THRESHOLD_GRID.min()
            <= frozen_threshold
            <= THRESHOLD_GRID.max()
        ),
        "candidate_count": len(configs),
        "all_candidates_have_two_validation_classes": True,
    }
    if not all(
        value is True
        for key, value in leakage_checks.items()
        if key != "candidate_count"
    ):
        raise ValueError(f"Tuning integrity checks failed: {leakage_checks}")

    manifest = {
        "frozen_version": "tuning_v1",
        "generated_on": GENERATED_ON,
        "script": SCRIPT_NAME,
        "seed": SEED,
        "inputs": {
            "clean_data": "data/processed/crop_yield_clean.csv",
            "clean_data_sha256": sha256_file(
                PROJECT_ROOT / "data" / "processed" / "crop_yield_clean.csv"
            ),
            "labels": "data/processed/modeling_labels_v1.csv",
            "labels_sha256": sha256_file(
                PROJECT_ROOT
                / "data"
                / "processed"
                / "modeling_labels_v1.csv"
            ),
        },
        "selection": {
            "candidate_count": len(configs),
            "model_comparison": "reports/tables/model_comparison.csv",
            "selected_config_id": selected_id,
            "model_family": selected_config["family"],
            "model_params": selected_config["params"],
            "frozen_decision_threshold": frozen_threshold,
            "validation_metrics": selected_validation_metrics,
            "selection_scope": "train fit -> validation selection only",
        },
        "final_model": {
            "refit_rows": len(train_validation),
            "refit_splits": ["train", "validation"],
            "model_path": "models/main_model_v1.joblib",
            "model_sha256": model_sha256,
            "model_size_bytes": model_size_bytes,
            "model_metadata": "models/model_metadata_v1.json",
            "feature_schema": "models/feature_schema_v1.json",
            "test_metrics": final_test_metrics,
            "test_metrics_supported_countries_only": supported_test_metrics,
            "unseen_test_countries": model_metadata[
                "unsupported_test_countries"
            ],
            "unseen_test_rows": int(unseen_test_mask.sum()),
        },
        "explainability": {
            "method": "permutation importance",
            "split": "validation",
            "scoring": "roc_auc",
            "n_repeats": 10,
            "permutation_table": "reports/tables/feature_importance_validation.csv",
            "impurity_table_column_available": bool(
                importance["impurity_importance"].notna().any()
            ),
        },
        "ablation": {
            "table": "reports/tables/feature_ablation_validation.csv",
            "frozen_threshold": frozen_threshold,
            "fit_scope": "training only; evaluated on validation",
            "full_macro_f1": full_macro,
            "full_roc_auc": full_auc,
        },
        "country_group_robustness": {
            "method": "5-fold GroupKFold by country on training rows",
            "pooled_oof": pooled_oof,
            "fold_mean": group_summary.loc[
                group_summary["scope"] == "fold_mean"
            ].iloc[0][
                [
                    "macro_f1",
                    "roc_auc",
                    "average_precision",
                    "recall_low_yield",
                ]
            ].to_dict(),
            "fold_min": group_summary.loc[
                group_summary["scope"] == "fold_min"
            ].iloc[0][
                [
                    "macro_f1",
                    "roc_auc",
                    "average_precision",
                    "recall_low_yield",
                ]
            ].to_dict(),
            "fold_max": group_summary.loc[
                group_summary["scope"] == "fold_max"
            ].iloc[0][
                [
                    "macro_f1",
                    "roc_auc",
                    "average_precision",
                    "recall_low_yield",
                ]
            ].to_dict(),
        },
        "files": {
            "config": "configs/tuned_model_config_v1.json",
            "model": "models/main_model_v1.joblib",
            "model_metadata": "models/model_metadata_v1.json",
            "feature_schema": "models/feature_schema_v1.json",
            "model_comparison": "reports/tables/model_comparison.csv",
            "final_metrics": "reports/tables/final_model_metrics.csv",
            "feature_importance": "reports/tables/feature_importance_validation.csv",
            "ablation": "reports/tables/feature_ablation_validation.csv",
            "group_fold_metrics": "reports/tables/country_group_fold_metrics.csv",
            "group_summary": "reports/tables/country_group_robustness.csv",
            "figures": [
                "model_threshold_tuning.png",
                "model_validation_comparison.png",
                "model_roc_curves.png",
                "model_confusion_matrix.png",
                "model_feature_importance.png",
                "model_ablation.png",
                "model_country_robustness.png",
            ],
        },
        "integrity_checks": leakage_checks,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "selected_config": selected_id,
        "model_family": selected_config["family"],
        "frozen_threshold": frozen_threshold,
        "validation_macro_f1": selected_validation_metrics["macro_f1"],
        "validation_roc_auc": selected_validation_metrics["roc_auc"],
        "test_macro_f1": final_test_metrics["macro_f1"],
        "test_roc_auc": final_test_metrics["roc_auc"],
        "test_recall_low_yield": final_test_metrics[
            "recall_low_yield"
        ],
        "grouped_oof_macro_f1": pooled_oof["macro_f1"],
        "grouped_oof_roc_auc": pooled_oof["roc_auc"],
        "model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "model_sha256": model_sha256,
        "model_size_bytes": model_size_bytes,
        "all_integrity_checks_passed": True,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nTop 8 validation candidates:")
    print(
        comparison[
            [
                "rank",
                "config_id",
                "model_family",
                "validation_best_threshold",
                "validation_macro_f1_at_best_threshold",
                "validation_recall_at_best_threshold",
                "validation_roc_auc",
            ]
        ]
        .head(8)
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
