"""Export frozen data to ARFF and run Weka RandomForest/J48 comparisons."""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

from data_access import read_clean_data, read_modeling_labels


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEKA_DIR = PROJECT_ROOT / "data" / "weka" / "classification_v1"
ARFF_DIR = WEKA_DIR
LOG_DIR = WEKA_DIR / "logs"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "tables" / "weka_comparison.csv"
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "tables" / "weka_predictions.csv"
MANIFEST_PATH = PROJECT_ROOT / "evidence" / "weka_comparison_manifest.json"
FIGURE_PATH = PROJECT_ROOT / "reports" / "figures" / "weka_model_comparison.png"

GENERATED_ON = "2026-12-19"
SCRIPT_NAME = "src/08_weka_classification.py"
WEKA_VERSION_EXPECTED = "3.8.6"
FEATURE_COLUMNS = [
    "country",
    "crop",
    "year",
    "rainfall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]
ID_COLUMNS = ["country", "crop", "year"]
TARGET = "low_yield_risk"
JVM_OPTIONS = [
    "--add-opens=java.base/java.lang=ALL-UNNAMED",
    "-Dfile.encoding=UTF-8",
]

RF_OPTIONS = [
    "-I",
    "300",
    "-K",
    "2",
    "-M",
    "2",
    "-S",
    "42",
    "-num-slots",
    "1",
    "-depth",
    "0",
]
J48_OPTIONS = ["-C", "0.25", "-M", "2"]


def sha1_file(path):
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arff_quote(value):
    text = str(value).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{text}'"


def write_arff(frame, path, countries, crops):
    lines = [
        "@relation crop_yield_classification_v1",
        "",
        "@attribute country {" + ",".join(arff_quote(x) for x in countries) + "}",
        "@attribute crop {" + ",".join(arff_quote(x) for x in crops) + "}",
        "@attribute year numeric",
        "@attribute rainfall_mm_per_year numeric",
        "@attribute pesticides_tonnes numeric",
        "@attribute avg_temp numeric",
        f"@attribute {TARGET} {{0,1}}",
        "",
        "@data",
    ]
    for row in frame[FEATURE_COLUMNS + [TARGET]].itertuples(index=False, name=None):
        values = [
            arff_quote(row[0]),
            arff_quote(row[1]),
            str(int(row[2])),
            format(float(row[3]), ".15g"),
            format(float(row[4]), ".15g"),
            format(float(row[5]), ".15g"),
            str(int(row[6])),
        ]
        lines.append(",".join(values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def find_weka_jar(explicit_path):
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("WEKA_JAR")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            PROJECT_ROOT / "tools" / "weka" / "weka.jar",
            PROJECT_ROOT.parent / "work" / "tools" / "weka" / "weka.jar",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Weka jar not found. Pass --weka-jar PATH or set WEKA_JAR."
    )


def query_java_version():
    java = shutil.which("java")
    if not java:
        raise FileNotFoundError("java executable was not found on PATH.")
    result = subprocess.run(
        [java, "-version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    text = (result.stderr or "") + "\n" + (result.stdout or "")
    match = re.search(r'version "([^"]+)"', text)
    return java, match.group(1) if match else "unknown"


def query_weka_version(java, jar):
    result = subprocess.run(
        [
            java,
            *JVM_OPTIONS,
            "-cp",
            str(jar),
            "weka.core.Version",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    match = re.search(r"\b\d+\.\d+\.\d+\b", result.stdout)
    if not match:
        raise RuntimeError("Could not determine the Weka version.")
    return match.group(0)


def parse_weka_predictions(stdout, expected_rows):
    lines = stdout.splitlines()
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if line.startswith("inst#,actual,predicted,error,distribution")
        ),
        None,
    )
    if header_index is None:
        raise ValueError("Weka prediction CSV header was not found in stdout.")

    rows = []
    reader = csv.reader(lines[header_index:])
    header = next(reader)
    if len(header) < 12:
        raise ValueError(f"Unexpected Weka prediction header: {header}")
    for fields in reader:
        if not fields or not fields[0].strip().isdigit():
            break
        actual_label = int(fields[1].split(":")[-1])
        predicted_label = int(fields[2].split(":")[-1])
        probability_low = float(fields[5].lstrip("*"))
        rows.append(
            {
                "instance_index": int(fields[0]),
                "actual_low_yield": actual_label,
                "predicted_low_yield": predicted_label,
                "low_yield_probability": probability_low,
                "error": fields[3].strip() == "+",
            }
        )
    if len(rows) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} Weka predictions, parsed {len(rows)}."
        )
    return rows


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


def run_weka_experiment(
    java,
    jar,
    experiment_id,
    algorithm_label,
    weka_class,
    options,
    training_name,
    evaluation_name,
    training_rows,
    evaluation_rows,
):
    training_path = ARFF_DIR / f"crop_yield_{training_name}.arff"
    evaluation_path = ARFF_DIR / f"crop_yield_{evaluation_name}.arff"
    classification_output = (
        "weka.classifiers.evaluation.output.prediction.CSV "
        "-p first-last -distribution"
    )
    command = [
        java,
        *JVM_OPTIONS,
        "-cp",
        str(jar),
        weka_class,
        "-t",
        str(training_path),
        "-T",
        str(evaluation_path),
        *options,
        "-classifications",
        classification_output,
    ]
    started = time.perf_counter()
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = time.perf_counter() - started
    log_path = LOG_DIR / f"{experiment_id}.log"
    stdout_text = result.stdout.rstrip()
    stderr_text = result.stderr.rstrip()
    stderr_section = stderr_text if stderr_text else "<empty>"
    log_path.write_text(
        (
            f"COMMAND: {subprocess.list2cmdline(command)}\n\n"
            f"EXIT_CODE: {result.returncode}\n\n"
            "===== STDOUT =====\n"
            f"{stdout_text}\n\n"
            "===== STDERR =====\n"
            f"{stderr_section}\n"
        ),
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Weka experiment {experiment_id} failed. See {log_path}."
        )
    predictions = parse_weka_predictions(result.stdout, evaluation_rows)
    y_true = np.array(
        [row["actual_low_yield"] for row in predictions], dtype=int
    )
    y_pred = np.array(
        [row["predicted_low_yield"] for row in predictions], dtype=int
    )
    probability = np.array(
        [row["low_yield_probability"] for row in predictions], dtype=float
    )
    metrics = classification_metrics(y_true, probability, y_pred)
    for row in predictions:
        row.update(
            {
                "experiment_id": experiment_id,
                "tool": "Weka",
                "algorithm": algorithm_label,
                "stage": (
                    "validation"
                    if evaluation_name == "validation"
                    else "test"
                ),
                "training_split": training_name,
                "evaluation_split": evaluation_name,
            }
        )
    summary = {
        "experiment_id": experiment_id,
        "tool": "Weka",
        "algorithm": algorithm_label,
        "stage": (
            "validation" if evaluation_name == "validation" else "test"
        ),
        "training_split": training_name,
        "evaluation_split": evaluation_name,
        "decision_rule": "Weka maximum class probability",
        "elapsed_seconds": elapsed,
        "source_file": str(log_path.relative_to(PROJECT_ROOT)).replace(
            "\\", "/"
        ),
        **metrics,
    }
    return summary, predictions, command


def python_reference_rows():
    final_metrics = pd.read_csv(
        PROJECT_ROOT / "reports" / "tables" / "final_model_metrics.csv"
    )
    comparison = pd.read_csv(
        PROJECT_ROOT / "reports" / "tables" / "model_comparison.csv"
    )
    split_summary = pd.read_csv(
        PROJECT_ROOT
        / "reports"
        / "tables"
        / "classification_split_summary.csv"
    )

    rows = []
    for stage, metric_stage, eval_split, training_split in [
        (
            "validation",
            "selection_model_validation",
            "validation",
            "train",
        ),
        (
            "test",
            "final_refit_test_all",
            "test",
            "train_validation",
        ),
    ]:
        source = final_metrics[
            final_metrics["stage"] == metric_stage
        ].iloc[0]
        rows.append(
            {
                "experiment_id": f"python_main_model_{stage}",
                "tool": "Python",
                "algorithm": "ExtraTreesClassifier (main_model_v1)",
                "stage": stage,
                "training_split": training_split,
                "evaluation_split": eval_split,
                "decision_rule": f"probability >= {source['decision_threshold']:.2f}",
                "elapsed_seconds": np.nan,
                "source_file": "reports/tables/final_model_metrics.csv",
                **{
                    column: source[column]
                    for column in [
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
                    ]
                },
            }
        )

    rf = comparison[
        comparison["config_id"] == "rf_dnone_leaf2_sqrt_balanced"
    ].iloc[0]
    validation_row = split_summary[
        split_summary["split"] == "validation"
    ].iloc[0]
    rows.append(
        {
            "experiment_id": "python_tuned_random_forest_validation",
            "tool": "Python",
            "algorithm": "RandomForestClassifier (tuned)",
            "stage": "validation",
            "training_split": "train",
            "evaluation_split": "validation",
            "decision_rule": (
                f"probability >= {rf['validation_best_threshold']:.2f}"
            ),
            "elapsed_seconds": rf["training_seconds"],
            "source_file": "reports/tables/model_comparison.csv",
            "n_samples": int(validation_row["rows"]),
            "actual_positives": int(validation_row["positives"]),
            "actual_positive_rate": float(validation_row["positive_rate"]),
            "predicted_positives": np.nan,
            "predicted_positive_rate": rf[
                "validation_predicted_positive_rate"
            ],
            "accuracy": rf["validation_accuracy_at_best_threshold"],
            "balanced_accuracy": rf[
                "validation_balanced_accuracy_at_best_threshold"
            ],
            "precision_low_yield": rf[
                "validation_precision_at_best_threshold"
            ],
            "recall_low_yield": rf[
                "validation_recall_at_best_threshold"
            ],
            "f1_low_yield": np.nan,
            "macro_f1": rf["validation_macro_f1_at_best_threshold"],
            "roc_auc": rf["validation_roc_auc"],
            "average_precision": rf["validation_average_precision"],
            "brier_score": rf["validation_brier_score"],
            "tn": np.nan,
            "fp": np.nan,
            "fn": np.nan,
            "tp": np.nan,
        }
    )
    return rows


def plot_comparison(comparison):
    validation = comparison[
        comparison["stage"] == "validation"
    ].copy()
    test = comparison[comparison["stage"] == "test"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    metrics = ["macro_f1", "roc_auc"]
    metric_labels = ["Macro-F1", "ROC-AUC"]
    colors = ["#1f4e79", "#2a9d8f"]
    for ax, frame, title in [
        (axes[0], validation, "Validation comparison"),
        (axes[1], test, "Held-out test comparison"),
    ]:
        labels = frame["experiment_id"].str.replace("python_", "Py ")
        labels = labels.str.replace("weka_", "Weka ").str.replace("_", " ")
        x = np.arange(len(frame))
        width = 0.36
        for offset, metric, label, color in zip(
            [-width / 2, width / 2],
            metrics,
            metric_labels,
            colors,
        ):
            values = frame[metric].to_numpy(dtype=float)
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                label=label,
                color=color,
                alpha=0.9,
            )
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
        ax.set_xticks(x, labels, rotation=18, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.legend(frameon=False, loc="lower right")
    fig.suptitle(
        "Python and Weka model comparison on frozen splits",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weka-jar",
        help="Path to official Weka jar (or set WEKA_JAR).",
    )
    args = parser.parse_args()

    ARFF_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    jar = find_weka_jar(args.weka_jar)
    java, java_version = query_java_version()
    weka_version = query_weka_version(java, jar)
    if weka_version != WEKA_VERSION_EXPECTED:
        raise ValueError(
            f"Expected Weka {WEKA_VERSION_EXPECTED}, found {weka_version}."
        )

    clean = read_clean_data(logical_names=True)
    labels = read_modeling_labels(logical_names=True)
    modeling = clean.merge(
        labels[["country", "crop", "year", "split", TARGET]],
        on=ID_COLUMNS,
        how="inner",
        validate="one_to_one",
    )
    if len(modeling) != len(clean):
        raise ValueError("Clean data and modeling labels do not align.")

    countries = sorted(modeling["country"].unique().tolist())
    crops = sorted(modeling["crop"].unique().tolist())
    split_frames = {
        "train": modeling[modeling["split"] == "train"],
        "validation": modeling[modeling["split"] == "validation"],
        "test": modeling[modeling["split"] == "test"],
        "train_validation": modeling[
            modeling["split"].isin(["train", "validation"])
        ],
    }
    for name, frame in split_frames.items():
        frame = frame.sort_values(ID_COLUMNS)
        path = ARFF_DIR / f"crop_yield_{name}.arff"
        write_arff(frame, path, countries, crops)

    arff_manifest = {}
    expected_counts = {
        "train": 10193,
        "validation": 1752,
        "test": 1185,
        "train_validation": 11945,
    }
    for name, expected_rows in expected_counts.items():
        path = ARFF_DIR / f"crop_yield_{name}.arff"
        data_index = path.read_text(encoding="utf-8").splitlines().index("@data")
        data_lines = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()[
                data_index + 1 :
            ]
            if line.strip()
        ]
        if len(data_lines) != expected_rows:
            raise ValueError(
                f"{path.name}: expected {expected_rows} rows, got {len(data_lines)}."
            )
        arff_manifest[path.name] = {
            "rows": len(data_lines),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    experiments = [
        {
            "id": "weka_random_forest_validation",
            "algorithm": "RandomForest (Weka)",
            "class": "weka.classifiers.trees.RandomForest",
            "options": RF_OPTIONS,
            "training_split": "train",
            "evaluation_split": "validation",
        },
        {
            "id": "weka_j48_validation",
            "algorithm": "J48 (Weka)",
            "class": "weka.classifiers.trees.J48",
            "options": J48_OPTIONS,
            "training_split": "train",
            "evaluation_split": "validation",
        },
        {
            "id": "weka_random_forest_test",
            "algorithm": "RandomForest (Weka)",
            "class": "weka.classifiers.trees.RandomForest",
            "options": RF_OPTIONS,
            "training_split": "train_validation",
            "evaluation_split": "test",
        },
        {
            "id": "weka_j48_test",
            "algorithm": "J48 (Weka)",
            "class": "weka.classifiers.trees.J48",
            "options": J48_OPTIONS,
            "training_split": "train_validation",
            "evaluation_split": "test",
        },
    ]

    comparison_rows = python_reference_rows()
    all_predictions = []
    experiment_manifest = []
    for experiment in experiments:
        summary, predictions, command = run_weka_experiment(
            java=java,
            jar=jar,
            experiment_id=experiment["id"],
            algorithm_label=experiment["algorithm"],
            weka_class=experiment["class"],
            options=experiment["options"],
            training_name=experiment["training_split"],
            evaluation_name=experiment["evaluation_split"],
            training_rows=expected_counts[experiment["training_split"]],
            evaluation_rows=expected_counts[experiment["evaluation_split"]],
        )
        comparison_rows.append(summary)
        all_predictions.extend(predictions)
        experiment_manifest.append(
            {
                "experiment_id": experiment["id"],
                "algorithm": experiment["algorithm"],
                "weka_class": experiment["class"],
                "options": experiment["options"],
                "training_split": experiment["training_split"],
                "evaluation_split": experiment["evaluation_split"],
                "command": command,
                "elapsed_seconds": summary["elapsed_seconds"],
                "log_file": summary["source_file"],
            }
        )

    comparison = pd.DataFrame(comparison_rows)
    column_order = [
        "experiment_id",
        "tool",
        "algorithm",
        "stage",
        "training_split",
        "evaluation_split",
        "decision_rule",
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
        "elapsed_seconds",
        "source_file",
    ]
    comparison = comparison[column_order]
    comparison.to_csv(COMPARISON_PATH, index=False, encoding="utf-8")

    prediction_frame = pd.DataFrame(all_predictions)
    prediction_frame = prediction_frame[
        [
            "experiment_id",
            "tool",
            "algorithm",
            "stage",
            "training_split",
            "evaluation_split",
            "instance_index",
            "actual_low_yield",
            "predicted_low_yield",
            "low_yield_probability",
            "error",
        ]
    ]
    prediction_frame.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8")

    plot_comparison(comparison)

    manifest = {
        "weka_comparison_version": "weka_classification_v1",
        "generated_on": GENERATED_ON,
        "script": SCRIPT_NAME,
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
        "weka": {
            "version": weka_version,
            "jar_path_at_run": str(jar),
            "jar_sha1": sha1_file(jar),
            "jar_sha256": sha256_file(jar),
            "official_zip_sha1": "08c9c88f24fa26db875853dfc43e349e7dd7ba52",
            "official_source_url": "https://downloads.sourceforge.net/project/weka/weka-3-8/3.8.6/weka-3-8-6.zip",
            "java_version": java_version,
            "jvm_options": JVM_OPTIONS,
        },
        "arff": {
            "feature_attributes": FEATURE_COLUMNS,
            "class_attribute": f"{TARGET} {{0,1}}",
            "encoding": "UTF-8",
            "files": arff_manifest,
        },
        "experiments": experiment_manifest,
        "outputs": {
            "comparison": "reports/tables/weka_comparison.csv",
            "predictions": "reports/tables/weka_predictions.csv",
            "figure": "reports/figures/weka_model_comparison.png",
            "logs": "data/weka/classification_v1/logs",
        },
        "protocol_notes": [
            "Validation experiments fit on train and evaluate on validation.",
            "Test experiments fit on train+validation and evaluate on test.",
            "Python reference rows come from the frozen Day-4 model outputs.",
            "Metrics for Weka predictions are recomputed from its exported per-instance predicted labels and class-1 distribution.",
            "Weka uses nominal country/crop and raw numeric variables; Python uses one-hot, log1p pesticides and scaling.",
            "Weka RandomForest and J48 do not use Python class weighting or the frozen 0.68 threshold; differences are expected.",
        ],
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary_columns = [
        "experiment_id",
        "stage",
        "accuracy",
        "balanced_accuracy",
        "precision_low_yield",
        "recall_low_yield",
        "macro_f1",
        "roc_auc",
        "average_precision",
    ]
    print(comparison[summary_columns].round(4).to_string(index=False))
    print(
        json.dumps(
            {
                "weka_version": weka_version,
                "java_version": java_version,
                "weka_jar_sha1": manifest["weka"]["jar_sha1"],
                "arff_files": list(arff_manifest),
                "comparison_rows": len(comparison),
                "prediction_rows": len(prediction_frame),
                "figure": str(FIGURE_PATH.relative_to(PROJECT_ROOT)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
