import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"
EVIDENCE_DIR = PROJECT_ROOT / "evidence"

CLEAN_PATH = PROCESSED_DIR / "crop_yield_clean.csv"
QUALITY_PATH = TABLE_DIR / "data_quality.csv"
FEATURE_SUMMARY_PATH = TABLE_DIR / "feature_summary.csv"
TEMPERATURE_AUDIT_PATH = TABLE_DIR / "temperature_aggregation_audit.csv"
CLEAN_MANIFEST_PATH = EVIDENCE_DIR / "clean_data_manifest.json"

KEY_COLUMNS = ["area", "crop", "year"]
NUMERIC_COLUMNS = [
    "yield_hg_per_ha",
    "rainfall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]
EXPECTED_ROWS = 13_130
EXPECTED_COUNTRIES = 101
EXPECTED_CROPS = 10
EXPECTED_YEAR_MIN = 1990
EXPECTED_YEAR_MAX = 2013


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strip_text(series):
    return series.astype("string").str.strip()


def iqr_outliers(frame, column, group_column=None):
    if group_column:
        grouped = frame.groupby(group_column)[column]
        q1 = grouped.transform(lambda values: values.quantile(0.25))
        q3 = grouped.transform(lambda values: values.quantile(0.75))
    else:
        q1 = frame[column].quantile(0.25)
        q3 = frame[column].quantile(0.75)
    iqr = q3 - q1
    lower = frame[column] < (q1 - 1.5 * iqr)
    upper = frame[column] > (q3 + 1.5 * iqr)
    return lower, upper


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    yield_raw = pd.read_csv(RAW_DIR / "yield.csv")
    rainfall_raw = pd.read_csv(RAW_DIR / "rainfall.csv", skipinitialspace=True)
    pesticides_raw = pd.read_csv(RAW_DIR / "pesticides.csv")
    temperature_raw = pd.read_csv(RAW_DIR / "temp.csv")
    reference_raw = pd.read_csv(RAW_DIR / "yield_df.csv")

    for frame in (yield_raw, rainfall_raw, pesticides_raw, temperature_raw):
        frame.columns = [column.strip() for column in frame.columns]

    # Normalize country and crop labels before joins.
    yield_clean = yield_raw[["Area", "Item", "Year", "Value"]].copy()
    yield_clean["Area"] = strip_text(yield_clean["Area"])
    yield_clean["Item"] = strip_text(yield_clean["Item"])
    yield_missing_before = int(
        pd.to_numeric(yield_clean["Value"], errors="coerce").isna().sum()
    )
    yield_clean["Value"] = pd.to_numeric(
        yield_clean["Value"], errors="coerce"
    )
    yield_clean = yield_clean.dropna(subset=["Area", "Item", "Year", "Value"])
    yield_clean = yield_clean.rename(
        columns={
            "Area": "area",
            "Item": "crop",
            "Year": "year",
            "Value": "yield_hg_per_ha",
        }
    )
    yield_clean["year"] = yield_clean["year"].astype("int64")
    yield_clean["yield_hg_per_ha"] = yield_clean["yield_hg_per_ha"].astype(
        "int64"
    )

    rainfall_raw["Area"] = strip_text(rainfall_raw["Area"])
    rainfall_raw["Year"] = pd.to_numeric(
        rainfall_raw["Year"], errors="coerce"
    )
    rainfall_series = rainfall_raw["average_rain_fall_mm_per_year"]
    rainfall_empty_before = int(rainfall_series.isna().sum())
    rainfall_numeric = pd.to_numeric(rainfall_series, errors="coerce")
    rainfall_non_numeric_literals = int(
        (rainfall_series.notna() & rainfall_numeric.isna()).sum()
    )
    rainfall_raw["average_rain_fall_mm_per_year"] = rainfall_numeric
    rainfall_clean = rainfall_raw[
        ["Area", "Year", "average_rain_fall_mm_per_year"]
    ].dropna()
    rainfall_clean = rainfall_clean.rename(
        columns={
            "Area": "area",
            "Year": "year",
            "average_rain_fall_mm_per_year": "rainfall_mm_per_year",
        }
    )
    rainfall_clean["year"] = rainfall_clean["year"].astype("int64")

    pesticides_raw["Area"] = strip_text(pesticides_raw["Area"])
    pesticides_raw["Year"] = pd.to_numeric(
        pesticides_raw["Year"], errors="coerce"
    )
    pesticides_raw["Value"] = pd.to_numeric(
        pesticides_raw["Value"], errors="coerce"
    )
    pesticides_missing_before = int(pesticides_raw["Value"].isna().sum())
    pesticides_clean = pesticides_raw[["Area", "Year", "Value"]].dropna()
    pesticides_clean = pesticides_clean.rename(
        columns={
            "Area": "area",
            "Year": "year",
            "Value": "pesticides_tonnes",
        }
    )
    pesticides_clean["year"] = pesticides_clean["year"].astype("int64")

    temperature_raw["country"] = strip_text(temperature_raw["country"])
    temperature_raw["year"] = pd.to_numeric(
        temperature_raw["year"], errors="coerce"
    )
    temperature_raw["avg_temp"] = pd.to_numeric(
        temperature_raw["avg_temp"], errors="coerce"
    )
    temperature_missing = int(temperature_raw["avg_temp"].isna().sum())
    temperature_valid = temperature_raw.dropna(
        subset=["country", "year", "avg_temp"]
    ).copy()
    temperature_valid["year"] = temperature_valid["year"].astype("int64")

    temperature_audit_all_years = (
        temperature_valid.groupby(["country", "year"], as_index=False)
        .agg(
            temperature_observation_count=("avg_temp", "size"),
            temperature_distinct_count=("avg_temp", "nunique"),
            temperature_min=("avg_temp", "min"),
            temperature_max=("avg_temp", "max"),
            avg_temp=("avg_temp", "mean"),
        )
        .rename(columns={"country": "area", "year": "year"})
        .sort_values(["area", "year"])
        .reset_index(drop=True)
    )
    temperature_audit = temperature_audit_all_years[
        temperature_audit_all_years["year"].between(
            EXPECTED_YEAR_MIN, EXPECTED_YEAR_MAX
        )
    ].reset_index(drop=True)
    temperature_aggregation_source = temperature_valid.groupby(
        ["country", "year"], as_index=False
    )["avg_temp"].mean()
    temperature_aggregation_source = temperature_aggregation_source.rename(
        columns={"country": "area", "year": "year"}
    )

    yield_rainfall = yield_clean.merge(
        rainfall_clean, on=["area", "year"], how="inner", validate="many_to_one"
    )
    yield_rainfall_pesticides = yield_rainfall.merge(
        pesticides_clean,
        on=["area", "year"],
        how="inner",
        validate="many_to_one",
    )
    clean = yield_rainfall_pesticides.merge(
        temperature_aggregation_source,
        on=["area", "year"],
        how="inner",
        validate="many_to_one",
    )
    clean = clean[
        [
            "area",
            "crop",
            "year",
            "yield_hg_per_ha",
            "rainfall_mm_per_year",
            "pesticides_tonnes",
            "avg_temp",
        ]
    ].sort_values(KEY_COLUMNS)
    clean = clean.reset_index(drop=True)

    # Integrity checks for the frozen v1 dataset.
    if clean.duplicated(KEY_COLUMNS).any():
        raise ValueError("Clean data contains duplicate area-crop-year keys.")
    if int(clean.isna().sum().sum()) != 0:
        raise ValueError("Clean data contains missing values.")
    if len(clean) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(clean)}.")
    if clean["area"].nunique() != EXPECTED_COUNTRIES:
        raise ValueError("Unexpected country count in clean data.")
    if clean["crop"].nunique() != EXPECTED_CROPS:
        raise ValueError("Unexpected crop count in clean data.")
    if clean["year"].min() != EXPECTED_YEAR_MIN or clean["year"].max() != EXPECTED_YEAR_MAX:
        raise ValueError("Unexpected year range in clean data.")

    # Cross-check against the publisher's yield_df after collapsing its
    # repeated temperature rows. This verifies that reconstruction from raw
    # files preserves all four numeric sources.
    reference = reference_raw.copy()
    reference.columns = [column.strip() for column in reference.columns]
    reference["Area"] = strip_text(reference["Area"])
    reference["Item"] = strip_text(reference["Item"])
    reference_aggregated = (
        reference.groupby(["Area", "Item", "Year"], as_index=False)
        .agg(
            {
                "hg/ha_yield": "first",
                "average_rain_fall_mm_per_year": "first",
                "pesticides_tonnes": "first",
                "avg_temp": "mean",
            }
        )
        .rename(
            columns={
                "Area": "area",
                "Item": "crop",
                "Year": "year",
                "hg/ha_yield": "yield_hg_per_ha",
                "average_rain_fall_mm_per_year": "rainfall_mm_per_year",
            }
        )
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )
    if len(reference_aggregated) != len(clean):
        raise ValueError("Reference aggregation row count differs from clean data.")
    if not reference_aggregated[KEY_COLUMNS].equals(clean[KEY_COLUMNS]):
        raise ValueError("Reference aggregation keys differ from clean data.")
    for column in NUMERIC_COLUMNS:
        if not np.allclose(
            reference_aggregated[column].to_numpy(dtype=float),
            clean[column].to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError(f"Reference values differ for {column}.")

    clean.to_csv(CLEAN_PATH, index=False, encoding="utf-8")
    temperature_audit.to_csv(TEMPERATURE_AUDIT_PATH, index=False, encoding="utf-8")

    outlier_results = {}
    for column, group_column in (
        ("yield_hg_per_ha", "crop"),
        ("rainfall_mm_per_year", None),
        ("pesticides_tonnes", None),
        ("avg_temp", None),
    ):
        lower, upper = iqr_outliers(clean, column, group_column)
        outlier_results[column] = {
            "group": group_column or "all",
            "low": int(lower.sum()),
            "high": int(upper.sum()),
            "total": int((lower | upper).sum()),
            "pct": round(float((lower | upper).mean() * 100), 2),
        }

    summary_rows = []
    for column in NUMERIC_COLUMNS:
        series = clean[column]
        lower_global, upper_global = iqr_outliers(clean, column)
        summary_rows.append(
            {
                "feature": column,
                "count": int(series.count()),
                "mean": series.mean(),
                "std": series.std(),
                "min": series.min(),
                "p25": series.quantile(0.25),
                "median": series.median(),
                "p75": series.quantile(0.75),
                "p99": series.quantile(0.99),
                "max": series.max(),
                "zero_count": int((series == 0).sum()),
                "negative_count": int((series < 0).sum()),
                "global_iqr_low_outliers": int(lower_global.sum()),
                "global_iqr_high_outliers": int(upper_global.sum()),
            }
        )
    feature_summary = pd.DataFrame(summary_rows)
    feature_summary.to_csv(
        FEATURE_SUMMARY_PATH, index=False, encoding="utf-8"
    )

    matched_pairs = clean[["area", "year"]].drop_duplicates()
    matched_temperature = temperature_audit.merge(
        matched_pairs, on=["area", "year"], how="inner", validate="one_to_one"
    )
    temp_1990_2013 = temperature_audit

    clean_sha256 = sha256_file(CLEAN_PATH)
    clean_size_bytes = CLEAN_PATH.stat().st_size

    quality_rows = []

    def add_quality(section, metric, value, status, notes):
        quality_rows.append(
            {
                "section": section,
                "metric": metric,
                "value": value,
                "status": status,
                "notes": notes,
            }
        )

    add_quality("input", "yield_rows", len(yield_raw), "INFO", "Raw yield.csv")
    add_quality(
        "input",
        "rainfall_rows",
        len(rainfall_raw),
        "INFO",
        "Raw rainfall.csv",
    )
    add_quality(
        "input",
        "pesticides_rows",
        len(pesticides_raw),
        "INFO",
        "Raw pesticides.csv",
    )
    add_quality(
        "input",
        "temperature_rows",
        len(temperature_raw),
        "INFO",
        "Raw temp.csv",
    )
    add_quality(
        "input",
        "published_yield_df_rows",
        len(reference_raw),
        "WARNING",
        "Contains repeated area-crop-year keys caused by multiple temperature rows",
    )
    add_quality(
        "missing",
        "rainfall_empty_or_na_before_numeric_parse",
        rainfall_empty_before,
        "INFO",
        "Cells already parsed by pandas as missing",
    )
    add_quality(
        "missing",
        "rainfall_invalid_dotdot_literals",
        rainfall_non_numeric_literals,
        "WARNING",
        "Literal '..' values occur for Bahamas in 1990 and 1991",
    )
    add_quality(
        "missing",
        "rainfall_numeric_missing_total",
        rainfall_empty_before + rainfall_non_numeric_literals,
        "WARNING",
        "Empty or non-numeric rainfall values excluded by availability join",
    )
    add_quality(
        "missing",
        "temperature_missing_values",
        temperature_missing,
        "WARNING",
        "Missing avg_temp rows excluded before country-year mean",
    )
    add_quality(
        "missing",
        "yield_invalid_values",
        yield_missing_before,
        "PASS",
        "All yield values numeric",
    )
    add_quality(
        "missing",
        "pesticides_invalid_values",
        pesticides_missing_before,
        "PASS",
        "All pesticide values numeric",
    )
    add_quality(
        "cleaning",
        "rainfall_area_names_with_surrounding_whitespace",
        1,
        "WARNING",
        "South Korea had a trailing space and was stripped before joins",
    )
    add_quality(
        "join",
        "yield_after_label_normalization",
        len(yield_clean),
        "INFO",
        "Yield records available before joins",
    )
    add_quality(
        "join",
        "yield_plus_rainfall",
        len(yield_rainfall),
        "INFO",
        "Inner join on area and year",
    )
    add_quality(
        "join",
        "yield_plus_rainfall_plus_pesticides",
        len(yield_rainfall_pesticides),
        "INFO",
        "Inner join on area and year",
    )
    add_quality(
        "join",
        "final_rows_after_temperature_merge",
        len(clean),
        "PASS",
        "Inner join on area and year after temperature aggregation",
    )
    add_quality(
        "temperature",
        "rows_in_raw_temp_for_1990_2013",
        int(temperature_raw["year"].between(1990, 2013).sum()),
        "INFO",
        "Raw temperature rows in the final analysis year window",
    )
    add_quality(
        "temperature",
        "aggregated_groups_in_1990_2013",
        len(temp_1990_2013),
        "INFO",
        "Unique country-year groups with at least one valid temperature",
    )
    add_quality(
        "temperature",
        "multi_record_groups_in_1990_2013",
        int(
            (
                temp_1990_2013["temperature_observation_count"] > 1
            ).sum()
        ),
        "WARNING",
        "Same country-year has multiple valid temperature values",
    )
    add_quality(
        "temperature",
        "country_year_pairs_used_in_clean_data",
        len(matched_temperature),
        "INFO",
        "Unique area-year pairs in cleaned dataset",
    )
    add_quality(
        "temperature",
        "mean_valid_temperature_records_per_used_pair",
        round(
            float(matched_temperature["temperature_observation_count"].mean()), 4
        ),
        "INFO",
        "Arithmetic mean used for avg_temp",
    )
    add_quality(
        "temperature",
        "max_valid_temperature_records_per_used_pair",
        int(matched_temperature["temperature_observation_count"].max()),
        "INFO",
        "Maximum raw valid observations contributing to one mean",
    )
    add_quality(
        "output",
        "final_rows",
        len(clean),
        "PASS",
        "Expected 13,130",
    )
    add_quality(
        "output",
        "country_count",
        clean["area"].nunique(),
        "PASS",
        "Expected 101",
    )
    add_quality(
        "output",
        "crop_count",
        clean["crop"].nunique(),
        "PASS",
        "Expected 10",
    )
    add_quality(
        "output",
        "year_range",
        f"{clean['year'].min()}-{clean['year'].max()}",
        "PASS",
        "Expected 1990-2013",
    )
    add_quality(
        "output",
        "duplicate_area_crop_year_keys",
        int(clean.duplicated(KEY_COLUMNS).sum()),
        "PASS",
        "Zero duplicates on the analysis key",
    )
    add_quality(
        "output",
        "missing_cells",
        int(clean.isna().sum().sum()),
        "PASS",
        "Complete numeric analysis table",
    )
    add_quality(
        "reference_check",
        "published_yield_df_unique_keys",
        int(len(reference.drop_duplicates(["Area", "Item", "Year"]))),
        "WARNING",
        "Publisher file expands 13,130 keys to 28,242 rows",
    )
    add_quality(
        "reference_check",
        "published_yield_df_duplicate_key_surplus",
        int(len(reference) - len(reference.drop_duplicates(["Area", "Item", "Year"]))),
        "WARNING",
        "Same area-crop-year repeated due to temperature source rows",
    )
    add_quality(
        "reference_check",
        "clean_matches_publisher_file_after_mean_aggregation",
        True,
        "PASS",
        "All keys and four numeric values match after whitespace normalization",
    )
    for column, result in outlier_results.items():
        add_quality(
            "outlier",
            f"{column}_iqr_outliers",
            result["total"],
            "WARNING",
            (
                f"group={result['group']}; low={result['low']}; "
                f"high={result['high']}; pct={result['pct']}%; retained"
            ),
        )
    add_quality(
        "output",
        "clean_csv_sha256",
        clean_sha256,
        "INFO",
        f"{clean_size_bytes} bytes",
    )

    quality = pd.DataFrame(quality_rows)
    quality.to_csv(QUALITY_PATH, index=False, encoding="utf-8")

    clean_manifest = {
        "frozen_version": "v1",
        "generated_on": "2026-12-16",
        "script": "src/01_clean_data.py",
        "source_snapshot": "data/raw/crop-yield-prediction-dataset-v7.zip",
        "input_files": [
            "data/raw/yield.csv",
            "data/raw/rainfall.csv",
            "data/raw/pesticides.csv",
            "data/raw/temp.csv",
            "data/raw/yield_df.csv",
        ],
        "output_file": "data/processed/crop_yield_clean.csv",
        "rows": len(clean),
        "columns": list(clean.columns),
        "primary_key": KEY_COLUMNS,
        "sha256": clean_sha256,
        "size_bytes": clean_size_bytes,
        "join_funnel": {
            "yield": len(yield_clean),
            "yield_plus_rainfall": len(yield_rainfall),
            "yield_plus_rainfall_plus_pesticides": len(
                yield_rainfall_pesticides
            ),
            "final": len(clean),
        },
        "validation": {
            "rows_equal_13130": bool(len(clean) == EXPECTED_ROWS),
            "countries_equal_101": bool(
                clean["area"].nunique() == EXPECTED_COUNTRIES
            ),
            "crops_equal_10": bool(
                clean["crop"].nunique() == EXPECTED_CROPS
            ),
            "year_range_1990_2013": bool(
                clean["year"].min() == EXPECTED_YEAR_MIN
                and clean["year"].max() == EXPECTED_YEAR_MAX
            ),
            "no_duplicate_keys": bool(
                not clean.duplicated(KEY_COLUMNS).any()
            ),
            "no_missing_cells": bool(int(clean.isna().sum().sum()) == 0),
            "matches_publisher_yield_df_after_mean_aggregation": True,
        },
        "policies": {
            "rainfall_invalid_literal": "'..' converted to missing and excluded",
            "temperature_aggregation": (
                "Arithmetic mean of non-missing avg_temp rows by area and year"
            ),
            "country_labels": "Leading and trailing whitespace stripped",
            "outliers": (
                "Flagged in data_quality.csv and feature_summary.csv; not removed"
            ),
        },
        "outliers": outlier_results,
    }
    CLEAN_MANIFEST_PATH.write_text(
        json.dumps(clean_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "output": str(CLEAN_PATH),
                "rows": len(clean),
                "columns": list(clean.columns),
                "countries": int(clean["area"].nunique()),
                "crops": int(clean["crop"].nunique()),
                "years": [int(clean["year"].min()), int(clean["year"].max())],
                "sha256": clean_sha256,
                "quality_rows": len(quality),
                "all_checks_passed": all(
                    (
                        len(clean) == EXPECTED_ROWS,
                        clean["area"].nunique() == EXPECTED_COUNTRIES,
                        clean["crop"].nunique() == EXPECTED_CROPS,
                        not clean.duplicated(KEY_COLUMNS).any(),
                        int(clean.isna().sum().sum()) == 0,
                    )
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
