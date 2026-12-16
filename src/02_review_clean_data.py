"""Independent review of member A's frozen cleaning output (day 2, member B).

This script does not import or execute member A's cleaning code. It checks the
frozen CSV and independently compares it with each raw source table and with
the publisher's yield_df.csv after temperature aggregation.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data_access import CLEAN_DATA_PATH, PROJECT_ROOT, read_clean_data


RAW_DIR = PROJECT_ROOT / "data" / "raw"
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"
EVIDENCE_DIR = PROJECT_ROOT / "evidence"
REVIEW_PATH = TABLE_DIR / "eda_review_checks.csv"
SUMMARY_PATH = EVIDENCE_DIR / "eda_review_summary.json"

KEY = ["area", "crop", "year"]
EXPECTED_COLUMNS = [
    "area",
    "crop",
    "year",
    "yield_hg_per_ha",
    "rainfall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]
NUMERIC = [
    "yield_hg_per_ha",
    "rainfall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Checks:
    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    def add(
        self,
        check_id: str,
        section: str,
        check: str,
        expected: object,
        observed: object,
        status: str,
        notes: str,
    ) -> None:
        self.rows.append(
            {
                "check_id": check_id,
                "section": section,
                "check": check,
                "expected": expected,
                "observed": observed,
                "status": status,
                "notes": notes,
            }
        )

    def equal(
        self,
        check_id: str,
        section: str,
        check: str,
        expected: object,
        observed: object,
        notes: str,
    ) -> None:
        self.add(
            check_id,
            section,
            check,
            expected,
            observed,
            "PASS" if expected == observed else "FAIL",
            notes,
        )

    def truth(
        self,
        check_id: str,
        section: str,
        check: str,
        condition: bool,
        expected: str,
        observed: str,
        notes: str,
    ) -> None:
        self.add(
            check_id,
            section,
            check,
            expected,
            observed,
            "PASS" if condition else "FAIL",
            notes,
        )


def normalized_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    checks = Checks()

    # Read physical names first, then use the shared logical-name read layer.
    physical = read_clean_data(logical_names=False)
    clean = read_clean_data(logical_names=True)
    logical_view = physical.rename(columns={"area": "country"})
    checks.truth(
        "R01",
        "schema",
        "central logical-name mapping",
        clean.equals(logical_view),
        "area -> country; other columns unchanged",
        "logical view equals physical view after one rename",
        "Mapping exists only in src/data_access.py.",
    )
    checks.equal(
        "R02",
        "schema",
        "physical columns",
        EXPECTED_COLUMNS,
        list(physical.columns),
        "Frozen CSV follows the data dictionary.",
    )
    checks.equal(
        "R03",
        "shape",
        "rows x columns",
        "13130 x 7",
        f"{len(physical)} x {len(physical.columns)}",
        "Includes header check through pandas parsing.",
    )
    checks.equal(
        "R04",
        "schema",
        "integer columns",
        ["year", "yield_hg_per_ha"],
        [
            column
            for column in ["year", "yield_hg_per_ha"]
            if pd.api.types.is_integer_dtype(physical[column])
        ],
        "Year and yield parse as integers; source-level columns parse as floats.",
    )
    checks.truth(
        "R05",
        "schema",
        "numeric columns parsed as numeric",
        all(pd.api.types.is_numeric_dtype(physical[column]) for column in NUMERIC),
        "all four numeric fields numeric",
        "all four numeric fields numeric",
        "No numeric text placeholders remain in the frozen table.",
    )

    actual_hash = sha256_file(CLEAN_DATA_PATH)
    manifest = json.loads(
        (EVIDENCE_DIR / "clean_data_manifest.json").read_text(encoding="utf-8")
    )
    dictionary_text = (PROJECT_ROOT / "docs" / "data_dictionary.md").read_text(
        encoding="utf-8"
    )
    handoff_text = (PROJECT_ROOT / "docs" / "day2_handoff.md").read_text(
        encoding="utf-8"
    )
    checks.equal(
        "R06",
        "integrity",
        "SHA-256 against manifest",
        manifest["sha256"],
        actual_hash,
        "Independently hashes the frozen CSV bytes.",
    )
    checks.truth(
        "R07",
        "integrity",
        "hash also recorded in dictionary and handoff",
        actual_hash in dictionary_text and actual_hash in handoff_text,
        "same digest in both documents",
        "same digest in both documents" if actual_hash in dictionary_text and actual_hash in handoff_text else "difference found",
        "Detects documentation drift from the frozen artifact.",
    )

    checks.equal("R08", "keys", "duplicate area-crop-year keys", 0, int(physical.duplicated(KEY).sum()), "Composite primary key must be unique.")
    checks.equal("R09", "missing", "missing cells", 0, int(physical.isna().sum().sum()), "Includes categorical and numeric columns.")
    checks.truth("R10", "labels", "country and crop text is trimmed and non-empty", bool((physical["area"] == physical["area"].str.strip()).all() and (physical["crop"] == physical["crop"].str.strip()).all() and (physical["area"].str.len() > 0).all() and (physical["crop"].str.len() > 0).all()), "no surrounding whitespace or empty labels", "trimmed and non-empty" if (physical["area"] == physical["area"].str.strip()).all() else "whitespace found", "Join labels were normalized consistently.")
    checks.equal("R11", "coverage", "countries", 101, int(physical["area"].nunique()), "Distinct normalized area labels.")
    checks.equal("R12", "coverage", "crops", 10, int(physical["crop"].nunique()), "Distinct crop labels.")
    checks.equal("R13", "coverage", "distinct recorded years", 23, int(physical["year"].nunique()), "Min-to-max span is 24 calendar years, so one year is absent.")
    checks.equal("R14", "coverage", "year minimum and maximum", "1990-2013", f"{physical['year'].min()}-{physical['year'].max()}", "Observed endpoints match the contract.")
    calendar_years = set(range(1990, 2014))
    missing_years = sorted(calendar_years - set(physical["year"].unique()))
    checks.add("R15", "coverage", "calendar years absent inside 1990-2013", "no gaps expected for a continuous annual panel", missing_years, "WARNING" if missing_years else "PASS", "2003 is absent because rainfall.csv has no Year=2003 rows; record as a limitation, not a cleaning mismatch.")
    checks.truth("R16", "values", "all numeric values finite", bool(np.isfinite(physical[NUMERIC].to_numpy(dtype=float)).all()), "no NaN or infinity", "finite", "Missingness was removed before freeze.")
    checks.truth("R17", "values", "plausible sign constraints", bool((physical["yield_hg_per_ha"] > 0).all() and (physical["rainfall_mm_per_year"] >= 0).all() and (physical["pesticides_tonnes"] > 0).all()), "yield > 0; rainfall >= 0; pesticides > 0", "constraints satisfied", "No non-positive yield or pesticide values; no negative rainfall.")
    for column in ["rainfall_mm_per_year", "pesticides_tonnes", "avg_temp"]:
        grouped = physical.groupby(["area", "year"])[column].nunique()
        checks.equal(f"R18-{column}", "structure", f"{column} constant within area-year", 1, int(grouped.max()), "National-year variables are shared by all crops in that country-year.")

    # Independent source-table value checks, without importing A's cleaning code.
    raw_yield = pd.read_csv(RAW_DIR / "yield.csv")
    source_yield = raw_yield[["Area", "Item", "Year", "Value"]].copy()
    source_yield["Area"] = normalized_text(source_yield["Area"])
    source_yield["Item"] = normalized_text(source_yield["Item"])
    source_yield["Year"] = pd.to_numeric(source_yield["Year"], errors="coerce")
    source_yield["Value"] = pd.to_numeric(source_yield["Value"], errors="coerce")
    source_yield = source_yield.dropna().rename(columns={"Area": "area", "Item": "crop", "Year": "year", "Value": "yield_hg_per_ha"})
    source_yield["year"] = source_yield["year"].astype("int64")
    source_yield["yield_hg_per_ha"] = source_yield["yield_hg_per_ha"].astype("int64")
    checks.equal("S01", "raw_yield", "source key uniqueness", 0, int(source_yield.duplicated(KEY).sum()), "raw yield.csv has one normalized key per observation.")
    ycheck = physical[KEY + ["yield_hg_per_ha"]].merge(source_yield, on=KEY, how="left", validate="one_to_one", suffixes=("", "_raw"))
    checks.truth("S02", "raw_yield", "all frozen yields reproduce from yield.csv", bool(ycheck["yield_hg_per_ha_raw"].notna().all() and (ycheck["yield_hg_per_ha"] == ycheck["yield_hg_per_ha_raw"]).all()), "13,130 exact matches", f"{int(ycheck['yield_hg_per_ha_raw'].notna().sum())} matched; {int((ycheck['yield_hg_per_ha'] != ycheck['yield_hg_per_ha_raw']).fillna(False).sum())} mismatches", "Compared after trimming text labels and numeric conversion only.")

    rain_text = pd.read_csv(RAW_DIR / "rainfall.csv", dtype=str, keep_default_na=False)
    rain_text.columns = [column.strip() for column in rain_text.columns]
    rain_values_text = rain_text["average_rain_fall_mm_per_year"].str.strip()
    checks.equal("S03a", "raw_rainfall", "empty rainfall strings before parsing", 774, int((rain_values_text == "").sum()), "Counted from text-preserving raw read.")
    checks.equal("S03b", "raw_rainfall", "literal double-dot rainfall values", 6, int((rain_values_text == "..").sum()), "Pandas numeric conversion silently maps these literals to missing; they must not be treated as numeric.")
    raw_rain = pd.read_csv(RAW_DIR / "rainfall.csv", skipinitialspace=True)
    raw_rain.columns = [column.strip() for column in raw_rain.columns]
    raw_rain["Area"] = normalized_text(raw_rain["Area"])
    raw_rain["Year"] = pd.to_numeric(raw_rain["Year"], errors="coerce")
    raw_rain["average_rain_fall_mm_per_year"] = pd.to_numeric(raw_rain["average_rain_fall_mm_per_year"], errors="coerce")
    raw_rain = raw_rain.dropna().rename(columns={"Area": "area", "Year": "year", "average_rain_fall_mm_per_year": "rainfall_mm_per_year"})
    raw_rain["year"] = raw_rain["year"].astype("int64")
    checks.equal("S04a", "raw_rainfall", "available normalized area-year keys unique", 0, int(raw_rain.duplicated(["area", "year"]).sum()), "Dropping missing numeric rainfall leaves unique climate keys.")
    checks.equal("S04b", "raw_rainfall", "raw rows in missing calendar year 2003", 0, int(raw_rain["year"].eq(2003).sum()), "No 2003 key survives even before joining; explains the annual gap.")
    rcheck = physical[["area", "year", "rainfall_mm_per_year"]].drop_duplicates().merge(raw_rain, on=["area", "year"], how="left", validate="one_to_one", suffixes=("", "_raw"))
    checks.truth("S05", "raw_rainfall", "all frozen area-year rainfall values reproduce", bool(rcheck["rainfall_mm_per_year_raw"].notna().all() and np.allclose(rcheck["rainfall_mm_per_year"], rcheck["rainfall_mm_per_year_raw"], rtol=0, atol=1e-12)), f"{len(rcheck)} exact area-year matches", f"{int(rcheck['rainfall_mm_per_year_raw'].notna().sum())} matched; {int(np.sum(~np.isclose(rcheck['rainfall_mm_per_year'], rcheck['rainfall_mm_per_year_raw'], equal_nan=False)))} mismatches", "Compared on unique area-year pairs because the variable is national-year shared.")

    raw_pest = pd.read_csv(RAW_DIR / "pesticides.csv")
    raw_pest["Area"] = normalized_text(raw_pest["Area"])
    raw_pest["Year"] = pd.to_numeric(raw_pest["Year"], errors="coerce")
    raw_pest["Value"] = pd.to_numeric(raw_pest["Value"], errors="coerce")
    raw_pest = raw_pest.dropna().rename(columns={"Area": "area", "Year": "year", "Value": "pesticides_tonnes"})
    raw_pest["year"] = raw_pest["year"].astype("int64")
    checks.equal("S06", "raw_pesticides", "available area-year keys unique", 0, int(raw_pest.duplicated(["area", "year"]).sum()), "Raw pesticides table is unique on its normalized key.")
    pcheck = physical[["area", "year", "pesticides_tonnes"]].drop_duplicates().merge(raw_pest, on=["area", "year"], how="left", validate="one_to_one", suffixes=("", "_raw"))
    checks.truth("S07", "raw_pesticides", "all frozen area-year pesticide values reproduce", bool(pcheck["pesticides_tonnes_raw"].notna().all() and np.allclose(pcheck["pesticides_tonnes"], pcheck["pesticides_tonnes_raw"], rtol=0, atol=1e-12)), f"{len(pcheck)} exact area-year matches", f"{int(pcheck['pesticides_tonnes_raw'].notna().sum())} matched; {int(np.sum(~np.isclose(pcheck['pesticides_tonnes'], pcheck['pesticides_tonnes_raw'], equal_nan=False)))} mismatches", "No per-crop expansion before comparison.")

    raw_temp = pd.read_csv(RAW_DIR / "temp.csv")
    raw_temp["country"] = normalized_text(raw_temp["country"])
    raw_temp["year"] = pd.to_numeric(raw_temp["year"], errors="coerce")
    raw_temp["avg_temp"] = pd.to_numeric(raw_temp["avg_temp"], errors="coerce")
    temp_missing = int(raw_temp["avg_temp"].isna().sum())
    temp_valid = raw_temp.dropna(subset=["country", "year", "avg_temp"]).copy()
    temp_valid["year"] = temp_valid["year"].astype("int64")
    temp_groups = temp_valid.groupby(["country", "year"]).agg(n=("avg_temp", "size"), distinct=("avg_temp", "nunique"), mean=("avg_temp", "mean")).reset_index().rename(columns={"country": "area"})
    checks.equal("S08", "raw_temperature", "missing avg_temp rows before aggregation", 2547, temp_missing, "Missing values count as missing temperature observations and are not imputed.")
    temp_used = physical[["area", "year", "avg_temp"]].drop_duplicates().merge(temp_groups, on=["area", "year"], how="left", validate="one_to_one", suffixes=("", "_raw"))
    checks.truth("S09", "raw_temperature", "all frozen temperatures equal raw area-year arithmetic mean", bool(temp_used["mean"].notna().all() and np.allclose(temp_used["avg_temp"], temp_used["mean"], rtol=0, atol=1e-12)), f"{len(temp_used)} exact area-year matches", f"{int(temp_used['mean'].notna().sum())} matched; {int(np.sum(~np.isclose(temp_used['avg_temp'], temp_used['mean'], equal_nan=False)))} mismatches", "Recomputed independently on non-missing raw records.")
    checks.add("S10", "raw_temperature", "raw valid temperature records per used area-year", "documented aggregation distribution", f"mean={temp_used['n'].mean():.4f}; max={int(temp_used['n'].max())}; multi-record pairs={int((temp_used['n'] > 1).sum())}", "INFO", "Confirms why direct merge on raw temp.csv would duplicate crop rows.")
    checks.add("S11", "raw_temperature", "valid raw temperature groups in 1990-2013", "documented full-window audit", f"{int(temp_groups['year'].between(1990, 2013).sum())} groups; {int(((temp_groups['year'].between(1990, 2013)) & (temp_groups['n'] > 1)).sum())} multi-record groups", "INFO", "Full-window count is larger than the 2,250 pairs used by the final joined table.")

    reference = pd.read_csv(RAW_DIR / "yield_df.csv")
    reference.columns = [column.strip() for column in reference.columns]
    reference["Area"] = normalized_text(reference["Area"])
    reference["Item"] = normalized_text(reference["Item"])
    unique_ref = reference.drop_duplicates(["Area", "Item", "Year"])
    checks.equal("S12", "publisher_reference", "published rows", 28242, len(reference), "Raw publisher CSV intentionally retained unchanged.")
    checks.equal("S13", "publisher_reference", "unique normalized publisher keys", 13130, len(unique_ref), "Explains 15,112 repeated-key surplus rows.")
    checks.equal("S14", "publisher_reference", "repeated-key surplus rows", 15112, len(reference) - len(unique_ref), "Caused by multiple temperature records per country-year.")
    group_nunique = reference.groupby(["Area", "Item", "Year"]).nunique()
    checks.truth("S15", "publisher_reference", "non-temperature fields constant within publisher key", bool((group_nunique[["hg/ha_yield", "average_rain_fall_mm_per_year", "pesticides_tonnes"]] <= 1).all().all()), "at most one distinct yield/rainfall/pesticide per key", "at most one distinct yield/rainfall/pesticide per key", "Only avg_temp varies among repeated rows.")
    ref_agg = reference.groupby(["Area", "Item", "Year"], as_index=False).agg({"hg/ha_yield": "first", "average_rain_fall_mm_per_year": "first", "pesticides_tonnes": "first", "avg_temp": "mean"}).rename(columns={"Area": "area", "Item": "crop", "Year": "year", "hg/ha_yield": "yield_hg_per_ha", "average_rain_fall_mm_per_year": "rainfall_mm_per_year"}).sort_values(KEY).reset_index(drop=True)
    matched_ref = physical.sort_values(KEY).reset_index(drop=True)
    frozen_key_rows = list(matched_ref[KEY].itertuples(index=False, name=None))
    reference_key_rows = list(ref_agg[KEY].itertuples(index=False, name=None))
    keys_match = frozen_key_rows == reference_key_rows
    checks.truth("S16", "publisher_reference", "keys equal publisher aggregate", bool(keys_match), "13,130 identical keys", "identical" if keys_match else "different", "Compares normalized key tuples after sorting; dtype metadata is ignored.")
    for column in NUMERIC:
        diff = np.abs(matched_ref[column].to_numpy(float) - ref_agg[column].to_numpy(float))
        checks.truth(f"S17-{column}", "publisher_reference", f"{column} matches publisher aggregate", bool(np.allclose(matched_ref[column], ref_agg[column], rtol=0, atol=1e-12)), "max absolute difference 0", f"max absolute difference {diff.max():.3g}", "Publisher temperatures are averaged; other fields are constant within key.")

    # Recompute the coverage facts used by the EDA narrative.
    per_year = physical.groupby("year").agg(rows=("area", "size"), countries=("area", "nunique"))
    checks.add("D01", "descriptive", "yearly observation range", "reported in EDA", f"{int(per_year['rows'].min())} in {int(per_year['rows'].idxmin())} to {int(per_year['rows'].max())} in {int(per_year['rows'].idxmax())}", "INFO", "Annual sample size is not constant.")
    checks.add("D02", "descriptive", "countries represented in first and last year", "85 in 1990 to 101 in 2013", f"{int(per_year.loc[1990, 'countries'])} in 1990; {int(per_year.loc[2013, 'countries'])} in 2013", "INFO", "Country coverage expands over time.")
    checks.add("D03", "descriptive", "distinct observed years and missing calendar year", "23 recorded years; 2003 absent", f"{physical['year'].nunique()} recorded; absent={missing_years}", "WARNING", "Time-series plots must show the gap rather than fabricate a 2003 point.")

    review = pd.DataFrame(checks.rows)
    review.to_csv(REVIEW_PATH, index=False, encoding="utf-8")
    failed = review[review["status"] == "FAIL"]
    summary = {
        "reviewed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "reviewer": "成员 B",
        "input_file": "data/processed/crop_yield_clean.csv",
        "sha256": actual_hash,
        "checks_total": int(len(review)),
        "checks_passed": int((review["status"] == "PASS").sum()),
        "checks_info": int((review["status"] == "INFO").sum()),
        "checks_warning": int((review["status"] == "WARNING").sum()),
        "checks_failed": int(len(failed)),
        "all_hard_checks_passed": bool(len(failed) == 0),
        "output": "reports/tables/eda_review_checks.csv",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if len(failed):
        raise SystemExit("Independent clean-data review failed: " + ", ".join(failed["check_id"]))


if __name__ == "__main__":
    main()
