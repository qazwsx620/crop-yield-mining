import csv
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
EVIDENCE_DIR = PROJECT_ROOT / "evidence"
ZIP_PATH = RAW_DIR / "crop-yield-prediction-dataset-v7.zip"
EXPECTED_ROWS = 28_242


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    headers = rows[0]
    data_rows = rows[1:]
    missing_cells = sum(
        1 for row in data_rows for value in row if value.strip() == ""
    )
    duplicate_rows = len(data_rows) - len({tuple(row) for row in data_rows})
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "row_count": len(data_rows),
        "column_count": len(headers),
        "columns": headers,
        "missing_cells": missing_cells,
        "exact_duplicate_rows": duplicate_rows,
        "data_rows": data_rows,
    }


def main():
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    file_manifest = []
    yield_df_rows = None
    yield_df_headers = None

    for path in sorted(RAW_DIR.glob("*.csv")):
        inspected = inspect_csv(path)
        if path.name == "yield_df.csv":
            yield_df_headers = inspected["columns"]
            yield_df_rows = inspected.pop("data_rows")
        else:
            inspected.pop("data_rows")
        file_manifest.append(inspected)

    if yield_df_rows is None:
        raise FileNotFoundError("yield_df.csv was not found in data/raw.")

    records = [dict(zip(yield_df_headers, row)) for row in yield_df_rows]
    countries = {row["Area"].strip() for row in records}
    crops = {row["Item"].strip() for row in records}
    years = [int(row["Year"]) for row in records]
    keys = {(row["Area"].strip(), row["Item"].strip(), row["Year"]) for row in records}

    yield_summary = {
        "row_count": len(yield_df_rows),
        "country_count": len(countries),
        "crop_count": len(crops),
        "year_min": min(years),
        "year_max": max(years),
        "unique_country_crop_year_keys": len(keys),
        "duplicate_country_crop_year_rows": len(yield_df_rows) - len(keys),
    }

    checks = {
        "yield_df_rows_equal_expected": len(yield_df_rows) == EXPECTED_ROWS,
        "yield_df_rows_at_least_10000": len(yield_df_rows) >= 10_000,
        "country_count_equal_101": len(countries) == 101,
        "crop_count_equal_10": len(crops) == 10,
        "year_range_1990_2013": min(years) == 1990 and max(years) == 2013,
    }

    manifest = {
        "archive": {
            "file": ZIP_PATH.name,
            "size_bytes": ZIP_PATH.stat().st_size,
            "sha256": sha256(ZIP_PATH),
        },
        "csv_files": file_manifest,
        "yield_df_summary": yield_summary,
        "checks": checks,
    }

    output = EVIDENCE_DIR / "raw_data_manifest.json"
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit("One or more raw data validation checks failed.")


if __name__ == "__main__":
    main()
