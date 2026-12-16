"""Shared read layer for member B's day-2 review and EDA scripts."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "crop_yield_clean.csv"

# Physical names belong to frozen data v1. Rename once here so downstream
# member B scripts consume the logical field names agreed in requirements.md.
PHYSICAL_TO_LOGICAL = {"area": "country"}
PHYSICAL_COLUMNS = [
    "area",
    "crop",
    "year",
    "yield_hg_per_ha",
    "rainfall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]
LOGICAL_COLUMNS = [
    "country",
    "crop",
    "year",
    "yield_hg_per_ha",
    "rainfall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]


def read_clean_data(
    path: str | Path = CLEAN_DATA_PATH, *, logical_names: bool = True
) -> pd.DataFrame:
    """Read frozen cleaned data, optionally applying the logical-name mapping."""
    frame = pd.read_csv(path)
    if list(frame.columns) != PHYSICAL_COLUMNS:
        raise ValueError(
            "Unexpected frozen-column schema. "
            f"Expected {PHYSICAL_COLUMNS}, got {list(frame.columns)}."
        )
    if logical_names:
        frame = frame.rename(columns=PHYSICAL_TO_LOGICAL)
        if list(frame.columns) != LOGICAL_COLUMNS:
            raise ValueError("Logical-name mapping did not produce the agreed schema.")
    return frame
