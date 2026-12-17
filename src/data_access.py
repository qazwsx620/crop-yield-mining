"""Shared read layer for member B's day-2 review and EDA scripts."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "crop_yield_clean.csv"
MODELING_LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "modeling_labels_v1.csv"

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
LABEL_PHYSICAL_COLUMNS = [
    "area",
    "crop",
    "year",
    "yield_hg_per_ha",
    "threshold_hg_per_ha",
    "split",
    "low_yield_risk",
]
LABEL_LOGICAL_COLUMNS = [
    "country",
    "crop",
    "year",
    "yield_hg_per_ha",
    "threshold_hg_per_ha",
    "split",
    "low_yield_risk",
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


def read_modeling_labels(
    path: str | Path = MODELING_LABELS_PATH, *, logical_names: bool = True
) -> pd.DataFrame:
    """Read frozen train/validation/test labels and apply the same country mapping."""
    frame = pd.read_csv(path)
    if list(frame.columns) != LABEL_PHYSICAL_COLUMNS:
        raise ValueError(
            "Unexpected modeling-label schema. "
            f"Expected {LABEL_PHYSICAL_COLUMNS}, got {list(frame.columns)}."
        )
    if logical_names:
        frame = frame.rename(columns=PHYSICAL_TO_LOGICAL)
        if list(frame.columns) != LABEL_LOGICAL_COLUMNS:
            raise ValueError("Logical label mapping did not produce the agreed schema.")
    return frame
