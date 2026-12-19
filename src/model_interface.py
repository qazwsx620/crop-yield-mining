"""Stable prediction interface for the frozen main_model_v1 artifact."""

import json
import math
import numbers
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "main_model_v1.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata_v1.json"
FEATURE_SCHEMA_PATH = PROJECT_ROOT / "models" / "feature_schema_v1.json"


class PredictionInputError(ValueError):
    """Structured validation error for invalid prediction requests."""

    def __init__(self, code, message, field=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field

    def as_dict(self):
        return {
            "code": self.code,
            "field": self.field,
            "message": self.message,
        }


@lru_cache(maxsize=1)
def load_model_bundle():
    """Load the frozen pipeline and its metadata once per process."""
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata, schema


def _finite_real(value, field, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise PredictionInputError(
            "INVALID_TYPE",
            f"{field} must be a finite number.",
            field,
        )
    value = float(value)
    if not math.isfinite(value):
        raise PredictionInputError(
            "NON_FINITE_VALUE",
            f"{field} must be finite.",
            field,
        )
    if nonnegative and value < 0:
        raise PredictionInputError(
            "NEGATIVE_VALUE_NOT_ALLOWED",
            f"{field} cannot be negative.",
            field,
        )
    return value


def validate_record(record, metadata, schema):
    """Validate one request and return normalized input plus extrapolation warnings."""
    if not isinstance(record, dict):
        raise PredictionInputError(
            "INVALID_RECORD",
            "Prediction input must be a JSON object or Python dictionary.",
        )

    required_fields = [field["name"] for field in schema["fields"]]
    missing = [field for field in required_fields if field not in record]
    if missing:
        raise PredictionInputError(
            "MISSING_FIELD",
            f"Missing required fields: {', '.join(missing)}.",
            missing[0],
        )

    country = record["country"]
    crop = record["crop"]
    if not isinstance(country, str) or not country.strip():
        raise PredictionInputError(
            "INVALID_TYPE", "country must be a non-empty string.", "country"
        )
    if not isinstance(crop, str) or not crop.strip():
        raise PredictionInputError(
            "INVALID_TYPE", "crop must be a non-empty string.", "crop"
        )
    country = country.strip()
    crop = crop.strip()

    supported_countries = set(metadata["supported_countries"])
    supported_crops = set(metadata["supported_crops"])
    if country not in supported_countries:
        raise PredictionInputError(
            "UNSUPPORTED_COUNTRY",
            (
                f"{country} is not supported by {metadata['model_version']}. "
                "The model is restricted to countries observed in training "
                "and validation."
            ),
            "country",
        )
    if crop not in supported_crops:
        raise PredictionInputError(
            "UNSUPPORTED_CROP",
            f"{crop} is not in the frozen model crop support.",
            "crop",
        )

    year = record["year"]
    if isinstance(year, bool) or not isinstance(year, numbers.Integral):
        raise PredictionInputError(
            "INVALID_TYPE", "year must be an integer.", "year"
        )
    year = int(year)
    supported_years = set(
        metadata["training_period"]["supported_years"]
    )
    if year not in supported_years:
        minimum = metadata["training_period"]["year_min"]
        maximum = metadata["training_period"]["year_max"]
        raise PredictionInputError(
            "YEAR_OUT_OF_SUPPORT",
            (
                f"year={year} is outside the frozen model support "
                f"({minimum}-{maximum}, excluding years with no recorded "
                "training data such as 2003)."
            ),
            "year",
        )

    rainfall = _finite_real(
        record["rainfall_mm_per_year"],
        "rainfall_mm_per_year",
        nonnegative=True,
    )
    pesticides = _finite_real(
        record["pesticides_tonnes"],
        "pesticides_tonnes",
        nonnegative=True,
    )
    avg_temp = _finite_real(record["avg_temp"], "avg_temp")

    normalized = {
        "country": country,
        "crop": crop,
        "year": year,
        "rainfall_mm_per_year": rainfall,
        "pesticides_tonnes": pesticides,
        "avg_temp": avg_temp,
    }

    warnings = []
    ranges = metadata["supported_numeric_ranges"]
    for field in [
        "rainfall_mm_per_year",
        "pesticides_tonnes",
        "avg_temp",
    ]:
        lower = float(ranges[field]["min"])
        upper = float(ranges[field]["max"])
        if normalized[field] < lower or normalized[field] > upper:
            warnings.append(
                {
                    "code": "EXTRAPOLATION_WARNING",
                    "field": field,
                    "message": (
                        f"{field}={normalized[field]:g} is outside the "
                        f"training support [{lower:g}, {upper:g}]; "
                        "prediction is an extrapolation."
                    ),
                }
            )
    return normalized, warnings


def predict_low_yield(record, *, pipeline=None, metadata=None, schema=None):
    """Validate one record and return a structured low-yield risk prediction."""
    default_pipeline, default_metadata, default_schema = load_model_bundle()
    pipeline = pipeline or default_pipeline
    metadata = metadata or default_metadata
    schema = schema or default_schema

    normalized, warnings = validate_record(record, metadata, schema)
    features = [field["name"] for field in schema["fields"]]
    frame = pd.DataFrame([normalized], columns=features)
    probability = float(pipeline.predict_proba(frame)[:, 1][0])
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise RuntimeError("Model returned an invalid probability.")
    threshold = float(metadata["decision_threshold"])
    return {
        "model_version": metadata["model_version"],
        "status": "supported" if not warnings else "extrapolation_warning",
        "low_yield_probability": probability,
        "probability_calibrated": False,
        "decision_threshold": threshold,
        "predicted_low_yield": bool(probability >= threshold),
        "prediction": "low_yield_risk" if probability >= threshold else "not_identified_as_low_yield_risk",
        "warnings": warnings,
        "input": normalized,
        "explanation": (
            "Statistical risk score from a frozen historical model; not a "
            "causal effect, field diagnosis, or farm-level decision."
        ),
    }


def predict_or_error(record):
    """Return either a prediction or a serializable rejected response."""
    try:
        return predict_low_yield(record)
    except PredictionInputError as error:
        return {
            "status": "rejected",
            "error": error.as_dict(),
        }
