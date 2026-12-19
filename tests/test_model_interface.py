"""Smoke and validation tests for src/model_interface.py."""

import json
import math
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_interface import (  # noqa: E402
    PredictionInputError,
    predict_low_yield,
    predict_or_error,
)


NORMAL = {
    "country": "Eritrea",
    "crop": "Maize",
    "year": 2009,
    "rainfall_mm_per_year": 383.0,
    "pesticides_tonnes": 27.63,
    "avg_temp": 25.3,
}


class ModelInterfaceTests(unittest.TestCase):
    def test_supported_record_returns_prediction(self):
        result = predict_low_yield(NORMAL)
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["model_version"], "main_model_v1")
        self.assertTrue(math.isfinite(result["low_yield_probability"]))
        self.assertTrue(result["predicted_low_yield"])
        self.assertEqual(result["decision_threshold"], 0.68)
        self.assertFalse(result["probability_calibrated"])
        self.assertEqual(result["warnings"], [])

    def test_extreme_finite_input_returns_warnings(self):
        record = {
            "country": "Brazil",
            "crop": "Cassava",
            "year": 2011,
            "rainfall_mm_per_year": 5000.0,
            "pesticides_tonnes": 500000.0,
            "avg_temp": 35.0,
        }
        result = predict_low_yield(record)
        self.assertEqual(result["status"], "extrapolation_warning")
        self.assertEqual(len(result["warnings"]), 3)
        self.assertEqual(
            {warning["field"] for warning in result["warnings"]},
            {
                "rainfall_mm_per_year",
                "pesticides_tonnes",
                "avg_temp",
            },
        )

    def test_unsupported_country_is_rejected(self):
        record = {**NORMAL, "country": "Sudan"}
        result = predict_or_error(record)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["error"]["code"], "UNSUPPORTED_COUNTRY")
        json.dumps(result)

    def test_year_outside_frozen_support_is_rejected(self):
        with self.assertRaises(PredictionInputError) as context:
            predict_low_yield({**NORMAL, "year": 2012})
        self.assertEqual(context.exception.code, "YEAR_OUT_OF_SUPPORT")

    def test_absent_calendar_year_2003_is_rejected(self):
        with self.assertRaises(PredictionInputError) as context:
            predict_low_yield({**NORMAL, "year": 2003})
        self.assertEqual(context.exception.code, "YEAR_OUT_OF_SUPPORT")

    def test_negative_rainfall_is_rejected(self):
        with self.assertRaises(PredictionInputError) as context:
            predict_low_yield({**NORMAL, "rainfall_mm_per_year": -1})
        self.assertEqual(
            context.exception.code, "NEGATIVE_VALUE_NOT_ALLOWED"
        )

    def test_missing_field_is_rejected(self):
        record = dict(NORMAL)
        record.pop("avg_temp")
        with self.assertRaises(PredictionInputError) as context:
            predict_low_yield(record)
        self.assertEqual(context.exception.code, "MISSING_FIELD")


if __name__ == "__main__":
    unittest.main(verbosity=2)
