"""Integration tests for B's model + cluster + rule + risk-tip logic."""

import math
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from application_logic import (  # noqa: E402
    NON_CAUSAL_STATEMENT,
    evaluate_record,
    get_supported_options,
    load_cluster_lookup,
    make_record,
    match_rules,
)


NORMAL = make_record(
    country="Eritrea",
    crop="Maize",
    year=2009,
    rainfall_mm_per_year=383.0,
    pesticides_tonnes=27.63,
    avg_temp=25.3,
)
EXTREME = make_record(
    country="Brazil",
    crop="Cassava",
    year=2011,
    rainfall_mm_per_year=5000.0,
    pesticides_tonnes=500000.0,
    avg_temp=35.0,
)


class ApplicationLogicTests(unittest.TestCase):
    def test_supported_options_come_from_frozen_metadata(self):
        options = get_supported_options()
        self.assertEqual(len(options["countries"]), 100)
        self.assertEqual(len(options["crops"]), 10)
        self.assertEqual(len(options["years"]), 21)
        self.assertNotIn("Sudan", options["countries"])
        self.assertNotIn(2003, options["years"])
        self.assertNotIn(2012, options["years"])
        self.assertEqual(max(options["years"]), 2011)

    def test_normal_record_combines_all_three_outputs(self):
        result = evaluate_record(NORMAL)
        self.assertEqual(result["status"], "supported")
        prediction = result["prediction"]
        self.assertEqual(prediction["model_version"], "main_model_v1")
        self.assertTrue(math.isclose(prediction["low_yield_probability"], 0.9960, abs_tol=5e-4))
        self.assertTrue(prediction["predicted_low_yield"])
        self.assertEqual(prediction["decision_threshold"], 0.68)
        self.assertFalse(prediction["probability_calibrated"])
        self.assertEqual(len(prediction["warnings"]), 0)
        self.assertEqual(result["cluster"]["cluster_id"], 3)
        self.assertEqual(result["cluster"]["cluster_name"], "少药偏暖·低产组")
        self.assertEqual([r["rule_id"] for r in result["aligned_rules"]], ["R09"])
        self.assertEqual(result["active_environment_items"], ["P_LOW", "R_LOW", "T_HIGH"])
        self.assertEqual(len(result["risk_tips"]), 3)
        self.assertEqual(result["non_causal_statement"], NON_CAUSAL_STATEMENT)

    def test_extreme_record_warns_and_still_combines_assets(self):
        result = evaluate_record(EXTREME)
        self.assertEqual(result["status"], "extrapolation_warning")
        prediction = result["prediction"]
        self.assertTrue(math.isclose(prediction["low_yield_probability"], 0.0351, abs_tol=5e-4))
        self.assertFalse(prediction["predicted_low_yield"])
        self.assertEqual({w["field"] for w in prediction["warnings"]}, {"rainfall_mm_per_year", "pesticides_tonnes", "avg_temp"})
        self.assertEqual(result["cluster"]["cluster_id"], 1)
        self.assertEqual([r["rule_id"] for r in result["aligned_rules"]], ["R13"])
        self.assertTrue(any("外推警告" in tip for tip in result["risk_tips"]))
        self.assertTrue(math.isfinite(prediction["low_yield_probability"]))

    def test_unknown_country_is_rejected_without_fallback(self):
        result = evaluate_record({**NORMAL, "country": "Sudan"})
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["error"]["code"], "UNSUPPORTED_COUNTRY")
        self.assertIsNone(result["cluster"])
        self.assertEqual(result["aligned_rules"], [])
        self.assertNotIn("low_yield_probability", result["prediction"])

    def test_unsupported_year_2003_and_2012_are_rejected(self):
        for year in [2003, 2012]:
            with self.subTest(year=year):
                result = evaluate_record({**NORMAL, "year": year})
                self.assertEqual(result["status"], "rejected")
                self.assertEqual(result["error"]["code"], "YEAR_OUT_OF_SUPPORT")
                self.assertIsNone(result["cluster"])

    def test_negative_and_nonnumeric_numeric_inputs_are_rejected(self):
        cases = [
            ({**NORMAL, "rainfall_mm_per_year": -1.0}, "NEGATIVE_VALUE_NOT_ALLOWED"),
            ({**NORMAL, "pesticides_tonnes": -0.01}, "NEGATIVE_VALUE_NOT_ALLOWED"),
            ({**NORMAL, "avg_temp": "not-a-number"}, "INVALID_TYPE"),
            ({**NORMAL, "avg_temp": float("nan")}, "NON_FINITE_VALUE"),
        ]
        for record, code in cases:
            with self.subTest(code=code):
                result = evaluate_record(record)
                self.assertEqual(result["status"], "rejected")
                self.assertEqual(result["error"]["code"], code)
                self.assertEqual(result["risk_tips"], ["输入已被拒绝，未生成风险分数、国家群体或规则提示。"])

    def test_missing_field_is_rejected(self):
        record = dict(NORMAL)
        record.pop("rainfall_mm_per_year")
        result = evaluate_record(record)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["error"]["code"], "MISSING_FIELD")

    def test_every_supported_country_has_a_cluster(self):
        lookup = load_cluster_lookup()
        countries = get_supported_options()["countries"]
        self.assertTrue(all(country in lookup for country in countries))
        self.assertEqual({lookup[c]["cluster_id"] for c in countries}, {1, 2, 3, 4})

    def test_rule_matching_returns_only_full_antecedent_matches(self):
        match = match_rules({**NORMAL, "rainfall_mm_per_year": 383.0, "pesticides_tonnes": 27.63, "avg_temp": 25.3})
        self.assertEqual({r["rule_id"] for r in match["matched_rules"]}, {"R09"})
        self.assertTrue(all(r["consequent_item"] == "Y_LOW" for r in match["matched_rules"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
