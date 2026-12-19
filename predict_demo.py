"""Command-line examples for the frozen main_model_v1 prediction interface."""

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_interface import predict_or_error  # noqa: E402


DEMO_CASES = [
    {
        "case": "normal_supported_high_risk_record",
        "record": {
            "country": "Eritrea",
            "crop": "Maize",
            "year": 2009,
            "rainfall_mm_per_year": 383.0,
            "pesticides_tonnes": 27.63,
            "avg_temp": 25.3,
        },
    },
    {
        "case": "extreme_finite_extrapolation",
        "record": {
            "country": "Brazil",
            "crop": "Cassava",
            "year": 2011,
            "rainfall_mm_per_year": 5000.0,
            "pesticides_tonnes": 500000.0,
            "avg_temp": 35.0,
        },
    },
    {
        "case": "invalid_unsupported_country",
        "record": {
            "country": "Sudan",
            "crop": "Maize",
            "year": 2010,
            "rainfall_mm_per_year": 300.0,
            "pesticides_tonnes": 1000.0,
            "avg_temp": 25.0,
        },
    },
]


def main():
    parser = argparse.ArgumentParser(
        description="Run the frozen crop low-yield prediction interface."
    )
    parser.add_argument(
        "--input-json",
        help="Optional single JSON object instead of the three built-in demos.",
    )
    args = parser.parse_args()

    if args.input_json:
        record = json.loads(args.input_json)
        print(json.dumps(predict_or_error(record), ensure_ascii=False, indent=2))
        return

    outputs = []
    for demo in DEMO_CASES:
        outputs.append(
            {
                "case": demo["case"],
                "result": predict_or_error(demo["record"]),
            }
        )
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
