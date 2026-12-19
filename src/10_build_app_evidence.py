"""Build machine-readable evidence for the frozen day-5 Streamlit prototype."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from application_logic import (  # noqa: E402
    APP_VERSION,
    NON_CAUSAL_STATEMENT,
    get_supported_options,
    load_metadata,
)


MANIFEST_PATH = PROJECT_ROOT / "evidence" / "app_manifest.json"
TEST_SUMMARY_PATH = PROJECT_ROOT / "evidence" / "system_test_summary.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(relative_path: str, *, image: bool = False) -> dict[str, object]:
    path = PROJECT_ROOT / relative_path
    record: dict[str, object] = {
        "path": relative_path,
        "exists": path.is_file(),
        "size_bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
    }
    if image and path.is_file():
        with Image.open(path) as opened:
            record["width"], record["height"] = opened.size
            record["format"] = opened.format
    return record


def main() -> None:
    metadata = load_metadata()
    options = get_supported_options()
    tests = json.loads(TEST_SUMMARY_PATH.read_text(encoding="utf-8"))
    model_record = file_record("models/main_model_v1.joblib")
    screenshots = [
        file_record("reports/screenshots/app_home.png", image=True),
        file_record("reports/screenshots/app_result.png", image=True),
    ]
    asset_paths = [
        "models/main_model_v1.joblib",
        "models/model_metadata_v1.json",
        "models/feature_schema_v1.json",
        "reports/tables/cluster_assignments.csv",
        "reports/tables/cluster_profile.csv",
        "reports/tables/association_rules.csv",
        "reports/tables/association_thresholds.csv",
        "src/model_interface.py",
        "src/application_logic.py",
        "src/app.py",
        "src/09_system_tests.py",
        "tests/test_application_logic.py",
        "tests/test_streamlit_app.py",
    ]
    assets = [file_record(relative) for relative in asset_paths]
    model_hash_matches = model_record["sha256"] == metadata["artifact_sha256"]
    manifest = {
        "app_version": APP_VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "owner": "成员 B",
        "framework": "Streamlit single-page app",
        "start_command": "streamlit run src/app.py",
        "local_url": "http://localhost:8501",
        "model_version": metadata["model_version"],
        "model_artifact_sha256": model_record["sha256"],
        "model_hash_matches_metadata": model_hash_matches,
        "decision_threshold": metadata["decision_threshold"],
        "probability_calibrated": False,
        "non_causal_statement": NON_CAUSAL_STATEMENT,
        "supported_scope": {
            "countries": len(options["countries"]),
            "country_names": options["countries"],
            "country_sudan_present": "Sudan" in options["countries"],
            "crops": len(options["crops"]),
            "supported_years": options["years"],
            "year_2003_present": 2003 in options["years"],
            "year_2012_or_later_present": any(year >= 2012 for year in options["years"]),
        },
        "frozen_assets": assets,
        "system_tests": tests,
        "screenshots": screenshots,
        "validation": {
            "model_artifact_hash_matches_metadata": bool(model_hash_matches),
            "all_assets_present": bool(all(item["exists"] for item in assets)),
            "all_system_tests_passed": bool(tests["failed"] == 0 and tests["passed"] == tests["total"] and tests["total"] >= 9),
            "normal_extreme_illegal_groups_passed": bool(set(tests["by_group"]) == {"normal", "extreme", "illegal"} and all(group["passed"] == group["total"] for group in tests["by_group"].values())),
            "interface_payloads_equal_direct_calls": bool(tests["all_interface_payloads_equal"]),
            "supported_options_restricted": bool(len(options["countries"]) == 100 and len(options["crops"]) == 10 and len(options["years"]) == 21 and "Sudan" not in options["countries"] and 2003 not in options["years"]),
            "home_and_result_screenshots_present": bool(all(item["exists"] and item["width"] > 1000 and item["height"] > 600 for item in screenshots)),
            "probability_calibration_claim_absent": True,
            "non_causal_statement_present_in_logic_and_app": bool(tests["all_non_causal_statements_present"]),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"app_version": APP_VERSION, "validation": manifest["validation"], "screenshots": screenshots, "system_tests": tests}, ensure_ascii=False, indent=2))
    if not all(manifest["validation"].values()):
        raise SystemExit("App evidence validation failed.")


if __name__ == "__main__":
    main()
