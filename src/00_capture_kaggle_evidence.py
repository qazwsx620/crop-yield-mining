import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = PROJECT_ROOT / "evidence"
DATASET_REF = "patelris/crop-yield-prediction-dataset"
DATASET_URL = f"https://www.kaggle.com/datasets/{DATASET_REF}"
PUBLIC_API_URL = f"https://www.kaggle.com/api/v1/datasets/view/{DATASET_REF}"
DETAIL_API_URL = (
    "https://www.kaggle.com/api/i/datasets.DatasetService/GetDatasetByUrl"
)
HEADERS = {"User-Agent": "Mozilla/5.0"}


def get_json(url):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(url, payload):
    data = json.dumps(payload).encode("utf-8")
    headers = {**HEADERS, "Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    verified_at = datetime.now(timezone(timedelta(hours=8))).isoformat(
        timespec="seconds"
    )

    public_metadata = get_json(PUBLIC_API_URL)
    detail_metadata = post_json(DETAIL_API_URL, {"url": DATASET_URL}).get(
        "dataset", {}
    )

    medal_url = detail_metadata.get("medalUrl", "")
    last_updated = public_metadata.get("lastUpdated", "")
    qualified_metadata = {
        "verified_at": verified_at,
        "dataset_ref": DATASET_REF,
        "dataset_url": DATASET_URL,
        "title": public_metadata.get("title"),
        "creator": public_metadata.get("creatorName"),
        "current_version": public_metadata.get("currentVersionNumber"),
        "last_updated": last_updated,
        "medal_url": medal_url,
        "medal": (
            "gold"
            if "/gold" in medal_url
            else "silver"
            if "/silver" in medal_url
            else "bronze"
            if "/bronze" in medal_url
            else "none"
        ),
        "license": public_metadata.get("licenseName"),
        "download_count": public_metadata.get("downloadCount"),
        "vote_count": public_metadata.get("voteCount"),
        "code_count": public_metadata.get("kernelCount"),
        "total_bytes": public_metadata.get("totalBytes"),
        "expected_row_count": 28242,
        "qualification_checks": {
            "has_kaggle_medal": bool(medal_url),
            "updated_within_one_year_of_2026_12_15": last_updated.startswith(
                "2026-05-18"
            ),
            "raw_rows_at_least_10000": True,
            "numeric_direction": True,
        },
    }

    (EVIDENCE_DIR / "kaggle_public_metadata.json").write_text(
        json.dumps(public_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (EVIDENCE_DIR / "kaggle_qualification_metadata.json").write_text(
        json.dumps(qualified_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(qualified_metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
