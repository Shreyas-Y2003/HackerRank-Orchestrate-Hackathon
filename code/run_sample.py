"""
run_sample.py
-------------
Runs the agent on sample_support_tickets.csv (which has expected outputs)
and compares the agent's decisions to the expected values.
Useful for debugging before running on the full support_tickets.csv.

Usage:
    cd code
    python run_sample.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
_env_path = Path(__file__).parent.parent / ".env"
load_dotenv(_env_path)

from agent import process_ticket

_REPO_ROOT = Path(__file__).parent.parent
SAMPLE_FILE = _REPO_ROOT / "support_tickets" / "sample_support_tickets.csv"

# Expected output columns in sample CSV
EXPECTED_COLS = {
    "status": "Status",
    "product_area": "Product Area",
    "request_type": "Request Type",
}

INPUT_COLS = {
    "issue": "Issue",
    "subject": "Subject",
    "company": "Company",
}


def normalize(s: str) -> str:
    return (s or "").strip().lower()


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key or api_key == "your_anthropic_api_key_here":
        print("[ERROR] Set ANTHROPIC_API_KEY in .env first", file=sys.stderr)
        sys.exit(1)

    rows = []
    with SAMPLE_FILE.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"Running agent on {len(rows)} sample tickets...\n")

    total = len(rows)
    correct_status = 0
    correct_type = 0

    for i, row in enumerate(rows, 1):
        issue = row.get("Issue", "").strip()
        subject = row.get("Subject", "").strip()
        company = row.get("Company", "").strip()

        expected_status = normalize(row.get("Status", ""))
        expected_type = normalize(row.get("Request Type", ""))
        expected_area = normalize(row.get("Product Area", ""))

        print(f"[{i:02d}/{total}] {subject[:50] or issue[:50]!r}")

        result = process_ticket(issue=issue, subject=subject, company=company)

        got_status = normalize(result["status"])
        got_type = normalize(result["request_type"])
        got_area = normalize(result["product_area"])

        status_ok = got_status == expected_status
        type_ok = got_type == expected_type

        if status_ok:
            correct_status += 1
        if type_ok:
            correct_type += 1

        status_mark = "✓" if status_ok else "✗"
        type_mark = "✓" if type_ok else "✗"

        print(f"  Status:   {status_mark} got={got_status!r:12s} expected={expected_status!r}")
        print(f"  ReqType:  {type_mark} got={got_type!r:12s} expected={expected_type!r}")
        print(f"  Area:     got={got_area!r} | expected={expected_area!r}")
        print()

    print("=" * 60)
    print(f"  Status accuracy:       {correct_status}/{total} ({100*correct_status//total}%)")
    print(f"  Request type accuracy: {correct_type}/{total} ({100*correct_type//total}%)")
    print("=" * 60)


if __name__ == "__main__":
    main()
