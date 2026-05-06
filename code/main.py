"""
main.py — Entry point for the Multi-Domain Support Triage Agent.

Usage:
    cd code
    python main.py                      # process support_tickets.csv → output.csv
    python main.py --sample             # validate against sample_support_tickets.csv

Reads:  ANTHROPIC_API_KEY from .env (or shell environment)
Input:  ../support_tickets/support_tickets.csv
Output: ../support_tickets/output.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

# Load .env before any agent import
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

from agent import process_ticket

# ── Paths ─────────────────────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).parent.parent
TICKETS_DIR = _REPO_ROOT / "support_tickets"
INPUT_FILE  = TICKETS_DIR / "support_tickets.csv"
SAMPLE_FILE = TICKETS_DIR / "sample_support_tickets.csv"
OUTPUT_FILE = TICKETS_DIR / "output.csv"

# Exact output column order required by the evaluator
OUTPUT_COLUMNS = ["status", "product_area", "response", "justification", "request_type"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_output(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(results)


def check_env() -> bool:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key or "your_anthropic" in key:
        print(
            "[ERROR] ANTHROPIC_API_KEY not set.\n"
            "  1. Edit .env → set ANTHROPIC_API_KEY=sk-ant-...\n"
            "  2. Re-run: python main.py",
            file=sys.stderr,
        )
        return False
    return True


# ── Main run ──────────────────────────────────────────────────────────────────

def run(input_path: Path, output_path: Path, compare_expected: bool = False) -> None:
    if not check_env():
        sys.exit(1)

    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    rows = read_csv(input_path)
    total = len(rows)
    print(f"\n[INFO] {total} tickets  ←  {input_path.name}")

    # Build retriever index once
    print("[INFO] Building TF-IDF index…")
    t0 = time.time()
    from retriever import get_retriever
    get_retriever()
    print(f"[INFO] Index ready ({time.time()-t0:.1f}s)\n")

    results: list[dict] = []
    # Track simple accuracy when ground-truth is available
    correct_status = correct_type = 0

    for i, row in enumerate(rows, 1):
        # Column names may be capitalised or lower-case
        issue   = (row.get("Issue")   or row.get("issue")   or "").strip()
        subject = (row.get("Subject") or row.get("subject") or "").strip()
        company = (row.get("Company") or row.get("company") or "").strip()

        print(f"[{i:02d}/{total}] {company:12s} | {(subject or issue)[:55]!r}")

        t_start = time.time()
        result  = process_ticket(issue=issue, subject=subject, company=company)
        elapsed = time.time() - t_start

        icon = "✓" if result["status"] == "replied" else "↑"
        print(
            f"         {icon} {result['status']:10s} | "
            f"{result['product_area']:25s} | "
            f"{result['request_type']:15s} | {elapsed:.1f}s"
        )

        if compare_expected:
            exp_status = (row.get("Status") or "").strip().lower()
            exp_type   = (row.get("Request Type") or "").strip().lower()
            if result["status"] == exp_status:
                correct_status += 1
            if result["request_type"] == exp_type:
                correct_type += 1

        # Only keep output columns — never echo input back
        results.append({k: result[k] for k in OUTPUT_COLUMNS})

    write_output(results, output_path)
    print(f"\n[INFO] Output → {output_path}")

    # Summary
    replied   = sum(1 for r in results if r["status"] == "replied")
    escalated = total - replied
    print(f"\n{'='*60}")
    print(f"  {total} tickets:  replied={replied}  escalated={escalated}")
    for rt in ["product_issue", "feature_request", "bug", "invalid"]:
        n = sum(1 for r in results if r["request_type"] == rt)
        if n:
            print(f"    {rt}: {n}")
    if compare_expected:
        print(f"\n  Status accuracy:       {correct_status}/{total} ({100*correct_status//total}%)")
        print(f"  Request-type accuracy: {correct_type}/{total} ({100*correct_type//total}%)")
    print("="*60)

    # Append run summary to AGENTS.md log
    _log_run(input_path.name, total, replied, escalated)


def _log_run(filename: str, total: int, replied: int, escalated: int) -> None:
    log_path = Path.home() / "hackerrank_orchestrate" / "log.txt"
    try:
        import datetime
        ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        entry = (
            f"\n## [{ts}] Agent run: {filename}\n\n"
            f"Actions:\n"
            f"* Processed {total} tickets — replied={replied} escalated={escalated}\n"
            f"* Output written to support_tickets/output.csv\n\n"
            f"Context:\ntool=Google Antigravity\n"
        )
        with log_path.open("a", encoding="utf-8") as f:
            f.write(entry)
    except Exception:
        pass  # logging must never crash the agent


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Domain Support Triage Agent")
    p.add_argument(
        "--sample", action="store_true",
        help="Run on sample_support_tickets.csv and compare to expected outputs",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    print("=" * 60)
    print("  Multi-Domain Support Triage Agent")
    print("=" * 60)

    if args.sample:
        run(SAMPLE_FILE, OUTPUT_FILE.with_stem("sample_output"), compare_expected=True)
    else:
        run(INPUT_FILE, OUTPUT_FILE)
