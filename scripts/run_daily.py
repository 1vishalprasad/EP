"""
run_daily.py — Entrypoint for daily updates and full history backfills.
- In GitHub Actions: run with `--auto` or `--rebuild YYYY-MM-DD`
- Locally (interactive): run `python scripts/run_daily.py`
"""

import argparse
from datetime import date, timedelta

from fetch_nse import sync_data
from ep_engine import build_all


def main():
    parser = argparse.ArgumentParser(description="EP Loop Daily Runner")
    parser.add_argument("--auto", action="store_true", help="Non-interactive daily sync + rebuild")
    parser.add_argument("--rebuild", type=str, default=None, help="Backfill start date YYYY-MM-DD")
    args = parser.parse_args()

    if args.rebuild:
        sync_data(start_date=date.fromisoformat(args.rebuild))
        build_all()
        return

    if args.auto:
        sync_data()
        build_all()
        return

    # Interactive mode for local Windows/Mac terminal use
    print("=== EP Loop Runner ===")
    print("1. Daily update (fetch missing sessions since last run + rebuild JSONs)")
    print("2. Backfill history from a custom start date + rebuild JSONs")
    print("3. Rebuild JSONs only (from existing data/raw_bhavcopy/)")
    choice = input("Select option [1/2/3] (default 1): ").strip() or "1"

    if choice == "2":
        default_start = (date.today() - timedelta(days=240)).isoformat()
        s = input(f"Start date YYYY-MM-DD (default {default_start}): ").strip() or default_start
        sync_data(start_date=date.fromisoformat(s))
        build_all()
    elif choice == "3":
        build_all()
    else:
        sync_data()
        build_all()


if __name__ == "__main__":
    main()
