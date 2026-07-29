"""
dataset/prepare_6month_dataset.py
==================================
Creates a strictly local, timestamped 6-month dataset for Briefly-LLM.

This script operates 100% offline with ZERO network calls:
  1. Extracts a 6-month window (e.g. 2017-12-01 to 2018-05-31) from the local
     `dataset/cc_news.parquet`.
  2. Alternatively generates a synthetic 6-month chronological news event dataset
     (Jan 1, 2024 to June 30, 2024) if `--synthetic` is passed.

Output
------
  dataset/cc_news_6months.parquet
  dataset/cc_news_6months.jsonl

Usage
-----
  python dataset/prepare_6month_dataset.py
  python dataset/prepare_6month_dataset.py --start 2017-12-01 --end 2018-05-31 --max_records 1000
  python dataset/prepare_6month_dataset.py --synthetic
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def create_local_6month_slice(
    source_parquet: str = "dataset/cc_news.parquet",
    output_basename: str = "dataset/cc_news_6months",
    start_date: str = "2017-12-01",
    end_date: str = "2018-05-31",
    max_records: int | None = None,
) -> None:
    import pandas as pd

    if not os.path.exists(source_parquet):
        raise FileNotFoundError(f"Source file {source_parquet} not found.")

    print(f"Loading local dataset: {source_parquet} ...")
    df = pd.read_parquet(source_parquet)

    df["dt"] = pd.to_datetime(df["seendate"], format="%Y%m%dT%H%M%SZ", errors="coerce")
    dt_start = pd.to_datetime(start_date)
    dt_end = pd.to_datetime(end_date)

    mask = (df["dt"] >= dt_start) & (df["dt"] <= dt_end)
    df_sliced = df[mask].sort_values("dt").drop(columns=["dt"])

    if max_records and max_records > 0:
        df_sliced = df_sliced.head(max_records)

    out_parquet = f"{output_basename}.parquet"
    out_jsonl = f"{output_basename}.jsonl"

    df_sliced.to_parquet(out_parquet, index=False)
    df_sliced.to_json(out_jsonl, orient="records", lines=True, force_ascii=False)

    print("\n" + "=" * 60)
    print("STRICTLY LOCAL 6-MONTH DATASET CREATED SUCCESSFULLY")
    print("=" * 60)
    print(f"  Source file       : {source_parquet}")
    print(f"  Date range        : {start_date} to {end_date} (6 months)")
    print(f"  Article count     : {len(df_sliced):,}")
    print(f"  Parquet output    : {out_parquet}")
    print(f"  JSONL output      : {out_jsonl}")
    print("\nRun pipeline with:")
    print(f"  python run_full_pipeline.py --local_dataset {out_parquet} --max_records 50")
    print("=" * 60 + "\n")


def generate_synthetic_6month(
    output_basename: str = "dataset/synthetic_6months",
    max_records: int = 180,
) -> None:
    """Generate a clean 6-month synthetic dataset covering 2024-01-01 to 2024-06-30."""
    start_dt = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    records = []

    topics = [
        ("Cyclone Alpha forms in Indian Ocean", "cyclone", "Arabian Sea", "A tropical cyclone formed off the coast on Day {day}."),
        ("Heavy rainfall causes flood in coastal city", "flood", "Kochi", " torrential rains caused severe flooding in low-lying areas."),
        ("Parliament passes new climate legislation", "election", "New York", "Lawmakers voted unanimously on key environmental reform."),
        ("Earthquake magnitude 6.4 strikes region", "earthquake", "Japan", "A powerful earthquake rattled coastal communities."),
        ("Wildfire breaks out near national park", "wildfire", "California", "Emergency crews deployed to contain a rapidly spreading wildfire."),
        ("Protest march held in capital city", "protest", "London", "Thousands gathered for a peaceful demonstration on social reform."),
    ]

    for day_idx in range(max_records):
        cur_dt = start_dt + timedelta(days=day_idx)
        seendate = cur_dt.strftime("%Y%m%dT%H%M%SZ")
        title_tmpl, trigger, loc, text_tmpl = topics[day_idx % len(topics)]

        title = f"{title_tmpl} (Month {(day_idx//30)+1}, Day {(day_idx%30)+1})"
        text = (
            f"On {cur_dt.strftime('%Y-%m-%d')}, {text_tmpl.format(day=day_idx+1)} "
            f"Local authorities in {loc} issued emergency updates regarding the {trigger} situation. "
            f"The response team confirmed ongoing monitoring efforts across the region."
        )

        records.append({
            "title": title,
            "url": f"https://example.org/news/2024/{day_idx+1}",
            "seendate": seendate,
            "domain": "example.org",
            "language": "English",
            "text": text,
        })

    out_parquet = f"{output_basename}.parquet"
    out_jsonl = f"{output_basename}.jsonl"

    import pandas as pd
    df = pd.DataFrame(records)
    df.to_parquet(out_parquet, index=False)
    df.to_json(out_jsonl, orient="records", lines=True, force_ascii=False)

    print("\n" + "=" * 60)
    print("SYNTHETIC 6-MONTH LOCAL DATASET CREATED SUCCESSFULLY")
    print("=" * 60)
    print(f"  Date range        : 2024-01-01 to 2024-06-30 (6 months)")
    print(f"  Article count     : {len(records):,}")
    print(f"  Parquet output    : {out_parquet}")
    print(f"  JSONL output      : {out_jsonl}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare a 6-month local dataset.")
    parser.add_argument("--start", type=str, default="2017-12-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, default="2018-05-31", help="End date YYYY-MM-DD")
    parser.add_argument("--max_records", type=int, default=None, help="Max records to extract")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic 6-month data")

    args = parser.parse_args()

    if args.synthetic:
        generate_synthetic_6month(max_records=args.max_records or 180)
    else:
        create_local_6month_slice(
            start_date=args.start,
            end_date=args.end,
            max_records=args.max_records,
        )
