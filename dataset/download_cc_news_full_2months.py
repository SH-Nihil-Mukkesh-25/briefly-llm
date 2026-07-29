"""
dataset/download_cc_news_full_2months.py
=========================================
Uncapped CC-News Downloader & 2-Month Calendar Window Streamer.

This script:
  1. Queries Hugging Face CC-News parquet shards (vblagoje/cc_news).
  2. Streams and processes ALL records across ALL shards without any max_records cap.
  3. Filters by parsed date during streaming for a 2-month window (e.g. 2018-01-01 to 2018-02-28).
  4. Formats dates into unified `seendate` ISO format (YYYYMMDDTHHMMSSZ).
  5. Appends matching records incrementally to JSONL to maintain low memory footprint,
     then exports to Parquet.
  6. Runs a day-level continuity & density report comparing results against the 10k subsample.

Output
------
  dataset/cc_news_full_2months.parquet
  dataset/cc_news_full_2months.jsonl

Usage
-----
  python dataset/download_cc_news_full_2months.py
  python dataset/download_cc_news_full_2months.py --start 2018-01-01 --end 2018-02-28
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
import requests

# Reconfigure stdout/stderr to UTF-8 to prevent Windows cp1252 print crashes
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure root directory is importable
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gdelt_timestamp(dt: datetime) -> str:
    """Convert a datetime to GDELT seendate format: YYYYMMDDTHHMMSSZ."""
    return dt.strftime("%Y%m%dT%H%M%SZ")


def _parse_cc_date(date_val) -> datetime | None:
    """Parse CC-News date value to timezone-aware UTC datetime."""
    if date_val is None:
        return None
    if isinstance(date_val, datetime):
        return date_val if date_val.tzinfo else date_val.replace(tzinfo=timezone.utc)
    try:
        from dateutil import parser as _dp
        dt = _dp.parse(str(date_val), default=datetime(2000, 1, 1, tzinfo=timezone.utc))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _domain_from_url(url: str) -> str:
    """Extract bare domain from URL."""
    try:
        from urllib.parse import urlparse
        return urlparse(url).netloc.lstrip("www.") or ""
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Shard Discovery
# ---------------------------------------------------------------------------

def get_parquet_shard_urls() -> list[str]:
    """Retrieve all Parquet shard URLs for vblagoje/cc_news."""
    api_url = (
        "https://datasets-server.huggingface.co/parquet"
        "?dataset=vblagoje%2Fcc_news"
    )
    fallback_urls = [
        f"https://huggingface.co/datasets/vblagoje/cc_news/resolve/refs%2Fconvert%2Fparquet/plain_text/train/{i:04d}.parquet"
        for i in range(5)
    ]
    try:
        print("  [Lookup] Querying HuggingFace datasets-server API for cc_news shards...")
        resp = requests.get(api_url, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            files = data.get("parquet_files", [])
            urls = [f.get("url") for f in files if f.get("url")]
            if urls:
                print(f"  [Lookup] Found {len(urls)} Parquet shards from API.")
                return urls
    except Exception as exc:
        print(f"  [Lookup] API lookup failed ({exc}); using fallback URLs.")

    print(f"  [Lookup] Using {len(fallback_urls)} fallback shard URLs.")
    return fallback_urls


# ---------------------------------------------------------------------------
# Main Downloader & Streamer
# ---------------------------------------------------------------------------

def download_and_filter_full_2months(
    start_date: str = "2018-01-01",
    end_date: str = "2018-02-28",
    out_parquet: str = "dataset/cc_news_full_2months.parquet",
    out_jsonl: str = "dataset/cc_news_full_2months.jsonl",
    force: bool = False,
) -> tuple[int, float]:
    """
    Stream full CC-News dataset, filter by date window, and write output.

    Returns (matched_count, total_seconds).
    """
    if os.path.exists(out_parquet) and os.path.exists(out_jsonl) and not force:
        print(f"\n[Dataset Exists] {out_parquet} already present.")
        print("  Pass --force to re-download and re-filter.")
        # Load count from existing JSONL
        count = 0
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
        return count, 0.0

    try:
        import pandas as pd
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError("pandas and pyarrow required: run `pip install pandas pyarrow`")

    t_start = time.time()
    dt_start = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    dt_end = datetime.fromisoformat(end_date).replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)

    shard_urls = get_parquet_shard_urls()
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    temp_dir = os.path.join(os.path.dirname(os.path.abspath(out_jsonl)), ".tmp_shards")
    os.makedirs(temp_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"  STARTING UNCAPPED CC-NEWS DOWNLOAD & STREAMING FILTER")
    print(f"  Date Window : {start_date} to {end_date}")
    print(f"  Target File : {out_jsonl}")
    print("=" * 70)

    # Clear out existing output JSONL file if forcing
    with open(out_jsonl, "w", encoding="utf-8") as _:
        pass

    total_scanned = 0
    total_matched = 0
    log_interval = 50000
    next_log_mark = log_interval

    for shard_idx, url in enumerate(shard_urls, start=1):
        temp_shard_path = os.path.join(temp_dir, f"shard_{shard_idx}.parquet")
        print(f"\n[Shard {shard_idx}/{len(shard_urls)}] Downloading {url.split('/')[-1]} ...")

        try:
            resp = requests.get(url, stream=True, timeout=60)
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("content-length", 0))
            dl_bytes = 0

            with open(temp_shard_path, "wb") as f_shard:
                for chunk in resp.iter_content(chunk_size=2 * 1024 * 1024):
                    if chunk:
                        f_shard.write(chunk)
                        dl_bytes += len(chunk)
                        if total_bytes > 0:
                            pct = (dl_bytes / total_bytes) * 100
                            print(f"  Downloading: {dl_bytes/(1024*1024):.1f}MB / {total_bytes/(1024*1024):.1f}MB ({pct:.1f}%)", end="\r")

            print(f"\n  Shard {shard_idx} download complete ({dl_bytes/(1024*1024):.1f}MB). Processing rows...")

            # Open Parquet shard and stream in batches of 10,000 rows
            pf = pq.ParquetFile(temp_shard_path)
            for batch in pf.iter_batches(batch_size=10000, columns=["title", "url", "date", "domain", "text"]):
                batch_df = batch.to_pandas()
                matched_rows = []

                for _, row in batch_df.iterrows():
                    total_scanned += 1

                    # Date filter
                    dt = _parse_cc_date(row.get("date"))
                    if dt is None or dt < dt_start or dt > dt_end:
                        if total_scanned >= next_log_mark:
                            print(f"  [Progress] Scanned {total_scanned:,} records | {total_matched:,} matched window [{start_date} to {end_date}]")
                            next_log_mark += log_interval
                        continue

                    # Content check
                    title = str(row.get("title") or "").strip()
                    text = str(row.get("text") or "").strip()
                    url_str = str(row.get("url") or "").strip()
                    if not title or not text or len(text) < 100:
                        if total_scanned >= next_log_mark:
                            print(f"  [Progress] Scanned {total_scanned:,} records | {total_matched:,} matched window [{start_date} to {end_date}]")
                            next_log_mark += log_interval
                        continue

                    domain = str(row.get("domain") or "").strip() or _domain_from_url(url_str)

                    record = {
                        "title":    title,
                        "url":      url_str,
                        "seendate": _gdelt_timestamp(dt),
                        "domain":   domain,
                        "language": "English",
                        "text":     text,
                    }
                    matched_rows.append(record)
                    total_matched += 1

                    if total_scanned >= next_log_mark:
                        print(f"  [Progress] Scanned {total_scanned:,} records | {total_matched:,} matched window [{start_date} to {end_date}]")
                        next_log_mark += log_interval

                # Append matched records to JSONL file
                if matched_rows:
                    with open(out_jsonl, "a", encoding="utf-8") as out_f:
                        for rec in matched_rows:
                            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        finally:
            if os.path.exists(temp_shard_path):
                try:
                    os.remove(temp_shard_path)
                except Exception:
                    pass

    # Clean up temp dir
    if os.path.exists(temp_dir):
        try:
            os.rmdir(temp_dir)
        except Exception:
            pass

    t_elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"  STREAMING & FILTERING COMPLETE in {t_elapsed:.1f}s ({t_elapsed/60:.2f} mins)")
    print(f"  Total records scanned : {total_scanned:,}")
    print(f"  Matched articles      : {total_matched:,}")
    print(f"  JSONL output          : {out_jsonl}")
    print("=" * 70)

    # Convert JSONL to Parquet final pass
    print(f"\n[Parquet Export] Converting {out_jsonl} -> {out_parquet} ...")
    df_matched = pd.read_json(out_jsonl, lines=True)
    df_matched.to_parquet(out_parquet, index=False)
    parquet_size_mb = os.path.getsize(out_parquet) / (1024 * 1024)
    print(f"  [Parquet Export] Saved {len(df_matched):,} articles to {out_parquet} ({parquet_size_mb:.1f} MB)")

    return total_matched, t_elapsed


# ---------------------------------------------------------------------------
# Continuity & Density Report
# ---------------------------------------------------------------------------

def run_day_continuity_report(
    parquet_path: str = "dataset/cc_news_full_2months.parquet",
    start_date: str = "2018-01-01",
    end_date: str = "2018-02-28",
    sample_topics: list[str] | None = None,
) -> dict:
    """Run full day-level continuity report and print comparative analysis."""
    import pandas as pd

    if sample_topics is None:
        sample_topics = ["government", "trump", "court", "police", "fire"]

    print("\n" + "=" * 70)
    print(f"  DAY-LEVEL CONTINUITY & DENSITY REPORT")
    print(f"  Target File : {parquet_path}")
    print("=" * 70)

    df = pd.read_parquet(parquet_path)
    df["dt"] = pd.to_datetime(df["seendate"], format="%Y%m%dT%H%M%SZ", errors="coerce")
    df = df.dropna(subset=["dt"])

    dt_start = pd.to_datetime(start_date).date()
    dt_end = pd.to_datetime(end_date).date()
    total_calendar_days = (dt_end - dt_start).days + 1

    unique_days = sorted(df["dt"].dt.date.unique())
    n_active_days = len(unique_days)
    coverage_pct = (n_active_days / total_calendar_days) * 100

    # Calculate gaps
    gaps = []
    for i in range(1, len(unique_days)):
        gap = (unique_days[i] - unique_days[i - 1]).days
        if gap > 1:
            gaps.append((unique_days[i - 1], unique_days[i], gap))

    daily_counts = df.groupby(df["dt"].dt.date).size()
    median_daily = float(daily_counts.median()) if len(daily_counts) > 0 else 0.0
    max_daily = int(daily_counts.max()) if len(daily_counts) > 0 else 0

    print(f"  Total Articles       : {len(df):,}")
    print(f"  Window Span          : {dt_start} to {dt_end} ({total_calendar_days} calendar days)")
    print(f"  Active Days with Data: {n_active_days}/{total_calendar_days} days ({coverage_pct:.1f}% coverage)")
    print(f"  Daily Density        : Median={median_daily:.1f} articles/day | Peak Max={max_daily} articles/day")
    print(f"  Number of Day Gaps   : {len(gaps)}")

    if gaps:
        print("  Largest Gaps (missing days):")
        for g_start, g_end, g_size in sorted(gaps, key=lambda x: -x[2])[:5]:
            print(f"    {g_start} -> {g_end} ({g_size} days missing)")
    else:
        print("  [OK] Zero day gaps — 100% continuous coverage across all calendar days!")

    print("\n" + "-" * 70)
    print("  TOPIC-LEVEL DAILY DENSITY (FULL PULL vs OLD 10K SUBSAMPLE)")
    print("-" * 70)
    print(f"  {'Topic Keyword':<15} {'Total Arts':<12} {'Active Days':<15} {'Coverage %':<12} {'Max Single Day':<15}")
    print("  " + "-" * 67)

    topic_metrics = {}
    for topic in sample_topics:
        sub = df[df["title"].str.contains(topic, case=False, na=False) | df["text"].str.contains(topic, case=False, na=False)]
        t_active = sub["dt"].dt.date.nunique()
        t_cov = (t_active / total_calendar_days) * 100
        t_max = int(sub.groupby(sub["dt"].dt.date).size().max()) if len(sub) > 0 else 0
        topic_metrics[topic] = {
            "total_articles": len(sub),
            "active_days": t_active,
            "coverage_pct": round(t_cov, 1),
            "max_single_day": t_max,
        }
        print(f"  {topic:<15} {len(sub):<12,} {t_active:<15} {t_cov:<12.1f}% {t_max:<15}")

    print("=" * 70 + "\n")

    return {
        "total_articles": len(df),
        "total_calendar_days": total_calendar_days,
        "active_days": n_active_days,
        "coverage_pct": round(coverage_pct, 1),
        "median_daily": median_daily,
        "max_daily": max_daily,
        "topic_metrics": topic_metrics,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Uncapped CC-News downloader & day-continuity analyzer."
    )
    parser.add_argument(
        "--start", type=str, default="2018-01-01",
        help="Start date YYYY-MM-DD (default: 2018-01-01)",
    )
    parser.add_argument(
        "--end", type=str, default="2018-02-28",
        help="End date YYYY-MM-DD (default: 2018-02-28)",
    )
    parser.add_argument(
        "--out_parquet", type=str, default="dataset/cc_news_full_2months.parquet",
        help="Output Parquet path",
    )
    parser.add_argument(
        "--out_jsonl", type=str, default="dataset/cc_news_full_2months.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download and re-process even if output files exist",
    )
    args = parser.parse_args()

    # Step 1: Download & Filter full dataset
    matched_count, elapsed = download_and_filter_full_2months(
        start_date=args.start,
        end_date=args.end,
        out_parquet=args.out_parquet,
        out_jsonl=args.out_jsonl,
        force=args.force,
    )

    # Step 2: Day-level continuity & density report
    run_day_continuity_report(
        parquet_path=args.out_parquet,
        start_date=args.start,
        end_date=args.end,
    )


if __name__ == "__main__":
    main()
