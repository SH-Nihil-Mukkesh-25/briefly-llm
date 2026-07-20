"""
dataset/download_cc_news.py
============================
One-time script to download a sample of CC-News from HuggingFace and save
it locally as a Parquet file.

After running this script once, the pipeline never contacts HuggingFace again.

NO keyword filtering is applied here.  The existing EventDetector in the
pipeline decides which articles contain events.  Pre-filtering would
introduce selection bias and undermine the research paper's evaluation.

This script downloads CC-News Parquet files directly via HTTP requests to
bypass the HuggingFace datasets library (avoiding xxhash DLL load blocks).

Usage
-----
# 100,000 random English articles (default)
python dataset/download_cc_news.py

# Custom count
python dataset/download_cc_news.py --max_articles 50000

# Date-bounded slice (reproducible)
python dataset/download_cc_news.py --max_articles 100000 --start_date 2019-01-01 --end_date 2020-12-31

# Force re-download even if file already exists
python dataset/download_cc_news.py --force

Output
------
dataset/cc_news.parquet   (columnar, fast to read)

Schema
------
title     | str  — article headline
url       | str  — original article URL
seendate  | str  — GDELT-format timestamp: YYYYMMDDTHHMMSSZ
domain    | str  — source domain (e.g. bbc.com)
language  | str  — always "English" for CC-News
text      | str  — full article body text
"""

from __future__ import annotations

import argparse
import os
import sys
import requests
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gdelt_timestamp(dt: datetime) -> str:
    """Convert a datetime to GDELT seendate format: YYYYMMDDTHHMMSSZ."""
    return dt.strftime("%Y%m%dT%H%M%SZ")


def _parse_cc_date(date_val) -> datetime | None:
    """
    Parse a CC-News date value (string or datetime) into a timezone-aware
    datetime.  Returns None if parsing fails.
    """
    if date_val is None:
        return None
    if isinstance(date_val, datetime):
        return date_val if date_val.tzinfo else date_val.replace(tzinfo=timezone.utc)
    try:
        from dateutil import parser as _dp
        return _dp.parse(str(date_val), default=datetime(2000, 1, 1, tzinfo=timezone.utc))
    except Exception:
        return None


def _domain_from_url(url: str) -> str:
    """Extract bare domain from a URL string."""
    try:
        from urllib.parse import urlparse
        return urlparse(url).netloc.lstrip("www.") or ""
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Main download function
# ---------------------------------------------------------------------------

def download_cc_news(
    output_path: str = "dataset/cc_news.parquet",
    max_articles: int = 100000,
    start_date: str | None = None,
    end_date: str | None = None,
    force: bool = False,
) -> None:
    """
    Stream/Download CC-News from HuggingFace parquet mirror directly, apply
    an optional date window, collect `max_articles` English articles, and save as Parquet.

    Parameters
    ----------
    output_path : str
        Destination Parquet file path.
    max_articles : int
        Maximum number of articles to collect.
    start_date : str | None
        ISO date string ``"YYYY-MM-DD"`` — keep articles on/after this date.
    end_date : str | None
        ISO date string ``"YYYY-MM-DD"`` — keep articles on/before this date.
    force : bool
        Re-download even if ``output_path`` already exists.
    """
    if os.path.exists(output_path) and not force:
        print(f"Dataset already exists: {output_path}")
        print("   Use --force to re-download.")
        return

    # Lazy imports so the module is importable without these packages.
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("Run: pip install pandas pyarrow")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Resolve the Parquet shard URL via the HuggingFace datasets-server API.
    # The old /api/datasets/.../parquet/... endpoint no longer works (returns 404).
    # We query the datasets-server to get the real URL, with a fallback.
    _DS_SERVER_URL = (
        "https://datasets-server.huggingface.co/parquet"
        "?dataset=vblagoje%2Fcc_news&config=plain_text&split=train"
    )
    _FALLBACK_PARQUET_URL = (
        "https://huggingface.co/datasets/vblagoje/cc_news/resolve/main"
        "/data/train-00000-of-00001.parquet"
    )

    parquet_url = None
    try:
        print("Resolving CC-News Parquet shard URL from HuggingFace datasets-server ...")
        meta_resp = requests.get(_DS_SERVER_URL, timeout=20)
        if meta_resp.status_code == 200:
            meta = meta_resp.json()
            parquet_files = meta.get("parquet_files", [])
            if parquet_files:
                parquet_url = parquet_files[0].get("url")
                print(f"   Resolved shard URL: {parquet_url}")
    except Exception as _e:
        print(f"   datasets-server lookup failed ({_e}); using fallback URL.")

    if not parquet_url:
        parquet_url = _FALLBACK_PARQUET_URL
        print(f"   Using fallback Parquet URL: {parquet_url}")

    temp_download_path = output_path + ".tmp"
    print(f"Downloading Parquet shard to {temp_download_path} ...")
    try:
        response = requests.get(parquet_url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(temp_download_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024): # 1MB chunks
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"   Downloaded {downloaded / (1024*1024):.1f}MB / {total_size / (1024*1024):.1f}MB ({percent:.1f}%)", end='\r')
                    else:
                        print(f"   Downloaded {downloaded / (1024*1024):.1f}MB", end='\r')
        print("\n   Download finished. Processing Parquet...")

        # Parse optional date bounds.
        dt_start = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc) if start_date else None
        dt_end   = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)   if end_date   else None

        print("   Filtering and sampling articles ...")
        # Load only necessary columns to keep memory usage low.
        df_raw = pd.read_parquet(temp_download_path, columns=["title", "url", "date", "domain", "text"])
        
        collected: list[dict] = []
        for _, row in df_raw.iterrows():
            # --- Date filter ---
            if dt_start or dt_end:
                dt = _parse_cc_date(row.get("date"))
                if dt is None:
                    continue
                if dt_start and dt < dt_start:
                    continue
                if dt_end and dt > dt_end:
                    continue

            # --- Content checks ---
            title = (row.get("title") or "").strip()
            text  = (row.get("text")  or "").strip()
            url   = (row.get("url")   or "").strip()
            if not title or not text or len(text) < 100:
                continue

            # --- Build record ---
            dt = _parse_cc_date(row.get("date")) or datetime(2000, 1, 1, tzinfo=timezone.utc)
            domain = row.get("domain") or _domain_from_url(url)

            collected.append({
                "title":    title,
                "url":      url,
                "seendate": _gdelt_timestamp(dt),
                "domain":   domain,
                "language": "English",
                "text":     text,
            })

            if len(collected) >= max_articles:
                break

        print(f"   Collected {len(collected):,} articles after filtering.\n")

        if not collected:
            raise RuntimeError("No articles collected. Try a wider date range or more articles.")

        # Save slice to final Parquet location
        df_sliced = pd.DataFrame(collected)
        df_sliced.to_parquet(output_path, index=False)
        size_mb = os.path.getsize(output_path) / 1_048_576
        print(f"Saved {len(df_sliced):,} articles to final location -> {output_path} ({size_mb:.1f} MB)")

    finally:
        if os.path.exists(temp_download_path):
            try:
                os.remove(temp_download_path)
                print("   Cleaned up temporary download file.")
            except Exception as e:
                print(f"   Warning: Could not remove temporary file {temp_download_path}: {e}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="One-time CC-News downloader for the briefly-llm pipeline."
    )
    p.add_argument(
        "--output", type=str, default="dataset/cc_news.parquet",
        help="Output Parquet file path (default: dataset/cc_news.parquet).",
    )
    p.add_argument(
        "--max_articles", type=int, default=100000,
        help="Number of articles to collect (default: 100000).",
    )
    p.add_argument(
        "--start_date", type=str, default=None,
        help="Keep articles on/after this date: YYYY-MM-DD.",
    )
    p.add_argument(
        "--end_date", type=str, default=None,
        help="Keep articles on/before this date: YYYY-MM-DD.",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Re-download even if the output file already exists.",
    )
    return p


if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()
    download_cc_news(
        output_path=args.output,
        max_articles=args.max_articles,
        start_date=args.start_date,
        end_date=args.end_date,
        force=args.force,
    )
