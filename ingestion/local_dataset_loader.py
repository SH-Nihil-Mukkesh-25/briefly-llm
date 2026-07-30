"""
ingestion/local_dataset_loader.py
===================================
Generic loader for local news datasets (Parquet or JSONL).

Returns the same ``{"articles": [...]}`` dict that ``fetch_gdelt_news()``
returns, so the rest of the pipeline is completely unchanged.

Supported formats
-----------------
* ``.parquet``  — columnar, fast, recommended (output of download_cc_news.py)
* ``.jsonl``    — one JSON object per line (fallback / custom datasets)

Expected schema (any dataset you load must have these columns / keys):

    title     str   Article headline
    url       str   Original article URL
    seendate  str   GDELT-format timestamp  YYYYMMDDTHHMMSSZ
                    OR any date string parseable by dateutil
    domain    str   Source domain (e.g. bbc.com)
    language  str   Language string (e.g. "English")
    text      str   Full article body text

Usage Example
-------------
>>> from ingestion.local_dataset_loader import load_local_dataset
>>> result = load_local_dataset(
...     path="dataset/cc_news.parquet",
...     max_records=200,
...     start_date="2019-01-01",
...     end_date="2019-12-31",
...     language="English",
... )
>>> articles = result["articles"]   # same shape as fetch_gdelt_news() output
>>> print(len(articles))
200
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Optional


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_date(date_str: str) -> Optional[datetime]:
    """Parse a date string to a timezone-aware datetime, or None on failure."""
    if not date_str:
        return None
    try:
        if len(date_str) >= 8 and date_str[:8].isdigit():
            y, m, d = int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8])
            return datetime(y, m, d, tzinfo=timezone.utc)
    except Exception:
        pass
    try:
        from dateutil import parser as _dp
        dt = _dp.parse(date_str, default=datetime(2000, 1, 1))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _row_to_article(row: dict) -> dict:
    """
    Normalise a dataset row into the article shape expected by the pipeline.
    Mirrors the keys returned by ``fetch_gdelt_news()``.
    """
    return {
        "title":    str(row.get("title",    "") or "").strip(),
        "url":      str(row.get("url",      "") or "").strip(),
        "seendate": str(row.get("seendate", "") or row.get("date", "") or "").strip(),
        "domain":   str(row.get("domain",   "") or "").strip(),
        "language": str(row.get("language", "") or "English").strip(),
        "text":     str(row.get("text",     "") or "").strip(),
    }



# ---------------------------------------------------------------------------
# Loaders by format
# ---------------------------------------------------------------------------

def _load_parquet(path: str) -> list[dict]:
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(path, use_threads=False)
        return table.to_pandas().to_dict(orient="records")
    except Exception:
        import pandas as pd
        df = pd.read_parquet(path)
        return df.to_dict(orient="records")


def _load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_local_dataset(
    path: str,
    max_records: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    language: Optional[str] = "English",
) -> dict:
    """
    Load a local news dataset from a Parquet or JSONL file.

    Returns ``{"articles": [...]}`` — the same contract as
    ``fetch_gdelt_news()`` so the rest of the pipeline is unchanged.

    Parameters
    ----------
    path : str
        Path to the dataset file (``.parquet`` or ``.jsonl``).
    max_records : int | None
        Maximum number of articles to return after filtering.
        ``None`` means return all matching articles.
    start_date : str | None
        ISO date string ``"YYYY-MM-DD"``.  Articles published before this
        date are excluded.  ``None`` = no lower bound.
    end_date : str | None
        ISO date string ``"YYYY-MM-DD"``.  Articles published after this
        date are excluded.  ``None`` = no upper bound.
    language : str | None
        Language filter (case-insensitive).  ``"English"`` by default.
        Pass ``None`` to keep articles in all languages.

    Returns
    -------
    dict
        ``{"articles": [{"title": ..., "url": ..., "seendate": ...,
        "domain": ..., "language": ..., "text": ...}, ...]}``

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file extension is not ``.parquet`` or ``.jsonl``.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Local dataset not found: {path}\n"
            "Run:  python dataset/download_cc_news.py"
        )

    ext = os.path.splitext(path)[1].lower()
    if ext == ".parquet":
        raw_rows = _load_parquet(path)
    elif ext in (".jsonl", ".json"):
        raw_rows = _load_jsonl(path)
    else:
        raise ValueError(f"Unsupported file format: {ext!r}. Use .parquet or .jsonl")

    print(f"[LocalDataset] Loaded {len(raw_rows):,} raw records from {path}")

    # --- Parse date bounds ---
    dt_start = (
        datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        if start_date else None
    )
    dt_end = (
        datetime.fromisoformat(f"{end_date}T23:59:59").replace(tzinfo=timezone.utc)
        if end_date and len(end_date) == 10 else (
            datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc) if end_date else None
        )
    )

    lang_lower = language.lower() if language else None

    articles: list[dict] = []
    for row in raw_rows:
        article = _row_to_article(row)

        # --- Language filter ---
        if lang_lower and article["language"].lower() != lang_lower:
            continue

        # --- Date filter ---
        if dt_start or dt_end:
            dt = _parse_date(article["seendate"])
            if dt is None:
                continue
            if dt_start and dt < dt_start:
                continue
            if dt_end and dt > dt_end:
                continue

        # --- Drop empty articles ---
        if not article["title"] or not article["text"] or len(article["text"]) < 50:
            continue

        articles.append(article)

        if max_records is not None and max_records > 0 and len(articles) >= max_records:
            break

    print(
        f"[LocalDataset] {len(articles):,} articles after filters "
        f"(language={language!r}, start={start_date}, end={end_date}, "
        f"max={max_records})"
    )
    return {"articles": articles}


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "dataset/cc_news.parquet"
    result = load_local_dataset(path, max_records=5)
    for i, a in enumerate(result["articles"], 1):
        print(f"\n--- Article {i} ---")
        print(f"Title   : {a['title']}")
        print(f"Domain  : {a['domain']}")
        print(f"Date    : {a['seendate']}")
        print(f"Text    : {a['text'][:120]}…")
