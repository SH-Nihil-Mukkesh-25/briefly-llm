"""
ingestion/providers.py
======================
Provider-based ingestion abstraction for the GraphRAG pipeline.

Two ingestion modes:
  * **LocalDatasetProvider** — reads an uploaded Parquet / JSONL file.
    Never contacts GDELT.
  * **GDELTIngestionProvider** — fetches from the GDELT v2 API and
    extracts article text via ``trafilatura``.

Both return the same ``list[RawArticle]`` shape so that the downstream
pipeline (preprocessing → extraction → embedding → graph) is completely
source-agnostic.

Design notes
------------
* This module intentionally does NOT do preprocessing (cleaning,
  tokenisation, sentiment).  It only *fetches* raw articles.
  Preprocessing is a separate stage owned by ``run_full_pipeline.py``.
* The shared ``RawArticle`` TypedDict documents the contract between
  providers and the rest of the pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypedDict


# ──────────────────────────────────────────────────────────────────────
# Shared document contract
# ──────────────────────────────────────────────────────────────────────

class RawArticle(TypedDict):
    """Shape returned by every ingestion provider.

    All downstream code (preprocessing, extraction, embedding) expects
    exactly these keys.
    """

    title: str
    url: str
    published: str       # ISO-ish date string
    source: str          # domain / source name
    language: str
    text: str            # full body text


# ──────────────────────────────────────────────────────────────────────
# Abstract base
# ──────────────────────────────────────────────────────────────────────

class BaseIngestionProvider(ABC):
    """Common interface for all ingestion providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name (e.g. ``'Local Dataset'``)."""
        ...

    @abstractmethod
    def ingest(self) -> list[RawArticle]:
        """Fetch / load articles and return them in the shared format.

        Must never return ``None``.  Returns an empty list if no
        articles were found.
        """
        ...


# ──────────────────────────────────────────────────────────────────────
# Local Dataset provider
# ──────────────────────────────────────────────────────────────────────

class LocalDatasetProvider(BaseIngestionProvider):
    """Reads articles from a local Parquet or JSONL file.

    Never contacts GDELT or any external service.
    """

    def __init__(
        self,
        path: str,
        max_records: int = 5,
        start_date: str | None = None,
        end_date: str | None = None,
        language: str = "English",
    ) -> None:
        self._path = path
        self._max_records = max_records if (max_records is not None and max_records > 0) else None
        self._start_date = start_date
        self._end_date = end_date
        self._language = language

    @property
    def name(self) -> str:
        return "Local Dataset"

    def ingest(self) -> list[RawArticle]:
        from ingestion.local_dataset_loader import load_local_dataset

        result = load_local_dataset(
            path=self._path,
            max_records=self._max_records,
            start_date=self._start_date,
            end_date=self._end_date,
            language=self._language,
        )

        articles: list[RawArticle] = []
        for a in result.get("articles", []):
            articles.append(
                RawArticle(
                    title=a.get("title", "No Title"),
                    url=a.get("url", ""),
                    published=a.get("seendate", ""),
                    source=a.get("domain", ""),
                    language=a.get("language", "English"),
                    text=a.get("text", "").strip(),
                )
            )
        return articles


# ──────────────────────────────────────────────────────────────────────
# GDELT provider
# ──────────────────────────────────────────────────────────────────────

class GDELTIngestionProvider(BaseIngestionProvider):
    """Fetches articles from the GDELT v2 API.

    Uses ``fetch_gdelt_news()`` for the API call and
    ``extract_article()`` (trafilatura) for articles that don't include
    full body text.
    """

    def __init__(
        self,
        query: str = "earthquake sourcelang:English",
        max_records: int = 5,
    ) -> None:
        self._query = query
        self._max_records = max_records

    @property
    def name(self) -> str:
        return "GDELT"

    def ingest(self) -> list[RawArticle]:
        from ingestion.gdelt_downloader import fetch_gdelt_news
        from ingestion.article_extractor import extract_article

        print(f"\nFetching news from GDELT (query={self._query!r})…\n")
        news = fetch_gdelt_news(
            query=self._query,
            max_records=self._max_records,
        )

        raw_articles = news.get("articles", [])
        print(f"Found {len(raw_articles)} articles from GDELT\n")

        articles: list[RawArticle] = []
        for idx, a in enumerate(raw_articles, 1):
            title = a.get("title", "No Title")
            url = a.get("url", "")

            text = a.get("text", "")
            if text:
                print(f"Article {idx}: [OK] Using cached text")
            else:
                text = extract_article(url) or ""
                if text:
                    print(f"Article {idx}: [OK] Extraction success")
                else:
                    print(f"Article {idx}: [SKIP] Extraction failed -- skipping")
                    continue

            articles.append(
                RawArticle(
                    title=title,
                    url=url,
                    published=a.get("seendate", ""),
                    source=a.get("domain", ""),
                    language=a.get("language", ""),
                    text=text.strip(),
                )
            )

        return articles
