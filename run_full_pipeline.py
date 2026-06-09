import argparse
import json
import os
import sys

# Reconfigure standard output streams to use UTF-8 to prevent encoding crashes on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Ensure root directory is in python path so `import ingestion.*` works.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from embeddings.embedder import EventEmbedder
from extraction.event_detector import EventDetector
from extraction.flan_summarizer import FlanSummarizer
from extraction.ner import NERExtractor
from extraction.relation_extractor import RelationExtractor
from extraction.timeml_extractor import TimeMLExtractor
from ingestion.article_extractor import extract_article
from ingestion.gdelt_downloader import fetch_gdelt_news
from ingestion.geo_enricher import GeoEnricher
from preprocessing.cleaner import TextCleaner
from preprocessing.sentiment_analyzer import SentimentAnalyzer
from preprocessing.timestamp_normalizer import TimestampNormalizer
from preprocessing.tokenizer import SentenceTokenizer


RAW_OUTPUT_PATH = "data/raw/raw_articles.jsonl"
PROCESSED_OUTPUT_PATH = "data/processed/processed_articles.jsonl"

FULL_PIPELINE_OUTPUT_PATH = "outputs/full_pipeline.jsonl"
# Graph-ready JSONL output consumed by temporal_graph/; kept as a stable contract.
EVENTS_OUTPUT_PATH = "outputs/events.jsonl"


def _ensure_parent_dirs() -> None:
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _write_jsonl_line(f, record: dict) -> None:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _build_processed_dataset(max_records: int, query: str) -> list[dict]:
    print("\nFetching news from GDELT...\n")
    news = fetch_gdelt_news(query=query, max_records=max_records)
    articles = news.get("articles", [])
    print(f"Found {len(articles)} articles\n")

    processed_records: list[dict] = []

    with open(RAW_OUTPUT_PATH, "w", encoding="utf-8") as raw_file, open(
        PROCESSED_OUTPUT_PATH, "w", encoding="utf-8"
    ) as processed_file:
        for idx, article in enumerate(articles, start=1):
            print("=" * 80)
            print(f"Article {idx}")

            title = article.get("title", "No Title")
            url = article.get("url", "")

            text = article.get("text")
            if text:
                print("✅ Using cached text")
            else:
                text = extract_article(url)
                if text:
                    print("✅ Extraction success")

            if not text:
                print("❌ Extraction failed")
                continue

            published = article.get("seendate", "")
            source = article.get("domain", "")
            language = article.get("language", "")

            _write_jsonl_line(
                raw_file,
                {
                    "title": title,
                    "url": url,
                    "published": published,
                    "source": source,
                    "language": language,
                    "text": text,
                },
            )

            clean_text = TextCleaner.clean_text(text)
            sentences = SentenceTokenizer.split_sentences(clean_text)

            processed_record = {
                "title": title,
                "url": url,
                "published": published,
                "source": source,
                "language": language,
                "clean_text": clean_text,
                "sentences": sentences,
            }
            _write_jsonl_line(processed_file, processed_record)
            processed_records.append(processed_record)

    print("\nProcessed dataset saved to:")
    print(PROCESSED_OUTPUT_PATH)
    return processed_records


def build_full_pipeline_records(processed_records: list[dict]) -> list[dict]:
    embedder = EventEmbedder(model_name="minilm")

    full_records: list[dict] = []
    for rec_idx, article in enumerate(processed_records, start=1):
        print("=" * 80)
        print(f"Event extraction {rec_idx}/{len(processed_records)}")

        title = article.get("title", "No Title")
        url = article.get("url", "")
        source = article.get("source", "")
        language = article.get("language", "")
        published_raw = article.get("published", "") or ""
        published_iso = TimestampNormalizer.normalize(published_raw) if published_raw else ""
        clean_text = article.get("clean_text", "") or ""
        sentences = article.get("sentences", []) or []

        # 1) SLM sentiment
        sentiment = SentimentAnalyzer.analyze(clean_text)

        # 2) Entities (spaCy)
        entities = NERExtractor.extract_entities(clean_text)

        # 3) Event triggers (keyword trigger detection)
        events = EventDetector.detect_events(clean_text)

        # 4) Temporal expressions (TimeML/TIMEX3-like)
        timeml_dates = TimeMLExtractor.extract(clean_text)

        # 5) Event-entity binding
        event_objects = RelationExtractor.build_event_objects(events, entities)

        # 6) Enrichment (geo + summary) + context embeddings
        for event_obj in event_objects:
            locations = event_obj.get("locations", [])
            event_obj["geo"] = GeoEnricher.enrich_locations(locations)
            event_obj["summary"] = FlanSummarizer.summarize_event(event_obj)

        title_embedding = embedder.encode(title)
        context_embeddings = [embedder.encode_event_context(e) for e in event_objects]

        full_records.append(
            {
                "title": title,
                "url": url,
                "source": source,
                "language": language,
                "published_raw": published_raw,
                "published_iso": published_iso,
                "sentences": sentences,
                "sentiment": sentiment,
                "entities": entities,
                "timeml_dates": timeml_dates,
                "event_objects": event_objects,
                "title_embedding": title_embedding,
                "context_embeddings": context_embeddings,
            }
        )

    return full_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: ingest -> extract events -> write graph-ready JSONL."
    )
    parser.add_argument("--max_records", type=int, default=5)
    parser.add_argument(
        "--query",
        type=str,
        default="earthquake sourcelang:English",
        help="GDELT v2 query (artlist mode).",
    )
    parser.add_argument(
        "--force_rebuild_processed",
        action="store_true",
        help="Re-run ingestion + preprocessing even if processed_articles.jsonl exists.",
    )
    args = parser.parse_args()

    _ensure_parent_dirs()

    processed_records: list[dict]
    if os.path.exists(PROCESSED_OUTPUT_PATH) and not args.force_rebuild_processed:
        print(f"Loading processed dataset from: {PROCESSED_OUTPUT_PATH}")
        processed_records = _read_jsonl(PROCESSED_OUTPUT_PATH)
    else:
        processed_records = _build_processed_dataset(
            max_records=args.max_records, query=args.query
        )

    if not processed_records:
        raise SystemExit("No processed articles found; aborting.")

    records = build_full_pipeline_records(processed_records)

    # Write both: README contract (`full_pipeline.jsonl`) + Member-2 contract (`events.jsonl`).
    with open(FULL_PIPELINE_OUTPUT_PATH, "w", encoding="utf-8") as full_f, open(
        EVENTS_OUTPUT_PATH, "w", encoding="utf-8"
    ) as events_f:
        for r in records:
            _write_jsonl_line(full_f, r)
            _write_jsonl_line(events_f, r)

    print("\nDone.")
    print(f"Wrote: {FULL_PIPELINE_OUTPUT_PATH}")
    print(f"Wrote: {EVENTS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()

