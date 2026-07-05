import argparse
import json
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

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
from ingestion.local_dataset_loader import load_local_dataset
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


def _build_processed_dataset_from_news(
    news: dict,
    max_records: int,
) -> list[dict]:
    """
    Process articles from a local dataset (already have full text).
    Skips ``trafilatura`` URL extraction — all text is already present.
    Writes the same ``RAW_OUTPUT_PATH`` and ``PROCESSED_OUTPUT_PATH`` files
    as ``_build_processed_dataset()`` so the rest of the pipeline is unchanged.
    """
    articles = news.get("articles", [])
    print(f"Found {len(articles)} articles in local dataset\n")

    processed_records: list[dict] = []

    with open(RAW_OUTPUT_PATH, "w", encoding="utf-8") as raw_file, open(
        PROCESSED_OUTPUT_PATH, "w", encoding="utf-8"
    ) as processed_file:
        for idx, article in enumerate(articles[:max_records], start=1):
            print("=" * 80)
            print(f"Article {idx}/{min(len(articles), max_records)}")

            title    = article.get("title",    "No Title")
            url      = article.get("url",      "")
            text     = article.get("text",     "").strip()
            published = article.get("seendate", "")
            source   = article.get("domain",   "")
            language = article.get("language", "English")

            if not text:
                print("❌ Empty text — skipping")
                continue

            print("✅ Local text")

            _write_jsonl_line(
                raw_file,
                {
                    "title":    title,
                    "url":      url,
                    "published": published,
                    "source":   source,
                    "language": language,
                    "text":     text,
                },
            )

            clean_text = TextCleaner.clean_text(text)
            sentences  = SentenceTokenizer.split_sentences(clean_text)

            processed_record = {
                "title":      title,
                "url":        url,
                "published":  published,
                "source":     source,
                "language":   language,
                "clean_text": clean_text,
                "sentences":  sentences,
            }
            _write_jsonl_line(processed_file, processed_record)
            processed_records.append(processed_record)

    print("\nProcessed dataset saved to:")
    print(PROCESSED_OUTPUT_PATH)
    return processed_records



def build_full_pipeline_records(processed_records: list[dict]) -> tuple[list[dict], float, float]:
    import time
    from utils.device import log_gpu_memory

    t_detect = 0.0
    t_embed = 0.0

    t0_init = time.time()
    embedder = EventEmbedder(model_name="minilm")
    t_embed += time.time() - t0_init

    log_gpu_memory("Pipeline Start")

    texts = [article.get("clean_text", "") or "" for article in processed_records]
    titles = [article.get("title", "No Title") or "" for article in processed_records]

    # 1) Pre-computed spaCy Docs (NER and TimeML)
    print("Processing spaCy docs in batch...")
    t0_spacy = time.time()
    from extraction.ner import _nlp, _SPACY_AVAILABLE
    if _SPACY_AVAILABLE and _nlp is not None:
        docs = list(_nlp.pipe(texts, batch_size=32))
    else:
        docs = [None] * len(texts)
    t_spacy = time.time() - t0_spacy
    t_detect += t_spacy
    log_gpu_memory("After spaCy Batch")

    # 2) Batch Sentiment Analysis
    print("Processing Sentiment Analysis in batch...")
    t0_sent = time.time()
    sentiments = SentimentAnalyzer.analyze_batch(texts, batch_size=32)
    t_sent = time.time() - t0_sent
    t_detect += t_sent
    log_gpu_memory("After Sentiment Batch")

    # 3) Event triggers, Temporal expressions, Relations, Geocoding
    print("Extracting event objects...")
    t0_extract = time.time()

    all_event_objects = []
    event_object_to_record_idx = []
    partial_records = []

    for idx, article in enumerate(processed_records):
        doc = docs[idx]
        clean_text = texts[idx]

        # Use pre-computed doc to bypass redundant spaCy runs
        entities = NERExtractor.extract_entities(doc if doc is not None else clean_text)
        events = EventDetector.detect_events(clean_text)
        timeml_dates = TimeMLExtractor.extract(doc if doc is not None else clean_text)

        event_objects = RelationExtractor.build_event_objects(events, entities)

        # OSM Geocoding (cached / rate-limited API but has offline bypass)
        for event_obj in event_objects:
            locations = event_obj.get("locations", [])
            event_obj["geo"] = GeoEnricher.enrich_locations(locations)

        all_event_objects.extend(event_objects)
        for _ in event_objects:
            event_object_to_record_idx.append(idx)

        partial_records.append({
            "title": titles[idx],
            "url": article.get("url", ""),
            "source": article.get("source", ""),
            "language": article.get("language", ""),
            "published_raw": article.get("published", "") or "",
            "published_iso": TimestampNormalizer.normalize(article.get("published", "")) if article.get("published") else "",
            "sentences": article.get("sentences", []) or [],
            "sentiment": sentiments[idx],
            "entities": entities,
            "timeml_dates": timeml_dates,
            "event_objects": event_objects,
        })

    t_extract = time.time() - t0_extract
    t_detect += t_extract

    # 4) Batch FLAN-T5 Event Summarization
    if all_event_objects:
        print(f"Generating summaries for {len(all_event_objects)} event objects in batch...")
        t0_summ = time.time()
        summaries = FlanSummarizer.summarize_event_batch(all_event_objects, batch_size=64)
        for event_obj, summary in zip(all_event_objects, summaries):
            event_obj["summary"] = summary
        t_summ = time.time() - t0_summ
        t_detect += t_summ
        log_gpu_memory("After Summarization Batch")

    # 5) Batch Embeddings (MiniLM)
    print("Generating embeddings in batch...")
    t0_emb_gen = time.time()

    title_embeddings = embedder.encode_batch(titles, batch_size=64)
    context_embeddings_flat = embedder.encode_event_contexts(all_event_objects, batch_size=64)

    record_to_context_embeddings = {i: [] for i in range(len(processed_records))}
    for event_idx, record_idx in enumerate(event_object_to_record_idx):
        record_to_context_embeddings[record_idx].append(context_embeddings_flat[event_idx])

    t_emb_gen = time.time() - t0_emb_gen
    t_embed += t_emb_gen
    log_gpu_memory("After Embeddings Batch")

    # Assemble full records
    full_records = []
    for idx, prec in enumerate(partial_records):
        full_records.append(
            {
                "title": prec["title"],
                "url": prec["url"],
                "source": prec["source"],
                "language": prec["language"],
                "published_raw": prec["published_raw"],
                "published_iso": prec["published_iso"],
                "sentences": prec["sentences"],
                "sentiment": prec["sentiment"],
                "entities": prec["entities"],
                "timeml_dates": prec["timeml_dates"],
                "event_objects": prec["event_objects"],
                "title_embedding": title_embeddings[idx],
                "context_embeddings": record_to_context_embeddings[idx],
            }
        )

    log_gpu_memory("Pipeline End")

    return full_records, t_detect, t_embed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: ingest -> extract events -> write graph-ready JSONL."
    )
    parser.add_argument("--max_records", type=int, default=5,
        help="Maximum articles to process (default: 5).")
    parser.add_argument(
        "--query",
        type=str,
        default="earthquake sourcelang:English",
        help="GDELT v2 query string. Ignored when --local_dataset is set.",
    )
    parser.add_argument(
        "--force_rebuild_processed",
        action="store_true",
        help="Re-run ingestion + preprocessing even if processed_articles.jsonl exists.",
    )
    # ---- Local dataset flags (bypass GDELT entirely) ----
    parser.add_argument(
        "--local_dataset",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to a local Parquet or JSONL dataset "
            "(e.g. dataset/cc_news.parquet). "
            "When set, GDELT is not contacted at all."
        ),
    )
    parser.add_argument(
        "--start_date",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Keep articles published on/after this date. Used with --local_dataset.",
    )
    parser.add_argument(
        "--end_date",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Keep articles published on/before this date. Used with --local_dataset.",
    )
    args = parser.parse_args()

    _ensure_parent_dirs()

    import time
    t0_pre = time.time()

    processed_records: list[dict]
    if os.path.exists(PROCESSED_OUTPUT_PATH) and not args.force_rebuild_processed:
        print(f"Loading processed dataset from: {PROCESSED_OUTPUT_PATH}")
        processed_records = _read_jsonl(PROCESSED_OUTPUT_PATH)
        t_pre = time.time() - t0_pre
    elif args.local_dataset:
        # ---- Offline path: read from local dataset, skip GDELT ----
        print(f"\nUsing local dataset: {args.local_dataset}\n")
        news = load_local_dataset(
            path=args.local_dataset,
            max_records=args.max_records,
            start_date=args.start_date,
            end_date=args.end_date,
            language="English",
        )
        processed_records = _build_processed_dataset_from_news(
            news=news, max_records=args.max_records
        )
        t_pre = time.time() - t0_pre
    else:
        # ---- Online path: fetch from GDELT (original behaviour) ----
        processed_records = _build_processed_dataset(
            max_records=args.max_records, query=args.query
        )
        t_pre = time.time() - t0_pre

    if not processed_records:
        raise SystemExit("No processed articles found; aborting.")

    records, t_detect, t_embed = build_full_pipeline_records(processed_records)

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

    print("\n" + "=" * 40)
    print("STAGE TIMINGS")
    print(f"Preprocessing ............ {t_pre:.2f} s")
    print(f"Event Detection ......... {t_detect:.2f} s")
    print(f"Embeddings .............. {t_embed:.2f} s")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    main()
