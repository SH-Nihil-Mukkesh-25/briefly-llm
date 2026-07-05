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
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from ingestion.gdelt_downloader import fetch_gdelt_news
from ingestion.article_extractor import extract_article
from ingestion.local_dataset_loader import load_local_dataset

from preprocessing.cleaner import TextCleaner
from preprocessing.tokenizer import SentenceTokenizer


RAW_OUTPUT_PATH = "data/raw/raw_articles.jsonl"
PROCESSED_OUTPUT_PATH = "data/processed/processed_articles.jsonl"


def main():
    parser = argparse.ArgumentParser(
        description="Ingest and preprocess news articles (lightweight runner)."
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

    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    if args.local_dataset:
        print(f"\nUsing local dataset: {args.local_dataset}\n")
        news = load_local_dataset(
            path=args.local_dataset,
            max_records=args.max_records,
            start_date=args.start_date,
            end_date=args.end_date,
            language="English",
        )
    else:
        print("\nFetching news from GDELT...\n")
        news = fetch_gdelt_news(
            query=args.query,
            max_records=args.max_records
        )

    articles = news.get("articles", [])

    print(f"Found {len(articles)} articles\n")

    with open(
        RAW_OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as raw_file, open(
        PROCESSED_OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as processed_file:

        for idx, article in enumerate(articles[:args.max_records], start=1):

            print("=" * 80)
            print(f"Article {idx}/{min(len(articles), args.max_records)}")

            title = article.get("title", "No Title")
            url = article.get("url", "")

            print(title)
            print(url)

            text = article.get("text")
            if text:
                print("✅ Using Cached/Local Text")
            else:
                text = extract_article(url)
                if text:
                    print("✅ Extraction Success")

            if not text:
                print("❌ Extraction Failed")
                continue

            # --------------------------------------------------
            # Save RAW version
            # --------------------------------------------------

            raw_record = {
                "title": title,
                "url": url,
                "published": article.get(
                    "seendate",
                    ""
                ),
                "source": article.get(
                    "domain",
                    ""
                ),
                "language": article.get(
                    "language",
                    ""
                ),
                "text": text
            }

            raw_file.write(
                json.dumps(
                    raw_record,
                    ensure_ascii=False
                ) + "\n"
            )

            # --------------------------------------------------
            # CLEANING
            # --------------------------------------------------

            clean_text = TextCleaner.clean_text(
                text
            )

            # --------------------------------------------------
            # TOKENIZATION
            # --------------------------------------------------

            sentences = SentenceTokenizer.split_sentences(
                clean_text
            )

            print(f"Sentences Found: {len(sentences)}")

            # --------------------------------------------------
            # Save PROCESSED version
            # --------------------------------------------------

            processed_record = {
                "title": title,
                "url": url,
                "published": article.get(
                    "seendate",
                    ""
                ),
                "source": article.get(
                    "domain",
                    ""
                ),
                "language": article.get(
                    "language",
                    ""
                ),
                "clean_text": clean_text,
                "sentences": sentences
            }

            processed_file.write(
                json.dumps(
                    processed_record,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nRaw Dataset Saved:")
    print(RAW_OUTPUT_PATH)

    print("\nProcessed Dataset Saved:")
    print(PROCESSED_OUTPUT_PATH)


if __name__ == "__main__":
    main()