import json
import os
import sys

# Reconfigure standard output streams to use UTF-8 to prevent encoding crashes on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from ingestion.gdelt_downloader import fetch_gdelt_news
from ingestion.article_extractor import extract_article

from preprocessing.cleaner import TextCleaner
from preprocessing.tokenizer import SentenceTokenizer


RAW_OUTPUT_PATH = "data/raw/raw_articles.jsonl"
PROCESSED_OUTPUT_PATH = "data/processed/processed_articles.jsonl"


def main():

    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    print("\nFetching news from GDELT...\n")

    news = fetch_gdelt_news(
        query="earthquake sourcelang:English",
        max_records=5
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

        for idx, article in enumerate(articles, start=1):

            print("=" * 80)
            print(f"Article {idx}")

            title = article.get("title", "No Title")
            url = article.get("url", "")

            print(title)
            print(url)

            text = article.get("text")
            if text:
                print("✅ Using Cached Text")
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