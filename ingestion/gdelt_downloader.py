import json
import os
import random
import requests
import time


def _load_local_cache():
    cache_path = "data/raw/raw_articles.jsonl"
    if os.path.exists(cache_path):
        print("\n[Fallback] GDELT API is rate-limiting or unreachable. Attempting to load from local cache...")
        cached_articles = []
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        cached_articles.append({
                            "title": record.get("title", "No Title"),
                            "url": record.get("url", ""),
                            "seendate": record.get("published", ""),
                            "domain": record.get("source", ""),
                            "language": record.get("language", ""),
                            "text": record.get("text", "")
                        })
            if cached_articles:
                print(f"[Fallback] Successfully loaded {len(cached_articles)} articles from local cache.\n")
                return {"articles": cached_articles}
        except Exception as e:
            print(f"[Fallback] Failed to read local cache: {e}")
    return None


def fetch_gdelt_news(query: str, max_records: int = 5):
    """
    Fetch articles from GDELT API.
    """

    url = (
        f"https://api.gdeltproject.org/api/v2/doc/doc"
        f"?query={query}"
        f"&mode=artlist"
        f"&maxrecords={max_records}"
        f"&format=json"
    )

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    max_retries = 5
    backoff_factor = 5

    for attempt in range(max_retries):
        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=30
            )
            print(f"Status Code: {response.status_code}")

            if response.status_code == 200:
                return response.json()

            if response.status_code == 429:
                if attempt < max_retries - 1:
                    sleep_time = backoff_factor * (2 ** attempt) + random.uniform(0, 1)
                    print(
                        f"Rate limited by GDELT. Attempt {attempt + 1}/{max_retries}. "
                        f"Waiting {sleep_time:.2f} seconds before retrying..."
                    )
                    time.sleep(sleep_time)
                    continue
                else:
                    cache = _load_local_cache()
                    if cache is not None:
                        return cache
                    raise Exception(
                        f"GDELT API Error: Rate limited (429) after {max_retries} attempts."
                    )

            cache = _load_local_cache()
            if cache is not None:
                return cache
            raise Exception(
                f"GDELT API Error: {response.status_code}"
            )

        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            print(f"Network error encountered: {e}")
            cache = _load_local_cache()
            if cache is not None:
                return cache

            if attempt < max_retries - 1:
                sleep_time = backoff_factor * (2 ** attempt) + random.uniform(0, 1)
                print(
                    f"Attempt {attempt + 1}/{max_retries} failed. "
                    f"Waiting {sleep_time:.2f} seconds before retrying..."
                )
                time.sleep(sleep_time)
            else:
                raise e

        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                sleep_time = backoff_factor * (2 ** attempt) + random.uniform(0, 1)
                print(
                    f"Request failed: {e}. Attempt {attempt + 1}/{max_retries}. "
                    f"Waiting {sleep_time:.2f} seconds before retrying..."
                )
                time.sleep(sleep_time)
            else:
                cache = _load_local_cache()
                if cache is not None:
                    return cache
                raise e

    cache = _load_local_cache()
    if cache is not None:
        return cache
    raise Exception(f"Failed to fetch from GDELT after {max_retries} attempts.")