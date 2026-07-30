"""
run_2month_pipeline.py
======================
Executes Stages 1 to 6 of the Briefly-LLM pipeline using the 2-month dataset:
  1. Ingests articles from dataset/cc_news_full_2months.parquet
  2. Preprocesses articles (text cleaning, whitespace normalization)
  3. SLM Event Extraction (spaCy NER + TimeML + FLAN-T5)
  4. Generates MiniLM dense vector embeddings
  5-6. Saves processed events and embeddings to outputs/events.jsonl

Note: To run Stages 7 to 10 (Graph Construction, GraphRAG Q&A, and Evaluation Metrics),
use `python run_stage7_to_10.py`.
"""

import json
import os
import sys
import time

# Ensure project root is importable
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

if sys.platform == "win32":
    torch_lib_path = os.path.join(_ROOT, "venv", "Lib", "site-packages", "torch", "lib")
    if os.path.exists(torch_lib_path) and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(torch_lib_path)
        except Exception:
            pass
    if os.path.exists(torch_lib_path):
        os.environ["PATH"] = torch_lib_path + os.pathsep + os.environ.get("PATH", "")

# Force UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from ingestion.providers import LocalDatasetProvider


def main():
    import argparse
    import traceback
    parser = argparse.ArgumentParser(description="Run Stages 1-6 on 2-month local dataset (uncapped by default).")
    parser.add_argument("--max_records", type=int, default=None, help="Max records to process (default: None = process ALL articles)")
    parser.add_argument("--dataset_path", type=str, default="dataset/cc_news_full_2months.parquet", help="Path to local dataset Parquet file")
    args = parser.parse_args()

    dataset_path = args.dataset_path
    max_records = args.max_records

    print("=" * 70)
    print("  BRIEFLY-LLM PIPELINE: STAGES 1-6 (2-MONTH DATASET)")
    print(f"  Dataset : {dataset_path}")
    print(f"  Articles: {max_records if max_records is not None else 'ALL (Uncapped)'}")
    print("=" * 70)

    try:
        # ------------------------------------------------------------------
        # Stage 1: Ingestion (Load Parquet data FIRST before loading PyTorch/spaCy)
        # ------------------------------------------------------------------
        print("\n[Stage 1] Ingesting Articles...")
        t0_start = time.time()
        provider = LocalDatasetProvider(
            path=dataset_path,
            max_records=max_records,
            start_date="2018-01-01",
            end_date="2018-02-28",
            language="English",
        )
        raw_articles = provider.ingest()
        print(f"  Ingested {len(raw_articles):,} articles.")
    except Exception as e:
        print(f"\n[ERROR in Stage 1]: {e}")
        traceback.print_exc()
        sys.exit(1)

    # Load heavy ML pipeline modules after Parquet file read to prevent C++ runtime conflicts
    from run_full_pipeline import _preprocess_articles, build_full_pipeline_records

    try:
        # ------------------------------------------------------------------
        # Stage 2: Preprocessing
        # ------------------------------------------------------------------
        print("\n[Stage 2] Preprocessing Articles...")
        processed_records = _preprocess_articles(raw_articles)
    except Exception as e:
        print(f"\n[ERROR in Stage 2]: {e}")
        traceback.print_exc()
        sys.exit(1)

    try:
        # ------------------------------------------------------------------
        # Stage 3-6: SLM Extraction + FLAN-T5 + MiniLM Embeddings
        # ------------------------------------------------------------------
        print("\n[Stage 3-6] Running SLM Extraction & Embedding Generation...")
        full_records, t_detect, t_embed = build_full_pipeline_records(processed_records)

        # Write events.jsonl
        os.makedirs("outputs", exist_ok=True)
        events_path = "outputs/events.jsonl"
        with open(events_path, "w", encoding="utf-8") as f:
            for r in full_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  Wrote {len(full_records):,} records to {events_path}")
    except Exception as e:
        print(f"\n[ERROR in Stage 3-6]: {e}")
        traceback.print_exc()
        sys.exit(1)

    t_pipeline_end = time.time()
    pipeline_sec = t_pipeline_end - t0_start
    print("\n" + "=" * 70)
    print(f"  STAGES 1-6 COMPLETED SUCCESSFULLY in {pipeline_sec:.2f} seconds!")
    print(f"  Output saved to: {events_path}")
    print("  Next step: Run `python run_stage7_to_10.py` to execute Stages 7-10.")
    print("=" * 70)


if __name__ == "__main__":
    main()

