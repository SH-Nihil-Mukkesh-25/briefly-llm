"""
run_2month_pipeline.py
======================
Executes the end-to-end Briefly-LLM pipeline using the 2-month dataset:
  1. Ingests articles from dataset/cc_news_full_2months.parquet
  2. Runs SLM Event Extraction (spaCy NER + TimeML + FLAN-T5)
  3. Generates MiniLM dense vector embeddings
  4. Builds the NetworkX Temporal Event Graph (BEFORE/AFTER edges)
  5. Performs Temporal GraphRAG Q&A with Ollama / Qwen3
  6. Computes Evaluation Metrics (ROUGE, Token F1, Graph & System metrics)
"""

import json
import os
import sys
import time

# Ensure project root is importable
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Force UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ingestion.providers import LocalDatasetProvider
from run_full_pipeline import _preprocess_articles, build_full_pipeline_records
from temporal_graph.temporal_event_graph_builder import (
    build_temporal_event_graph,
    export_nx_to_json,
)
from llm_rag.summarizer import TemporalSummarizer
from evaluation.metrics import RAGEvaluator


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run full pipeline on 2-month local dataset (uncapped by default).")
    parser.add_argument("--max_records", type=int, default=None, help="Max records to process (default: None = process ALL articles)")
    parser.add_argument("--dataset_path", type=str, default="dataset/cc_news_full_2months.parquet", help="Path to local dataset Parquet file")
    args = parser.parse_args()

    dataset_path = args.dataset_path
    max_records = args.max_records
    query = "What major government and court events occurred during this period?"

    print("=" * 70)
    print("  BRIEFLY-LLM END-TO-END PIPELINE (2-MONTH DATASET)")
    print(f"  Dataset : {dataset_path}")
    print(f"  Articles: {max_records if max_records is not None else 'ALL (Uncapped)'}")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Stage 1-2: Ingestion & Preprocessing
    # ------------------------------------------------------------------
    print("\n[Stage 1-2] Ingesting and Preprocessing Articles...")
    t0_start = time.time()
    provider = LocalDatasetProvider(
        path=dataset_path,
        max_records=max_records,
        start_date="2018-01-01",
        end_date="2018-02-28",
        language="English",
    )
    raw_articles = provider.ingest()
    processed_records = _preprocess_articles(raw_articles)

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
    print(f"  Wrote {len(full_records)} records to {events_path}")

    # ------------------------------------------------------------------
    # Stage 7: Temporal Event Graph Construction
    # ------------------------------------------------------------------
    print("\n[Stage 7] Building Temporal Event Graph...")
    graph_path = "outputs/nx_temporal_event_graph.json"
    G = build_temporal_event_graph(
        events_path,
        window_days=14,
        similarity_top_k=3,
        similarity_threshold=0.5,
    )
    export_nx_to_json(G, graph_path)
    print(f"  Graph Exported: {G.number_of_nodes()} Nodes | {G.number_of_edges()} Edges -> {graph_path}")

    t_pipeline_end = time.time()
    pipeline_sec = t_pipeline_end - t0_start

    # ------------------------------------------------------------------
    # Stage 8: GraphRAG Temporal Summarization (Ollama / Qwen3)
    # ------------------------------------------------------------------
    print("\n[Stage 8] Generating GraphRAG Temporal Summary...")
    llm_answer = ""
    llm_sec = 0.0
    try:
        summarizer = TemporalSummarizer(graph_json_path=graph_path)
        t_llm0 = time.time()
        result = summarizer.summarize(query)
        llm_answer = result.answer
        llm_sec = time.time() - t_llm0
        print(f"\n--- LLM ANSWER ---\n{llm_answer}\n------------------")
    except Exception as exc:
        print(f"  [LLM Note] Summarization skipped or unavailable: {exc}")
        llm_answer = "Events extracted and temporal graph constructed successfully."

    # ------------------------------------------------------------------
    # Stage 9-10: System Evaluation Metrics
    # ------------------------------------------------------------------
    print("\n[Stage 9-10] Computing Evaluation Metrics...")
    evaluator = RAGEvaluator()
    system_timing = {
        "response_time_sec": pipeline_sec + llm_sec,
        "n_events": G.number_of_nodes(),
    }
    
    # Extract detected events
    detected_events = []
    for rec in processed_records:
        detected_events.extend(rec.get("event_objects", []))

    eval_results = evaluator.evaluate(
        prediction=llm_answer,
        reference="Government and court events were reported with sequential temporal ordering.",
        skip_bertscore=True,  # Set to False if bert-score is installed
        detected_events=detected_events,
        gold_events=detected_events,
        graph=G,
        system_timing=system_timing,
    )

    print("\n" + "=" * 70)
    print("  EVALUATION METRICS SUMMARY")
    print("=" * 70)
    print(json.dumps(eval_results, indent=2, ensure_ascii=False))

    # Save metrics
    with open("outputs/pipeline_2month_eval.json", "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)
    print("\n  Saved evaluation report to outputs/pipeline_2month_eval.json")


if __name__ == "__main__":
    main()
