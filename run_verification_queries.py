"""
run_verification_queries.py
===========================
Executes a suite of test queries against the 2-month Temporal Event Graph
(outputs/nx_temporal_event_graph.json) to cross-verify GraphRAG retrieval,
deduplication, ranking, and Ollama LLM response generation across 10 stages.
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

# Force UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from llm_rag.summarizer import TemporalSummarizer


def main():
    graph_path = "outputs/nx_temporal_event_graph.json"
    if not os.path.exists(graph_path):
        print(f"[ERROR]: Temporal graph file '{graph_path}' not found!")
        sys.exit(1)

    print("=" * 75)
    print("  BRIEFLY-LLM: TEST QUERY CROSS-VERIFICATION SUITE")
    print(f"  Graph Source: {graph_path}")
    print("=" * 75)

    test_queries = [
        "What Super Bowl LII events and Next Gen Stats developments were reported in February 2018?",
        "What developments occurred regarding blockchain technology and Po.et media assets?",
        "What major artificial intelligence (AI) workforce applications were reported?",
        "What legal, court, or investigation events occurred during this period?",
    ]

    print("\nInitializing TemporalSummarizer (Ollama / Qwen3)...")
    summarizer = TemporalSummarizer(
        graph_json_path=graph_path,
        top_k_seeds=5,
        hop_depth=2,
        max_events_in_prompt=15,
    )
    print("Summarizer initialized successfully.\n")

    verification_report = []

    for idx, query in enumerate(test_queries, 1):
        print("=" * 75)
        print(f"  TEST QUERY #{idx}: {query}")
        print("=" * 75)
        
        t0 = time.time()
        try:
            result = summarizer.summarize(query)
            elapsed = time.time() - t0

            print(f"\n[Retrieval Metrics]")
            print(f"  - Events Retrieved : {result.num_events_retrieved}")
            print(f"  - Entities Retrieved: {result.num_entities_retrieved}")
            print(f"  - Subgraph Edges    : {result.num_edges_retrieved}")
            print(f"  - Retrieval Latency : {result.retrieval_latency:.2f}s")
            print(f"  - Generation Latency: {result.generation_latency:.2f}s")
            print(f"  - Total Latency     : {elapsed:.2f}s")

            print("\n[Generated LLM Response]")
            print("-" * 50)
            print(result.answer)
            print("-" * 50)

            if result.retrieval_explanation:
                print("\n[Retrieval & Deduplication Explanation]")
                print(result.retrieval_explanation.format_text()[:400] + "...\n")

            verification_report.append({
                "test_id": idx,
                "query": query,
                "events_retrieved": result.num_events_retrieved,
                "entities_retrieved": result.num_entities_retrieved,
                "edges_retrieved": result.num_edges_retrieved,
                "total_latency_sec": round(elapsed, 2),
                "answer": result.answer,
            })

        except Exception as e:
            print(f"\n[ERROR processing Query #{idx}]: {e}")
            import traceback
            traceback.print_exc()
            verification_report.append({
                "test_id": idx,
                "query": query,
                "error": str(e),
            })

    output_report_path = "outputs/verification_queries_report.json"
    with open(output_report_path, "w", encoding="utf-8") as f:
        json.dump(verification_report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print(f"  VERIFICATION COMPLETE! Report saved to: {output_report_path}")
    print("=" * 75)


if __name__ == "__main__":
    main()
