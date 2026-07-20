"""
run_rag_pipeline.py
===================
CLI entry point for the Briefly-LLM Member 3 GraphRAG pipeline.

This script ties together the full Member 3 stack:

    outputs/nx_temporal_event_graph.json
        │
        ▼
    TemporalGraphRetriever   (vector seed → BFS graph expansion)
        │
        ▼
    build_temporal_prompt    (chronological context → temporal prompt)
        │
        ▼
    OllamaClient             (local Ollama LLM → generated answer)
        │
        ▼
    RAGEvaluator             (ROUGE / BERTScore / token-F1 / event-F1)

Prerequisites
-------------
1. Run the extraction pipeline:
   ```
   python run_full_pipeline.py
   ```
2. Run the graph pipeline:
   ```
   python temporal_graph/run_graph_pipeline.py
   ```
3. Make sure Ollama is running and the model is pulled:
   ```
   ollama pull qwen3
   ollama serve
   ```
4. Install new dependencies:
   ```
   pip install ollama rouge-score bert-score
   ```

Usage Examples
--------------
Single query (with no evaluation):
    python run_rag_pipeline.py --query "What happened after the earthquake?"

Single query with evaluation reference:
    python run_rag_pipeline.py \\
        --query "What happened after the earthquake?" \\
        --reference "A tsunami warning was issued following the quake." \\
        --triggers "earthquake,tsunami"

Batch mode (queries from a JSON file):
    python run_rag_pipeline.py \\
        --batch_file eval_queries.json \\
        --batch_out  outputs/eval_results.json

Verbose mode (show the full prompt sent to the LLM):
    python run_rag_pipeline.py --query "Describe the flood events." --verbose

Adjust retrieval:
    python run_rag_pipeline.py \\
        --query "What led to the cyclone?" \\
        --top_k 7 \\
        --hop_depth 3 \\
        --ollama_model qwen3:8b

Batch JSON file format
----------------------
A JSON array where each element is an object with at least a "query" key.
Optional keys: "reference", "triggers" (list of strings).

    [
        {
            "query": "What happened after the earthquake?",
            "reference": "A tsunami warning followed the quake.",
            "triggers": ["earthquake", "tsunami"]
        },
        {
            "query": "Where did the floods occur?"
        }
    ]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
import time

# Ensure the project root is importable.
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from llm_rag.summarizer import SummaryResult, TemporalSummarizer
from evaluation.metrics import RAGEvaluator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_result(result: SummaryResult, verbose: bool = False) -> None:
    """Pretty-print a single SummaryResult to stdout."""
    print()
    print("=" * 70)
    print(f"  QUERY   : {result.query}")
    print("=" * 70)
    print(f"  Model   : {result.model_name}")
    print(
        f"  Context : {result.num_events_retrieved} events  "
        f"{result.num_entities_retrieved} entities  "
        f"{result.num_edges_retrieved} edges"
    )
    print(f"  Latency : {result.latency_seconds:.2f}s")
    print()
    print("  ANSWER:")
    print("-" * 70)
    print(result.answer)
    print("-" * 70)

    if result.temporal_edges:
        print("\n  Temporal relations used:")
        for src, dst, rel in result.temporal_edges[:10]:
            print(f"    {src}  →{rel}→  {dst}")
        if len(result.temporal_edges) > 10:
            print(f"    … and {len(result.temporal_edges) - 10} more")

    # --- Retrieval explanation (transparency) ---
    if verbose and result.retrieval_explanation:
        print()
        print(result.retrieval_explanation.format_text())

    if verbose and result.prompt_used:
        print()
        print("  PROMPT SENT TO LLM:")
        print("-" * 70)
        print(result.prompt_used)
        print("-" * 70)



def _print_eval_scores(scores: dict) -> None:
    """Pretty-print evaluation scores to stdout."""
    print()
    print("  EVALUATION SCORES:")
    print("-" * 70)

    rouge = scores.get("rouge", {})
    if isinstance(rouge, dict) and "error" not in rouge:
        for rtype, vals in rouge.items():
            if isinstance(vals, dict):
                print(
                    f"  {rtype.upper():<10}  P={vals.get('precision', 0):.3f}  "
                    f"R={vals.get('recall', 0):.3f}  F={vals.get('f', 0):.3f}"
                )
    else:
        print(f"  ROUGE: {rouge}")

    bscore = scores.get("bertscore", {})
    if isinstance(bscore, dict) and "error" not in bscore and "skipped" not in bscore:
        print(
            f"  BERTScore   P={bscore.get('precision', 0):.3f}  "
            f"R={bscore.get('recall', 0):.3f}  F1={bscore.get('f1', 0):.3f}"
        )
    else:
        print(f"  BERTScore: {bscore}")

    tf = scores.get("token_f1", {})
    if isinstance(tf, dict):
        print(
            f"  Token-F1    P={tf.get('precision', 0):.3f}  "
            f"R={tf.get('recall', 0):.3f}  F1={tf.get('f1', 0):.3f}"
        )

    ef = scores.get("event_f1", {})
    if ef and isinstance(ef, dict):
        matched = ef.get("matched_triggers", [])
        print(
            f"  Event-F1    P={ef.get('precision', 0):.3f}  "
            f"R={ef.get('recall', 0):.3f}  F1={ef.get('f1', 0):.3f}  "
            f"Matched: {matched}"
        )

    print("-" * 70)


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

def _run_batch(
    summarizer: TemporalSummarizer,
    evaluator: RAGEvaluator,
    batch_file: str,
    batch_out: str,
    skip_bertscore: bool,
    verbose: bool,
) -> None:
    """Load a JSON batch file, run summarisation + evaluation, write results."""
    if not os.path.exists(batch_file):
        raise FileNotFoundError(f"Batch file not found: {batch_file}")

    with open(batch_file, "r", encoding="utf-8") as f:
        items: list[dict] = json.load(f)

    if not isinstance(items, list):
        raise ValueError("Batch file must be a JSON array of objects.")

    print(f"\nRunning batch evaluation on {len(items)} queries …\n")
    all_results = []
    eval_pairs: list[tuple[str, str]] = []
    trigger_lists: list[list[str]] = []

    for idx, item in enumerate(items, start=1):
        query = item.get("query", "").strip()
        reference = item.get("reference", "").strip()
        triggers = item.get("triggers", [])

        if not query:
            print(f"  [{idx}] Skipping — empty query.")
            continue

        print(f"  [{idx}/{len(items)}] {query[:60]} …")
        try:
            result = summarizer.summarize(query, include_prompt_in_result=verbose)
        except Exception as exc:
            print(f"    ERROR: {exc}")
            result = SummaryResult(query=query, answer=f"ERROR: {exc}")

        _print_result(result, verbose=verbose)

        entry: dict = {
            "query": result.query,
            "answer": result.answer,
            "num_events": result.num_events_retrieved,
            "num_entities": result.num_entities_retrieved,
            "latency_seconds": result.latency_seconds,
        }

        if reference:
            eval_scores = evaluator.evaluate(
                prediction=result.answer,
                reference=reference,
                ground_truth_triggers=triggers or None,
                skip_bertscore=skip_bertscore,
            )
            entry["reference"] = reference
            entry["eval_scores"] = eval_scores
            _print_eval_scores(eval_scores)
            eval_pairs.append((result.answer, reference))
            trigger_lists.append(triggers)

        all_results.append(entry)

    # Aggregate batch metrics
    aggregate: dict = {}
    if eval_pairs:
        batch_eval = evaluator.evaluate_batch(
            pairs=eval_pairs,
            ground_truth_triggers_list=trigger_lists or None,
            skip_bertscore=skip_bertscore,
        )
        aggregate = batch_eval.get("aggregate", {})

    output = {
        "num_queries": len(all_results),
        "results": all_results,
        "aggregate_metrics": aggregate,
    }

    os.makedirs(os.path.dirname(batch_out) or ".", exist_ok=True)
    with open(batch_out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Batch results written to: {batch_out}")
    if aggregate:
        print("\n  Aggregate metrics:")
        print(json.dumps(aggregate, indent=4))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Briefly-LLM Member 3 — Temporal GraphRAG pipeline.\n"
            "Retrieve temporal event context and generate a Gemini-powered summary."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Query
    q_group = parser.add_mutually_exclusive_group(required=True)
    q_group.add_argument(
        "--query", "-q",
        type=str,
        help="Natural-language question to answer using the temporal event graph.",
    )
    q_group.add_argument(
        "--batch_file", "-b",
        type=str,
        help="Path to a JSON file containing a list of query objects (batch mode).",
    )

    # Paths
    parser.add_argument(
        "--graph_path",
        type=str,
        default="outputs/nx_temporal_event_graph.json",
        help="Path to the NetworkX graph JSON (default: outputs/nx_temporal_event_graph.json).",
    )

    # Retrieval settings
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of vector-nearest Event nodes used as BFS seeds (default: 5).",
    )
    parser.add_argument(
        "--hop_depth",
        type=int,
        default=2,
        help="BFS expansion hops from each seed node (default: 2).",
    )
    parser.add_argument(
        "--max_events",
        type=int,
        default=20,
        help="Maximum events injected into the prompt (default: 20).",
    )

    # LLM settings
    parser.add_argument(
        "--provider",
        type=str,
        default=os.environ.get("LLM_PROVIDER", "ollama"),
        choices=["ollama", "groq"],
        help="LLM provider (default: ollama, or LLM_PROVIDER env var).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name override (takes priority over --ollama_model).",
    )
    parser.add_argument(
        "--ollama_model",
        type=str,
        default=os.environ.get("OLLAMA_MODEL", "qwen3:8b"),
        help="Ollama model tag (default: qwen3:8b, or OLLAMA_MODEL env var).",
    )
    parser.add_argument(
        "--ollama_host",
        type=str,
        default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        help="Ollama server URL (default: http://localhost:11434, or OLLAMA_HOST env var).",
    )
    parser.add_argument(
        "--groq_api_key",
        type=str,
        default=None,
        help="Groq API key (default: GROQ_API_KEY env var).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="LLM sampling temperature 0–1 (default: 0.3).",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=4096,
        help="Maximum output tokens from the LLM (default: 4096).",
    )

    # Evaluation (single-query mode)
    parser.add_argument(
        "--reference",
        type=str,
        default=None,
        help="(Optional) Human reference summary for evaluation metrics.",
    )
    parser.add_argument(
        "--triggers",
        type=str,
        default=None,
        help=(
            "Comma-separated ground-truth event triggers for event-F1 "
            "(e.g. 'earthquake,tsunami')."
        ),
    )
    parser.add_argument(
        "--skip_bertscore",
        action="store_true",
        help="Skip BERTScore computation (faster, no model download).",
    )

    # Batch mode output
    parser.add_argument(
        "--batch_out",
        type=str,
        default="outputs/rag_eval_results.json",
        help="Output path for batch evaluation results (default: outputs/rag_eval_results.json).",
    )

    # Display
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print the full prompt sent to the LLM.",
    )

    return parser


def main() -> None:
    """Entry point for the CLI."""
    # Reconfigure stdout for UTF-8 on Windows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = _build_parser()
    args = parser.parse_args()

    # Initialise the summariser (loads graph + embedding model once).
    print(f"\n🔍 Loading graph: {args.graph_path}")
    t0 = time.time()
    try:
        summarizer = TemporalSummarizer(
            graph_json_path=args.graph_path,
            model_name="minilm",
            ollama_model=args.ollama_model,
            ollama_host=args.ollama_host,
            top_k_seeds=args.top_k,
            hop_depth=args.hop_depth,
            max_events_in_prompt=args.max_events,
            ollama_temperature=args.temperature,
            ollama_max_tokens=args.max_tokens,
            llm_provider=args.provider,
            llm_model=args.model,
            groq_api_key=args.groq_api_key,
        )
    except FileNotFoundError as exc:
        print(f"\n❌ {exc}\n")
        sys.exit(1)
    except (ImportError, ValueError) as exc:
        print(f"\n❌ Configuration error: {exc}\n")
        sys.exit(1)

    evaluator = RAGEvaluator()
    print(f"✅ Ready ({time.time() - t0:.1f}s)\n")

    # ---- Batch mode ----
    if args.batch_file:
        _run_batch(
            summarizer=summarizer,
            evaluator=evaluator,
            batch_file=args.batch_file,
            batch_out=args.batch_out,
            skip_bertscore=args.skip_bertscore,
            verbose=args.verbose,
        )
        return

    # ---- Single query mode ----
    resolved_model = args.model or args.ollama_model
    print(f"🤖 Querying {args.provider.capitalize()} ({resolved_model}) …")
    try:
        result = summarizer.summarize(
            args.query,
            include_prompt_in_result=args.verbose,
        )
    except RuntimeError as exc:
        print(f"\n❌ Summarisation failed: {exc}\n")
        sys.exit(1)

    _print_result(result, verbose=args.verbose)

    print("\n" + "=" * 40)
    print("STAGE TIMINGS")
    print(f"GraphRAG ................. {result.retrieval_latency:.2f} s")
    print(f"LLM ...................... {result.generation_latency:.2f} s")
    print("=" * 40 + "\n")

    # Optional evaluation
    if args.reference:
        triggers = (
            [t.strip() for t in args.triggers.split(",") if t.strip()]
            if args.triggers
            else None
        )
        scores = evaluator.evaluate(
            prediction=result.answer,
            reference=args.reference,
            ground_truth_triggers=triggers,
            skip_bertscore=args.skip_bertscore,
        )
        _print_eval_scores(scores)


if __name__ == "__main__":
    main()
