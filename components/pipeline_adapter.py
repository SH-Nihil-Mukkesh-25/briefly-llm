"""
components/pipeline_adapter.py
==============================
Thin orchestration layer that composes the existing GraphRAG backend
components and captures all intermediate results for GUI visualization.

Design Decision
---------------
Rather than modifying ``TemporalSummarizer``, we compose the same backend
components (``TemporalGraphRetriever``, ``EventDeduplicator``, ``EventRanker``,
``build_temporal_prompt``, ``OllamaClient``) directly.  This gives us access
to *every* intermediate pipeline stage — raw subgraph, pre-dedup events,
post-dedup events, full ranking scores — without touching any backend code.

The ``TemporalGraphRetriever`` is expensive to initialise (loads the full
graph + embedding model into memory), so it is cached separately via
``@st.cache_resource`` in the main app.  All other components are cheap to
instantiate per-query.

This mirrors the logic in ``llm_rag/summarizer.py`` line-for-line so that
results are byte-identical to the CLI pipeline.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

# ── Make project root importable ──
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import networkx as nx

from llm_rag.deduplicator import EventDeduplicator
from llm_rag.base_client import create_llm_client
from llm_rag.prompts import (
    build_temporal_prompt,
    extract_temporal_edges_from_subgraph,
)
from llm_rag.ranker import EventRanker, RetrievalExplanation
from llm_rag.retriever import TemporalGraphRetriever


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """All intermediate and final results from a single GraphRAG query.

    Stored in ``st.session_state`` so every field must be JSON-safe
    (no NumPy arrays, no NetworkX objects).
    """

    query: str = ""
    answer: str = ""
    error: str = ""

    # ── Subgraph data for visualisation (embedding-free) ──
    subgraph_data: dict = field(default_factory=dict)

    # ── Events at each pipeline stage ──
    event_nodes_raw: list = field(default_factory=list)
    event_nodes_deduped: list = field(default_factory=list)
    ranked_events: list = field(default_factory=list)
    ranked_event_details: list = field(default_factory=list)
    entity_nodes: list = field(default_factory=list)
    temporal_edges: list = field(default_factory=list)

    # ── Dedup merges ──
    dedup_merges: list = field(default_factory=list)

    # ── Retrieval explanation (serialised dict) ──
    retrieval_explanation: dict = field(default_factory=dict)

    # ── Prompt ──
    prompt_used: str = ""

    # ── Pipeline counts ──
    total_retrieved: int = 0
    total_after_dedup: int = 0
    total_after_ranking: int = 0

    # ── Graph stats ──
    num_graph_nodes: int = 0
    num_graph_edges: int = 0

    # ── Timing ──
    retrieval_latency: float = 0.0
    generation_latency: float = 0.0
    total_latency: float = 0.0

    # ── Model info ──
    model_name: str = ""
    provider_name: str = ""

    # ── Token usage (from GenerationResult, when available) ──
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    finish_reason: str = ""


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def serialize_subgraph(subgraph: nx.MultiDiGraph) -> dict:
    """Convert a NetworkX subgraph to a JSON-safe dict, stripping embeddings."""
    nodes: list[dict] = []
    for node_id, attrs in subgraph.nodes(data=True):
        node_data = {"id": node_id}
        for k, v in attrs.items():
            if k == "embedding":
                continue
            # Convert any non-JSON-safe types to str
            if isinstance(v, (list, dict, str, int, float, bool, type(None))):
                node_data[k] = v
            else:
                node_data[k] = str(v)
        nodes.append(node_data)

    edges: list[dict] = []
    for u, v, attrs in subgraph.edges(data=True):
        edge_data: dict = {"source": u, "target": v}
        for k, val in attrs.items():
            if isinstance(val, (list, dict, str, int, float, bool, type(None))):
                edge_data[k] = val
            else:
                edge_data[k] = str(val)
        edges.append(edge_data)

    return {
        "nodes": nodes,
        "edges": edges,
        "num_nodes": subgraph.number_of_nodes(),
        "num_edges": subgraph.number_of_edges(),
    }


def _serialize_explanation(explanation: RetrievalExplanation) -> dict:
    """Convert a ``RetrievalExplanation`` dataclass to a plain dict."""
    return {
        "anchor_event": explanation.anchor_event,
        "anchor_similarity": explanation.anchor_similarity,
        "temporal_direction": explanation.temporal_direction,
        "ranked_events": explanation.ranked_events,
        "dedup_merges": explanation.dedup_merges,
        "total_retrieved": explanation.total_retrieved,
        "total_after_dedup": explanation.total_after_dedup,
        "total_after_ranking": explanation.total_after_ranking,
    }


def _strip_embeddings(events: list[dict]) -> list[dict]:
    """Return event dicts without their (large) embedding arrays."""
    return [
        {k: v for k, v in ev.items() if k != "embedding"}
        for ev in events
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def init_retriever(
    graph_path: str = "outputs/nx_temporal_event_graph.json",
    model_name: str = "minilm",
) -> TemporalGraphRetriever:
    """Initialise the ``TemporalGraphRetriever``.

    This is the only expensive operation (loads the full graph JSON +
    the sentence-transformer model).  Cache this via
    ``@st.cache_resource`` in the Streamlit app.
    """
    return TemporalGraphRetriever(
        graph_json_path=graph_path,
        model_name=model_name,
    )


def run_pipeline(
    query: str,
    retriever: TemporalGraphRetriever,
    *,
    top_k_seeds: int = 5,
    hop_depth: int = 2,
    max_events_in_prompt: int = 20,
    top_k_after_ranking: int = 15,
    llm_provider: str = "ollama",
    llm_model: str = "qwen3:8b",
    llm_temperature: float = 0.3,
    llm_max_tokens: int = 4096,
    ollama_host: str = "http://localhost:11434",
    groq_api_key: Optional[str] = None,
) -> PipelineResult:
    """Execute the full GraphRAG pipeline and capture all intermediate results.

    This mirrors ``TemporalSummarizer.summarize()`` exactly, but exposes
    every intermediate data structure for the GUI.
    """
    result = PipelineResult(query=query, model_name=llm_model, provider_name=llm_provider)
    t_start = time.time()

    try:
        # ── Stage 1: Graph Retrieval ──────────────────────────────────
        subgraph = retriever.search(
            query,
            top_k_seeds=top_k_seeds,
            hop_depth=hop_depth,
        )
        event_nodes = retriever.get_event_nodes(subgraph)
        entity_nodes = retriever.get_entity_nodes(subgraph)
        temporal_edges = extract_temporal_edges_from_subgraph(subgraph)

        result.subgraph_data = serialize_subgraph(subgraph)
        result.event_nodes_raw = _strip_embeddings(event_nodes)
        result.entity_nodes = _strip_embeddings(entity_nodes)
        result.temporal_edges = [
            list(edge) for edge in temporal_edges
        ]  # tuples → lists for JSON
        result.total_retrieved = len(event_nodes)
        result.num_graph_nodes = subgraph.number_of_nodes()
        result.num_graph_edges = subgraph.number_of_edges()

        # ── Stage 2: Event Deduplication ──────────────────────────────
        deduplicator = EventDeduplicator()
        dedup_result = deduplicator.deduplicate(event_nodes)
        deduped_events = dedup_result.events

        result.event_nodes_deduped = _strip_embeddings(deduped_events)
        result.total_after_dedup = len(deduped_events)
        result.dedup_merges = [
            {
                "canonical": m.canonical_trigger,
                "aliases": m.merged_aliases,
                "merged_ids": m.merged_node_ids,
            }
            for m in dedup_result.merges
        ]

        # ── Stage 3: Intelligent Ranking ──────────────────────────────
        query_embedding: Optional[list[float]] = None
        try:
            query_embedding = retriever._embedder.encode(query)
        except Exception:
            pass  # fall back to retriever-provided scores

        anchor_time: Optional[str] = None
        anchor_text = subgraph.graph.get("anchor_text", "")
        temporal_direction = subgraph.graph.get("temporal_direction", "")
        anchor_node_ids = subgraph.graph.get("anchor_node_ids", [])
        anchor_similarity = 0.0

        if anchor_node_ids:
            for ev in deduped_events:
                if ev.get("node_id") in anchor_node_ids:
                    anchor_time = ev.get("time_iso")
                    anchor_similarity = float(ev.get("anchor_score", 0.0))
                    break

        ranker = EventRanker(top_k=top_k_after_ranking)
        ranked_events, all_ranked = ranker.rank(
            deduped_events,
            query_embedding=query_embedding,
            anchor_time=anchor_time,
        )

        result.ranked_events = _strip_embeddings(ranked_events)
        result.total_after_ranking = len(ranked_events)

        # Build detailed ranking info for the GUI
        result.ranked_event_details = [
            {
                "rank": r.rank,
                "trigger": r.event.get("trigger", "Unknown"),
                "score": round(r.final_score, 3),
                "semantic": round(r.semantic_score, 3),
                "graph": round(r.graph_score, 3),
                "temporal": round(r.temporal_score, 3),
                "confidence": round(r.confidence_score, 3),
                "reason": r.reason,
                "is_anchor": r.event.get("is_anchor", False),
                "time_iso": r.event.get("time_iso", ""),
                "summary": r.event.get("summary", ""),
                "event_type": r.event.get("event_type", ""),
                "node_id": r.event.get("node_id", ""),
                "original_sentence": r.event.get("original_sentence", ""),
                "source_title": r.event.get("source_title", ""),
                "source_domain": r.event.get("source_domain", ""),
                "retrieval_score": r.event.get("retrieval_score", 0),
                "anchor_score": r.event.get("anchor_score", 0),
            }
            for r in all_ranked
        ]

        # Build retrieval explanation
        retrieval_explanation = ranker.build_explanation(
            ranked_events=all_ranked,
            anchor_text=anchor_text,
            anchor_similarity=anchor_similarity,
            temporal_direction=temporal_direction,
            total_retrieved=result.total_retrieved,
            total_after_dedup=result.total_after_dedup,
            dedup_merges=result.dedup_merges,
        )
        result.retrieval_explanation = _serialize_explanation(
            retrieval_explanation
        )

        # ── Stage 4: Prompt Construction ──────────────────────────────
        prompt = build_temporal_prompt(
            query=query,
            event_nodes=ranked_events,
            entity_nodes=entity_nodes,
            temporal_edges=temporal_edges,
            max_events=max_events_in_prompt,
            anchor_text=anchor_text or None,
            temporal_direction=temporal_direction or None,
        )
        result.prompt_used = prompt

        t_retrieval = time.time() - t_start
        result.retrieval_latency = round(t_retrieval, 3)

        # ── Handle "no anchor found" early exit ───────────────────────
        if subgraph.graph.get("no_anchor_found"):
            anchor_msg = subgraph.graph.get("anchor_text", "")
            result.answer = (
                f"No event matching **'{anchor_msg}'** was found "
                "in the knowledge graph."
            )
            result.total_latency = round(time.time() - t_start, 3)
            result.generation_latency = 0.0
            return result

        # ── Stage 5: LLM Generation ──────────────────────────────────
        t_gen_start = time.time()

        # Build kwargs for the provider factory
        llm_kwargs: dict = {
            "model_name": llm_model,
            "temperature": llm_temperature,
            "max_output_tokens": llm_max_tokens,
        }
        if llm_provider == "ollama":
            llm_kwargs["host"] = ollama_host
        elif llm_provider == "groq":
            if groq_api_key:
                llm_kwargs["api_key"] = groq_api_key

        llm = create_llm_client(llm_provider, **llm_kwargs)
        gen_result = llm.generate_with_metadata(prompt)

        result.answer = gen_result.text
        result.generation_latency = round(time.time() - t_gen_start, 3)
        result.input_tokens = gen_result.input_tokens
        result.output_tokens = gen_result.output_tokens
        result.total_tokens = gen_result.total_tokens
        result.finish_reason = gen_result.finish_reason

    except FileNotFoundError as exc:
        result.error = str(exc)
        result.answer = (
            f"⚠️ **Graph file not found.**\n\n`{exc}`\n\n"
            "Run the extraction pipeline and graph builder first:\n"
            "```\npython run_full_pipeline.py\n"
            "python temporal_graph/run_graph_pipeline.py\n```"
        )
    except ImportError as exc:
        result.error = str(exc)
        result.answer = f"⚠️ **Missing dependency:** `{exc}`"
    except RuntimeError as exc:
        result.error = str(exc)
        if llm_provider == "groq":
            result.answer = f"⚠️ **Groq API error:**\n\n{exc}"
        else:
            result.answer = (
                f"⚠️ **Pipeline error:**\n\n{exc}\n\n"
                "Make sure Ollama is running (`ollama serve`) and the model "
                f"is pulled (`ollama pull {llm_model}`)."
            )
    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        result.answer = f"⚠️ **Unexpected error:** {exc}"

    result.total_latency = round(time.time() - t_start, 3)
    return result
