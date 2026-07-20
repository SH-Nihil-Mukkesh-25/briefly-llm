"""
llm_rag/summarizer.py
=====================
Orchestrator for the Briefly-LLM GraphRAG pipeline.

``TemporalSummarizer`` is the single public entry point that wires together
all sub-components:

    User Query
        │
        ▼
    TemporalGraphRetriever.search()       (vector seed + BFS graph expansion)
        │
        ▼
    EventDeduplicator.deduplicate()       (merge near-duplicate events)
        │
        ▼
    EventRanker.rank()                    (multi-signal scoring + top-K)
        │
        ▼
    prompts.build_temporal_prompt()       (rich context + strict grounding)
        │
        ▼
    OllamaClient.generate()              (LLM response generation via local Ollama)
        │
        ▼
    SummaryResult                        (structured output + retrieval explanation)

The orchestrator is intentionally thin — each sub-component handles its own
error cases and can be tested independently.

Usage Example
-------------
>>> from llm_rag.summarizer import TemporalSummarizer
>>> summarizer = TemporalSummarizer(
...     graph_json_path="outputs/nx_temporal_event_graph.json",
...     ollama_model="qwen3",
... )
>>> result = summarizer.summarize("What happened after the earthquake?")
>>> print(result.answer)
>>> print(result.num_events_retrieved)
"""

from llm_rag import prompts


import os
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from llm_rag.deduplicator import EventDeduplicator
from llm_rag.base_client import create_llm_client
from llm_rag.prompts import (
    build_temporal_prompt,
    extract_temporal_edges_from_subgraph,
)
from llm_rag.ranker import EventRanker, RetrievalExplanation
from llm_rag.retriever import TemporalGraphRetriever


# ---------------------------------------------------------------------------
# Data container for a single summarisation result
# ---------------------------------------------------------------------------

@dataclass
class SummaryResult:
    """
    Structured output from :meth:`TemporalSummarizer.summarize`.

    Attributes
    ----------
    query : str
        The original user question.
    answer : str
        The LLM-generated answer / summary.
    num_events_retrieved : int
        Number of Event nodes in the retrieved subgraph.
    num_entities_retrieved : int
        Number of entity (Location/Org/Person) nodes in the subgraph.
    num_edges_retrieved : int
        Total edges in the retrieved subgraph.
    temporal_edges : list[tuple[str, str, str]]
        The BEFORE / AFTER / SIMILAR edges passed to the prompt.
    prompt_used : str
        The full prompt that was sent to the LLM (useful for debugging).
    latency_seconds : float
        Wall-clock seconds taken for the full summarise call.
    model_name : str
        Name of the Gemini model used.
    retrieval_explanation : RetrievalExplanation | None
        Detailed explanation of how events were retrieved, deduplicated,
        and ranked.  None when explanation is suppressed.
    """

    query: str
    answer: str
    num_events_retrieved: int = 0
    num_entities_retrieved: int = 0
    num_edges_retrieved: int = 0
    temporal_edges: list[tuple[str, str, str]] = field(default_factory=list)
    prompt_used: str = ""
    latency_seconds: float = 0.0
    model_name: str = ""
    retrieval_latency: float = 0.0
    generation_latency: float = 0.0
    retrieval_explanation: Optional[RetrievalExplanation] = None
    provider_name: str = ""

    def __str__(self) -> str:  # noqa: D105
        return (
            f"Query   : {self.query}\n"
            f"Events  : {self.num_events_retrieved}  "
            f"Entities: {self.num_entities_retrieved}  "
            f"Edges   : {self.num_edges_retrieved}\n"
            f"Latency : {self.latency_seconds:.2f}s  "
            f"(Retrieval: {self.retrieval_latency:.2f}s, Generation: {self.generation_latency:.2f}s)\n"
            f"Answer  :\n{self.answer}"
        )


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

class TemporalSummarizer:
    """
    End-to-end temporal GraphRAG summarizer.

    Wires together ``TemporalGraphRetriever``, ``EventDeduplicator``,
    ``EventRanker``, ``build_temporal_prompt``, and ``OllamaClient``
    into a single ``summarize(query)`` call.

    Parameters
    ----------
    graph_json_path : str
        Path to ``outputs/nx_temporal_event_graph.json``.
    model_name : str
        Embedding model key passed to ``EventEmbedder`` (must match the model
        used during pipeline execution — default ``"minilm"``).
    ollama_model : str
        Ollama model tag.  Defaults to ``"qwen3"`` (or the ``OLLAMA_MODEL``
        environment variable).
    ollama_host : str
        Base URL of the Ollama server.  Defaults to
        ``"http://localhost:11434"`` (or the ``OLLAMA_HOST`` env variable).
    top_k_seeds : int
        Number of vector-nearest Event nodes used as BFS seeds.
    hop_depth : int
        BFS expansion depth from each seed.
    max_events_in_prompt : int
        Maximum number of events injected into the prompt (prevents context
        overflow for large subgraphs).
    ollama_temperature : float
        LLM temperature.  Keep low (≤0.4) for factual news summarisation.
    ollama_max_tokens : int
        Maximum output tokens from the LLM.
    top_k_after_ranking : int
        Number of events to retain after intelligent ranking.

    Example
    -------
    >>> summarizer = TemporalSummarizer(
    ...     graph_json_path="outputs/nx_temporal_event_graph.json",
    ... )
    >>> result = summarizer.summarize("What happened before the tsunami warning?")
    >>> print(result)
    """

    def __init__(
        self,
        graph_json_path: str = "outputs/nx_temporal_event_graph.json",
        model_name: str = "minilm",
        ollama_model: str = os.environ.get("OLLAMA_MODEL", "qwen3:8b"),
        ollama_host: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        top_k_seeds: int = 5,
        hop_depth: int = 2,
        max_events_in_prompt: int = 20,
        ollama_temperature: float = 0.3,
        ollama_max_tokens: int = 1024,
        top_k_after_ranking: int = 15,
        llm_provider: str = os.environ.get("LLM_PROVIDER", "ollama"),
        llm_model: Optional[str] = None,
        groq_api_key: Optional[str] = None,
    ) -> None:
        self._retriever = TemporalGraphRetriever(
            graph_json_path=graph_json_path,
            model_name=model_name,
            top_k_seeds=top_k_seeds,
            hop_depth=hop_depth,
        )

        # Resolve model name: explicit llm_model > legacy ollama_model > default
        resolved_model = llm_model or ollama_model

        # Build kwargs for the provider factory
        llm_kwargs: dict = {
            "model_name": resolved_model,
            "temperature": ollama_temperature,
            "max_output_tokens": ollama_max_tokens,
        }
        if llm_provider == "ollama":
            llm_kwargs["host"] = ollama_host
        elif llm_provider == "groq":
            if groq_api_key:
                llm_kwargs["api_key"] = groq_api_key
            # If no key provided, GroqClient falls back to GROQ_API_KEY env var

        self._llm = create_llm_client(llm_provider, **llm_kwargs)

        self._deduplicator = EventDeduplicator()
        self._ranker = EventRanker(top_k=top_k_after_ranking)
        self._max_events_in_prompt = max_events_in_prompt

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def summarize(
        self,
        query: str,
        top_k_seeds: Optional[int] = None,
        hop_depth: Optional[int] = None,
        include_prompt_in_result: bool = True,
    ) -> SummaryResult:
        """
        Answer ``query`` using temporal GraphRAG.

        Pipeline: Retrieve → Deduplicate → Rank → Prompt → Generate

        Parameters
        ----------
        query : str
            Natural-language question about the news events.
        top_k_seeds : int | None
            Per-call override for the number of seed nodes.
        hop_depth : int | None
            Per-call override for BFS depth.
        include_prompt_in_result : bool
            If ``True``, the ``prompt_used`` field of :class:`SummaryResult`
            is populated with the full prompt.  Set to ``False`` to reduce
            memory usage in batch evaluation runs.

        Returns
        -------
        SummaryResult
            Structured result containing the generated answer and metadata.

        Raises
        ------
        ValueError
            If ``query`` is empty.
        RuntimeError
            If retrieval produces an empty subgraph or the LLM call fails.

        Example
        -------
        >>> result = summarizer.summarize("What events followed the cyclone?")
        >>> print(result.answer)
        """
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        t_start = time.time()

        # --- Stage 1: Graph Retrieval ---
        subgraph = self._retriever.search(
            query,
            top_k_seeds=top_k_seeds,
            hop_depth=hop_depth,
        )

        event_nodes = self._retriever.get_event_nodes(subgraph)
        entity_nodes = self._retriever.get_entity_nodes(subgraph)
        temporal_edges = extract_temporal_edges_from_subgraph(subgraph)
        total_retrieved = len(event_nodes)

        # --- Stage 2: Event Deduplication ---
        dedup_result = self._deduplicator.deduplicate(event_nodes)
        deduped_events = dedup_result.events
        total_after_dedup = len(deduped_events)

        # --- Stage 3: Intelligent Ranking ---
        # Get query embedding for semantic scoring
        query_embedding = None
        try:
            query_embedding = self._retriever._embedder.encode(query)
        except Exception:
            pass  # Fall back to retriever-provided scores

        # Determine anchor time for temporal proximity scoring
        anchor_time = None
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

        ranked_events, all_ranked = self._ranker.rank(
            deduped_events,
            query_embedding=query_embedding,
            anchor_time=anchor_time,
        )

        # --- Build retrieval explanation ---
        dedup_merge_dicts = []
        for merge in dedup_result.merges:
            dedup_merge_dicts.append({
                "canonical": merge.canonical_trigger,
                "aliases": merge.merged_aliases,
                "merged_ids": merge.merged_node_ids,
            })

        retrieval_explanation = self._ranker.build_explanation(
            ranked_events=all_ranked,
            anchor_text=anchor_text,
            anchor_similarity=anchor_similarity,
            temporal_direction=temporal_direction,
            total_retrieved=total_retrieved,
            total_after_dedup=total_after_dedup,
            dedup_merges=dedup_merge_dicts,
        )

        # --- Stage 4: Prompt Construction ---
        prompt = build_temporal_prompt(
            query=query,
            event_nodes=ranked_events,
            entity_nodes=entity_nodes,
            temporal_edges=temporal_edges,
            max_events=self._max_events_in_prompt,
            anchor_text=anchor_text or None,
            temporal_direction=temporal_direction or None,
        )
        # ----------------------------------------------------------
        # Save prompt for debugging
        # ----------------------------------------------------------
        os.makedirs("outputs", exist_ok=True)

        with open(
            "outputs/debug_prompt.txt",
            "w",
            encoding="utf-8",
        ) as f:
            f.write(prompt)
        t_retrieval = time.time() - t_start

        if subgraph.graph.get("no_anchor_found"):
            anchor_text_msg = subgraph.graph.get("anchor_text", "")
            answer = f"No event matching '{anchor_text_msg}' exists in the graph."
            latency = time.time() - t_start
            return SummaryResult(
                query=query,
                answer=answer,
                num_events_retrieved=0,
                num_entities_retrieved=0,
                num_edges_retrieved=0,
                temporal_edges=[],
                prompt_used=prompt if include_prompt_in_result else "",
                latency_seconds=latency,
                model_name=self._llm.model_name,
                retrieval_latency=t_retrieval,
                generation_latency=0.0,
                retrieval_explanation=retrieval_explanation,
                provider_name=self._llm.provider_name,
            )

        # --- Stage 5: LLM Generation ---
        t_gen_start = time.time()
        answer = self._llm.generate(prompt)
        t_generation = time.time() - t_gen_start

        latency = time.time() - t_start

        return SummaryResult(
            query=query,
            answer=answer,
            num_events_retrieved=len(ranked_events),
            num_entities_retrieved=len(entity_nodes),
            num_edges_retrieved=subgraph.number_of_edges(),
            temporal_edges=temporal_edges,
            prompt_used=prompt if include_prompt_in_result else "",
            latency_seconds=latency,
            model_name=self._llm.model_name,
            retrieval_latency=t_retrieval,
            generation_latency=t_generation,
            retrieval_explanation=retrieval_explanation,
            provider_name=self._llm.provider_name,
        )

    def batch_summarize(
        self,
        queries: list[str],
        include_prompt_in_result: bool = False,
    ) -> list[SummaryResult]:
        """
        Summarise a list of queries and return results in the same order.

        Useful for batch evaluation runs.  Errors on individual queries are
        caught and stored as results with ``answer = "ERROR: <message>"``.

        Parameters
        ----------
        queries : list[str]
        include_prompt_in_result : bool
            Set to ``True`` to retain the full prompt in each result.

        Returns
        -------
        list[SummaryResult]
        """
        results = []
        for idx, q in enumerate(queries, start=1):
            print(f"[{idx}/{len(queries)}] Processing: {q[:80]}")
            try:
                result = self.summarize(
                    q,
                    include_prompt_in_result=include_prompt_in_result,
                )
            except Exception as exc:  # noqa: BLE001
                result = SummaryResult(
                    query=q,
                    answer=f"ERROR: {exc}",
                    model_name=self._llm.model_name,
                )
            results.append(result)
        return results


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Requires a running Ollama server: `ollama serve`
    # and the model pulled:           `ollama pull qwen3`
    summarizer = TemporalSummarizer(
        graph_json_path="outputs/nx_temporal_event_graph.json",
    )
    test_query = "What events followed the earthquake?"
    result = summarizer.summarize(test_query)
    print("=" * 70)
    print(result)
    print("=" * 70)
    if result.retrieval_explanation:
        print(result.retrieval_explanation.format_text())
