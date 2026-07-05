"""
llm_rag/ranker.py
=================
Intelligent event ranking and retrieval explainability for the Briefly-LLM
GraphRAG pipeline.

Scores each retrieved event using a weighted combination of:
  * Semantic similarity  (query ↔ event embedding)
  * Graph relevance      (anchor distance, edge confidence)
  * Temporal proximity   (anchor time ↔ event time)
  * Retrieval confidence (anchor match score)

After scoring, retains only the top-K highest-quality events before prompt
construction.  Also produces a human-readable ``RetrievalExplanation`` that
documents *why* each event was selected.

Usage Example
-------------
>>> from llm_rag.ranker import EventRanker
>>> ranker = EventRanker(top_k=15)
>>> ranked, explanation = ranker.rank(events, query_embedding=q_emb)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_time(value: object) -> Optional[datetime]:
    """Parse an ISO timestamp, returning None on failure."""
    if not value:
        return None
    text = str(value)
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RankedEvent:
    """A single event with its computed ranking scores."""
    event: dict
    semantic_score: float = 0.0
    graph_score: float = 0.0
    temporal_score: float = 0.0
    confidence_score: float = 0.0
    final_score: float = 0.0
    rank: int = 0
    reason: str = ""


@dataclass
class RetrievalExplanation:
    """
    Human-readable explanation of the retrieval and ranking process.

    Provides a complete audit trail from query → anchor → retrieved events
    → ranked events → final context.
    """
    anchor_event: str = ""
    anchor_similarity: float = 0.0
    temporal_direction: str = ""
    ranked_events: list[dict] = field(default_factory=list)
    dedup_merges: list[dict] = field(default_factory=list)
    total_retrieved: int = 0
    total_after_dedup: int = 0
    total_after_ranking: int = 0

    def format_text(self) -> str:
        """Render a human-readable explanation string."""
        lines = []
        lines.append("  RETRIEVAL EXPLANATION:")
        lines.append("  " + "-" * 50)

        if self.anchor_event:
            lines.append(
                f"  Anchor Event: {self.anchor_event} "
                f"(similarity: {self.anchor_similarity:.2f})"
            )
            if self.temporal_direction:
                lines.append(f"  Direction   : {self.temporal_direction}")
            lines.append("")

        if self.ranked_events:
            lines.append(f"  {'Rank':<6}{'Event':<30}{'Score':<8}{'Reason'}")
            lines.append(f"  {'----':<6}{'----':<30}{'-----':<8}{'------'}")
            for entry in self.ranked_events[:20]:
                lines.append(
                    f"  {entry['rank']:<6}"
                    f"{entry['trigger']:<30}"
                    f"{entry['score']:<8.3f}"
                    f"{entry['reason']}"
                )
            if len(self.ranked_events) > 20:
                lines.append(f"  ... and {len(self.ranked_events) - 20} more")
            lines.append("")

        if self.dedup_merges:
            lines.append("  Deduplication Merges:")
            for merge in self.dedup_merges:
                canonical = merge.get("canonical", "?")
                aliases = merge.get("aliases", [])
                if aliases:
                    lines.append(
                        f"    Merged -> {canonical} "
                        f"(aliases: {', '.join(aliases)})"
                    )
            lines.append("")

        lines.append(
            f"  Pipeline: {self.total_retrieved} retrieved -> "
            f"{self.total_after_dedup} after dedup -> "
            f"{self.total_after_ranking} after ranking"
        )
        lines.append("  " + "-" * 50)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core ranker
# ---------------------------------------------------------------------------

class EventRanker:
    """
    Multi-signal event ranker.

    Parameters
    ----------
    top_k : int
        Maximum number of events to retain after ranking.
        Default ``15``.
    w_semantic : float
        Weight for semantic similarity.  Default ``0.40``.
    w_graph : float
        Weight for graph relevance.  Default ``0.25``.
    w_temporal : float
        Weight for temporal proximity.  Default ``0.20``.
    w_confidence : float
        Weight for retrieval confidence.  Default ``0.15``.
    """

    def __init__(
        self,
        top_k: int = 15,
        w_semantic: float = 0.40,
        w_graph: float = 0.25,
        w_temporal: float = 0.20,
        w_confidence: float = 0.15,
    ) -> None:
        self.top_k = top_k
        self.w_semantic = w_semantic
        self.w_graph = w_graph
        self.w_temporal = w_temporal
        self.w_confidence = w_confidence

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rank(
        self,
        events: list[dict],
        query_embedding: Optional[list[float]] = None,
        anchor_time: Optional[str] = None,
    ) -> tuple[list[dict], list[RankedEvent]]:
        """
        Score and rank events, returning the top-K.

        Parameters
        ----------
        events : list[dict]
            Event-node dicts (may already contain ``retrieval_score``,
            ``semantic_score``, ``temporal_distance``, ``graph_confidence``
            from the retriever).
        query_embedding : list[float] | None
            The query's embedding vector for semantic scoring.
        anchor_time : str | None
            ISO timestamp of the anchor event for temporal proximity.

        Returns
        -------
        tuple[list[dict], list[RankedEvent]]
            (top-K event dicts ready for the prompt, full ranked event list)
        """
        if not events:
            return [], []

        anchor_dt = _parse_time(anchor_time)
        query_vec = None
        if query_embedding:
            query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)

        ranked: list[RankedEvent] = []

        for event in events:
            # --- Semantic score ---
            semantic = self._compute_semantic_score(event, query_vec)

            # --- Graph score ---
            graph = self._compute_graph_score(event)

            # --- Temporal score ---
            temporal = self._compute_temporal_score(event, anchor_dt)

            # --- Confidence score ---
            confidence = self._compute_confidence_score(event)

            # --- Final weighted score ---
            final = (
                self.w_semantic * semantic
                + self.w_graph * graph
                + self.w_temporal * temporal
                + self.w_confidence * confidence
            )

            # --- Build human-readable reason ---
            reason = self._build_reason(event, semantic, graph, temporal, confidence)

            ranked.append(RankedEvent(
                event=event,
                semantic_score=semantic,
                graph_score=graph,
                temporal_score=temporal,
                confidence_score=confidence,
                final_score=final,
                reason=reason,
            ))

        # Anchors always come first, then sort by final score
        ranked.sort(
            key=lambda r: (
                0 if r.event.get("is_anchor") else 1,
                -r.final_score,
            )
        )

        # Assign ranks
        for i, r in enumerate(ranked, start=1):
            r.rank = i

        # Select top-K
        top_ranked = ranked[:self.top_k]
        top_events = [r.event for r in top_ranked]

        return top_events, ranked

    def build_explanation(
        self,
        ranked_events: list[RankedEvent],
        anchor_text: str = "",
        anchor_similarity: float = 0.0,
        temporal_direction: str = "",
        total_retrieved: int = 0,
        total_after_dedup: int = 0,
        dedup_merges: Optional[list[dict]] = None,
    ) -> RetrievalExplanation:
        """
        Construct a RetrievalExplanation from ranked results.

        Parameters
        ----------
        ranked_events : list[RankedEvent]
            Full ranking output from :meth:`rank`.
        anchor_text : str
            The parsed anchor phrase.
        anchor_similarity : float
            Top anchor match score.
        temporal_direction : str
            "after", "before", or "during".
        total_retrieved : int
            Events before deduplication.
        total_after_dedup : int
            Events after deduplication.
        dedup_merges : list[dict] | None
            Merge records from the deduplicator.

        Returns
        -------
        RetrievalExplanation
        """
        explanation_events = []
        for r in ranked_events:
            explanation_events.append({
                "rank": r.rank,
                "trigger": r.event.get("trigger", "Unknown"),
                "score": round(r.final_score, 3),
                "semantic": round(r.semantic_score, 3),
                "graph": round(r.graph_score, 3),
                "temporal": round(r.temporal_score, 3),
                "confidence": round(r.confidence_score, 3),
                "reason": r.reason,
                "is_anchor": r.event.get("is_anchor", False),
            })

        return RetrievalExplanation(
            anchor_event=anchor_text,
            anchor_similarity=round(anchor_similarity, 3),
            temporal_direction=temporal_direction,
            ranked_events=explanation_events,
            dedup_merges=dedup_merges or [],
            total_retrieved=total_retrieved,
            total_after_dedup=total_after_dedup,
            total_after_ranking=min(self.top_k, len(ranked_events)),
        )

    # ------------------------------------------------------------------
    # Private scoring helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_semantic_score(
        event: dict,
        query_vec: Optional[np.ndarray],
    ) -> float:
        """Cosine similarity between query and event embedding."""
        # If the retriever already computed this, reuse it
        existing = event.get("semantic_score")
        if existing is not None:
            return float(existing)
        if query_vec is None:
            return 0.0
        emb = event.get("embedding")
        if not emb:
            return 0.0
        ev_vec = np.asarray(emb, dtype=np.float32).reshape(1, -1)
        return float(cosine_similarity(query_vec, ev_vec)[0][0])

    @staticmethod
    def _compute_graph_score(event: dict) -> float:
        """
        Score based on graph distance from the anchor and edge confidence.

        Events closer to the anchor (fewer hops) score higher.
        """
        distance = event.get("temporal_distance", 0)
        confidence = event.get("graph_confidence", 1.0)

        if event.get("is_anchor"):
            return 1.0

        # Distance decay: 1/(1+d)
        distance_score = 1.0 / (1.0 + distance)

        try:
            conf = float(confidence)
        except (TypeError, ValueError):
            conf = 1.0

        return 0.6 * distance_score + 0.4 * conf

    @staticmethod
    def _compute_temporal_score(
        event: dict,
        anchor_dt: Optional[datetime],
    ) -> float:
        """
        Score based on temporal proximity to the anchor event.

        Closer events score higher.  Events without timestamps get 0.5.
        """
        if event.get("is_anchor"):
            return 1.0
        if anchor_dt is None:
            return 0.5

        event_dt = _parse_time(event.get("time_iso"))
        if event_dt is None:
            return 0.5

        delta_hours = abs((event_dt - anchor_dt).total_seconds()) / 3600.0

        # Events within 24h get full score; linear decay out to 7 days
        if delta_hours <= 24.0:
            return 1.0
        max_hours = 7 * 24.0  # 7 days
        if delta_hours >= max_hours:
            return 0.1
        return 1.0 - 0.9 * ((delta_hours - 24.0) / (max_hours - 24.0))

    @staticmethod
    def _compute_confidence_score(event: dict) -> float:
        """Use the anchor match score or retrieval score as confidence."""
        if event.get("is_anchor"):
            return float(event.get("anchor_score", 1.0))
        return float(event.get("retrieval_score", 0.0))

    @staticmethod
    def _build_reason(
        event: dict,
        semantic: float,
        graph: float,
        temporal: float,
        confidence: float,
    ) -> str:
        """Build a concise human-readable reason for this event's retrieval."""
        parts = []

        if event.get("is_anchor"):
            parts.append("Anchor event")
        else:
            distance = event.get("temporal_distance", 0)
            if distance > 0:
                parts.append(f"{distance}-hop from anchor")

            if semantic >= 0.8:
                parts.append("strong semantic match")
            elif semantic >= 0.6:
                parts.append("semantic match")

            if temporal >= 0.9:
                parts.append("temporally close")

        return "; ".join(parts) if parts else "graph neighbour"
