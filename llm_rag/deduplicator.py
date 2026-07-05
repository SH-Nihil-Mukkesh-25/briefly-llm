"""
llm_rag/deduplicator.py
=======================
Event deduplication for the Briefly-LLM GraphRAG pipeline.

Merges near-duplicate event nodes that refer to the same real-world event
before they reach the prompt.  This prevents the LLM from seeing redundant
descriptions like "earthquake", "the earthquake", "quake", and "magnitude 6.2
earthquake" as four separate events.

Deduplication Signals
---------------------
* **Trigger similarity**   (0.35) — normalised string match + fuzzy ratio
* **Semantic similarity**  (0.30) — cosine similarity of event embeddings
* **Temporal overlap**     (0.20) — same date/time within a threshold
* **Entity overlap**       (0.15) — Jaccard similarity of linked entities

Two events are merged when their combined similarity score ≥ 0.80.

Usage Example
-------------
>>> from llm_rag.deduplicator import EventDeduplicator
>>> dedup = EventDeduplicator()
>>> canonical_events = dedup.deduplicate(event_list)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from typing import Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _parse_time(value: object) -> Optional[datetime]:
    """Parse an ISO timestamp string, returning None on failure."""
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
class DeduplicationMerge:
    """Record of a merge operation for transparency / explainability."""
    canonical_trigger: str
    merged_aliases: list[str]
    merged_node_ids: list[str]
    similarity_score: float


@dataclass
class DeduplicationResult:
    """Output of the deduplication stage."""
    events: list[dict]
    merges: list[DeduplicationMerge] = field(default_factory=list)
    total_before: int = 0
    total_after: int = 0


# ---------------------------------------------------------------------------
# Core deduplicator
# ---------------------------------------------------------------------------

class EventDeduplicator:
    """
    Merges near-duplicate events using a multi-signal similarity score.

    Parameters
    ----------
    merge_threshold : float
        Combined similarity score at or above which two events are merged.
        Default ``0.80``.
    w_trigger : float
        Weight for trigger-word similarity.  Default ``0.35``.
    w_semantic : float
        Weight for embedding cosine similarity.  Default ``0.30``.
    w_temporal : float
        Weight for temporal overlap.  Default ``0.20``.
    w_entity : float
        Weight for entity-set overlap.  Default ``0.15``.
    temporal_window_hours : float
        Two events are considered temporally overlapping if their timestamps
        differ by at most this many hours.  Default ``24.0``.
    """

    def __init__(
        self,
        merge_threshold: float = 0.80,
        w_trigger: float = 0.35,
        w_semantic: float = 0.30,
        w_temporal: float = 0.20,
        w_entity: float = 0.15,
        temporal_window_hours: float = 24.0,
    ) -> None:
        self.merge_threshold = merge_threshold
        self.w_trigger = w_trigger
        self.w_semantic = w_semantic
        self.w_temporal = w_temporal
        self.w_entity = w_entity
        self.temporal_window_hours = temporal_window_hours

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def deduplicate(self, events: list[dict]) -> DeduplicationResult:
        """
        Merge near-duplicate events and return a deduplicated list.

        Parameters
        ----------
        events : list[dict]
            Event-node dicts as returned by
            ``TemporalGraphRetriever.get_event_nodes()``.

        Returns
        -------
        DeduplicationResult
            Contains the deduplicated event list and merge metadata.
        """
        if len(events) <= 1:
            return DeduplicationResult(
                events=list(events),
                total_before=len(events),
                total_after=len(events),
            )

        n = len(events)
        # Union-Find for clustering
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        # Pre-compute per-event features
        triggers_norm = [_normalize_text(e.get("trigger", "")) for e in events]
        times = [_parse_time(e.get("time_iso")) for e in events]
        entity_sets = [self._extract_entity_set(e) for e in events]
        embeddings = [e.get("embedding") for e in events]

        # Pairwise comparison
        for i in range(n):
            for j in range(i + 1, n):
                score = self._pairwise_similarity(
                    triggers_norm[i], triggers_norm[j],
                    embeddings[i], embeddings[j],
                    times[i], times[j],
                    entity_sets[i], entity_sets[j],
                )
                if score >= self.merge_threshold:
                    union(i, j)

        # Build clusters
        clusters: dict[int, list[int]] = {}
        for i in range(n):
            root = find(i)
            clusters.setdefault(root, []).append(i)

        # Merge each cluster into a canonical event
        canonical_events: list[dict] = []
        merges: list[DeduplicationMerge] = []

        for root, members in clusters.items():
            if len(members) == 1:
                canonical_events.append(events[members[0]])
                continue

            # Pick the member with the highest retrieval score as canonical
            best_idx = max(
                members,
                key=lambda i: events[i].get("retrieval_score", 0.0),
            )
            canonical = dict(events[best_idx])

            # Collect all unique metadata from merged events
            all_triggers = list(dict.fromkeys(
                triggers_norm[m] for m in members if triggers_norm[m]
            ))
            all_node_ids = [events[m].get("node_id", "") for m in members]
            all_sentences = []
            all_locations: list[str] = []
            all_orgs: list[str] = []
            all_persons: list[str] = []

            for m in members:
                ev = events[m]
                sent = (ev.get("original_sentence") or "").strip()
                if sent and sent not in all_sentences:
                    all_sentences.append(sent)
                all_locations.extend(ev.get("locations") or [])
                all_orgs.extend(ev.get("organizations") or [])
                all_persons.extend(ev.get("persons") or [])

            # Use earliest timestamp
            valid_times = [times[m] for m in members if times[m] is not None]
            if valid_times:
                earliest = min(valid_times)
                canonical["time_iso"] = earliest.isoformat()

            # Merge entity lists (deduplicated, order-preserving)
            canonical["locations"] = list(dict.fromkeys(all_locations))
            canonical["organizations"] = list(dict.fromkeys(all_orgs))
            canonical["persons"] = list(dict.fromkeys(all_persons))

            # Add all original sentences
            if all_sentences:
                canonical["original_sentence"] = all_sentences[0]
                if len(all_sentences) > 1:
                    canonical["additional_sentences"] = all_sentences[1:]

            # Record aliases
            aliases = [t for t in all_triggers if t != triggers_norm[best_idx]]
            if aliases:
                canonical["aliases"] = aliases

            canonical_events.append(canonical)

            merges.append(DeduplicationMerge(
                canonical_trigger=canonical.get("trigger", ""),
                merged_aliases=aliases,
                merged_node_ids=all_node_ids,
                similarity_score=self.merge_threshold,
            ))

        return DeduplicationResult(
            events=canonical_events,
            merges=merges,
            total_before=n,
            total_after=len(canonical_events),
        )

    # ------------------------------------------------------------------
    # Private similarity helpers
    # ------------------------------------------------------------------

    def _pairwise_similarity(
        self,
        trigger_a: str,
        trigger_b: str,
        emb_a: Optional[list[float]],
        emb_b: Optional[list[float]],
        time_a: Optional[datetime],
        time_b: Optional[datetime],
        entities_a: set[str],
        entities_b: set[str],
    ) -> float:
        """Compute weighted multi-signal similarity between two events."""

        # 1. Trigger similarity
        trigger_sim = self._trigger_similarity(trigger_a, trigger_b)

        # 2. Semantic similarity
        semantic_sim = self._semantic_similarity(emb_a, emb_b)

        # 3. Temporal overlap
        temporal_sim = self._temporal_similarity(time_a, time_b)

        # 4. Entity overlap
        entity_sim = self._entity_similarity(entities_a, entities_b)

        return (
            self.w_trigger * trigger_sim
            + self.w_semantic * semantic_sim
            + self.w_temporal * temporal_sim
            + self.w_entity * entity_sim
        )

    @staticmethod
    def _trigger_similarity(a: str, b: str) -> float:
        """Combined exact-match, containment, and fuzzy similarity."""
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0
        # Containment check (e.g., "earthquake" in "magnitude 6.2 earthquake")
        if a in b or b in a:
            return 0.85
        # Fuzzy string similarity
        return SequenceMatcher(None, a, b).ratio()

    @staticmethod
    def _semantic_similarity(
        emb_a: Optional[list[float]],
        emb_b: Optional[list[float]],
    ) -> float:
        """Cosine similarity between embedding vectors."""
        if not emb_a or not emb_b:
            return 0.0
        a = np.asarray(emb_a, dtype=np.float32).reshape(1, -1)
        b = np.asarray(emb_b, dtype=np.float32).reshape(1, -1)
        return float(cosine_similarity(a, b)[0][0])

    def _temporal_similarity(
        self,
        time_a: Optional[datetime],
        time_b: Optional[datetime],
    ) -> float:
        """1.0 if within temporal window, decaying to 0.0 outside."""
        if time_a is None or time_b is None:
            return 0.5  # Unknown → assume possible overlap
        delta_hours = abs((time_a - time_b).total_seconds()) / 3600.0
        if delta_hours <= self.temporal_window_hours:
            return 1.0
        # Linear decay over 2× the window
        return max(0.0, 1.0 - (delta_hours - self.temporal_window_hours) / self.temporal_window_hours)

    @staticmethod
    def _entity_similarity(a: set[str], b: set[str]) -> float:
        """Jaccard similarity of entity sets."""
        if not a and not b:
            return 0.5  # Both empty → assume possible overlap
        if not a or not b:
            return 0.0
        intersection = len(a & b)
        union = len(a | b)
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _extract_entity_set(event: dict) -> set[str]:
        """Collect all named entities from an event into a normalised set."""
        entities: set[str] = set()
        for key in ("locations", "organizations", "persons"):
            for name in (event.get(key) or []):
                normalised = name.strip().lower()
                if normalised:
                    entities.add(normalised)
        return entities
"""
Description: Deduplicator module for the Briefly-LLM GraphRAG pipeline.
"""

