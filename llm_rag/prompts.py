"""
llm_rag/prompts.py
==================
Temporal-aware prompt templates for the Briefly-LLM GraphRAG pipeline.

Design Principles
-----------------
* **Strict chronological ordering** — Event nodes are pre-sorted by
  ``time_iso`` before injection, so the LLM sees a timeline, not a random
  bag of facts.
* **Explicit relation hints** — BEFORE / AFTER / SIMILAR labels from the
  graph are surfaced inside the prompt so the LLM can reason about causality
  and temporal sequence without hallucinating ordering.
* **Entity context** — Location and Organisation nodes extracted from the
  subgraph are appended as grounding facts.
* **Minimal prompt length** — Only node attributes actually needed for
  temporal reasoning are included; raw embedding vectors are intentionally
  omitted.

Usage Example
-------------
>>> from llm_rag.prompts import build_temporal_prompt
>>> prompt = build_temporal_prompt(
...     query="What happened after the earthquake in Japan?",
...     event_nodes=[
...         {"node_id": "event:0:0", "event_type": "Natural Disaster",
...          "trigger": "earthquake", "summary": "6.2 magnitude quake hit Japan.",
...          "time_iso": "2026-04-10T08:00:00Z"},
...         {"node_id": "event:1:0", "event_type": "Natural Disaster",
...          "trigger": "tsunami", "summary": "Tsunami warning issued.",
...          "time_iso": "2026-04-10T09:00:00Z"},
...     ],
...     entity_nodes=[
...         {"node_id": "entity:Location:japan", "node_type": "Location", "name": "Japan"},
...     ],
...     temporal_edges=[
...         ("event:0:0", "event:1:0", "BEFORE"),
...     ],
... )
>>> print(prompt[:200])
"""

from __future__ import annotations

from typing import Optional


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _format_event_block(event: dict, index: int) -> str:
    """
    Render a single event node as a numbered, human-readable block.

    Parameters
    ----------
    event : dict
        Node attribute dict (as returned by
        ``TemporalGraphRetriever.get_event_nodes``).
    index : int
        1-based ordinal position in the chronological list.

    Returns
    -------
    str
    """
    time_str = event.get("time_iso") or "Unknown time"
    event_type = event.get("event_type") or "Unknown"
    trigger = event.get("trigger") or "unknown"
    summary = (event.get("summary") or "").strip()
    node_id = event.get("node_id", "")

    lines = [
        f"[Event {index}] ID: {node_id}",
        f"  Time      : {time_str}",
        f"  Type      : {event_type}",
        f"  Trigger   : {trigger}",
    ]
    if summary:
        lines.append(f"  Summary   : {summary}")

    return "\n".join(lines)


def _format_entity_section(entity_nodes: list[dict]) -> str:
    """
    Render a compact entity context section from Location, Org, and Person
    nodes.

    Parameters
    ----------
    entity_nodes : list[dict]
        Entity node dicts (``node_type`` in ``{"Location", "Org", "Person"}``).

    Returns
    -------
    str
    """
    if not entity_nodes:
        return "None identified."

    grouped: dict[str, list[str]] = {"Location": [], "Org": [], "Person": []}
    for node in entity_nodes:
        ntype = node.get("node_type", "")
        name = node.get("name", "").strip()
        if name and ntype in grouped:
            grouped[ntype].append(name)

    lines = []
    for label, names in grouped.items():
        if names:
            lines.append(f"  {label}s : {', '.join(sorted(set(names)))}")

    return "\n".join(lines) if lines else "None identified."


def _format_temporal_relations(temporal_edges: list[tuple[str, str, str]]) -> str:
    """
    Render the BEFORE / AFTER / SIMILAR edges as explicit ordering statements.

    Parameters
    ----------
    temporal_edges : list[tuple[str, str, str]]
        Each tuple is ``(source_node_id, target_node_id, relation)``.

    Returns
    -------
    str
    """
    if not temporal_edges:
        return "No explicit temporal ordering available."

    lines = []
    seen: set[tuple[str, str, str]] = set()
    for src, dst, rel in temporal_edges:
        key = (src, dst, rel)
        if key in seen:
            continue
        seen.add(key)

        if rel == "BEFORE":
            lines.append(f"  • {src}  BEFORE  {dst}")
        elif rel == "AFTER":
            lines.append(f"  • {src}  AFTER   {dst}")
        elif rel == "SIMILAR":
            lines.append(f"  • {src}  SIMILAR TO  {dst}")

    return "\n".join(lines) if lines else "No explicit temporal ordering available."


# ---------------------------------------------------------------------------
# Public prompt builders
# ---------------------------------------------------------------------------

_SYSTEM_PREAMBLE = """\
You are a precise news-event analyst with deep expertise in temporal reasoning.
You are given a user question and a structured context extracted from a temporal
knowledge graph of real-world news events.

Rules:
1. Base your answer **only** on the provided context.
2. Respect the chronological ordering signalled by BEFORE / AFTER relations.
3. Cite event IDs (e.g., [Event 1]) when referring to specific events.
4. If the context does not contain enough information, state that clearly — do
   NOT fabricate facts.
5. Produce a concise, coherent narrative summary that directly answers the
   question.
"""


def build_temporal_prompt(
    query: str,
    event_nodes: list[dict],
    entity_nodes: Optional[list[dict]] = None,
    temporal_edges: Optional[list[tuple[str, str, str]]] = None,
    max_events: int = 20,
) -> str:
    """
    Build a complete temporal-aware prompt ready for the LLM.

    The prompt consists of:
    1. A system preamble with strict reasoning rules.
    2. A chronologically ordered list of event blocks.
    3. An entity context section (locations, organisations, persons).
    4. Explicit BEFORE / AFTER / SIMILAR ordering relations.
    5. The user's question.

    Parameters
    ----------
    query : str
        The user's natural-language question.
    event_nodes : list[dict]
        Chronologically sorted event-node dicts from the retriever.
        Each dict must contain at minimum: ``node_id``, ``event_type``,
        ``trigger``, ``summary``, ``time_iso``.
    entity_nodes : list[dict] | None
        Entity-node dicts (Location, Org, Person).  Defaults to ``[]``.
    temporal_edges : list[tuple[str, str, str]] | None
        Edges as ``(src_id, dst_id, relation)`` tuples.  Defaults to ``[]``.
    max_events : int
        Truncate to this many events to avoid overshooting LLM context limits.
        Defaults to 20.

    Returns
    -------
    str
        The complete prompt string to be sent to the LLM.

    Example
    -------
    >>> prompt = build_temporal_prompt(
    ...     query="What happened after the flood?",
    ...     event_nodes=[{"node_id": "event:0:0", "event_type": "Natural Disaster",
    ...                   "trigger": "flood", "summary": "Severe flooding hit the delta.",
    ...                   "time_iso": "2026-03-10T00:00:00Z"}],
    ... )
    """
    entity_nodes = entity_nodes or []
    temporal_edges = temporal_edges or []

    # Cap the number of events to protect against context-length overflow.
    clipped_events = event_nodes[:max_events]

    # ---- Event timeline section ----
    if clipped_events:
        event_blocks = "\n\n".join(
            _format_event_block(ev, idx)
            for idx, ev in enumerate(clipped_events, start=1)
        )
    else:
        event_blocks = "No matching events were found in the knowledge graph."

    # ---- Entity section ----
    entity_section = _format_entity_section(entity_nodes)

    # ---- Temporal relations section ----
    relations_section = _format_temporal_relations(temporal_edges)

    prompt = f"""{_SYSTEM_PREAMBLE}
=======================================================
TEMPORAL EVENT CONTEXT
=======================================================

--- Chronological Event Timeline ---
{event_blocks}

--- Entities Involved ---
{entity_section}

--- Temporal Ordering Relations ---
{relations_section}

=======================================================
USER QUESTION
=======================================================
{query}

=======================================================
YOUR ANSWER
=======================================================
"""
    return prompt


def extract_temporal_edges_from_subgraph(
    subgraph,  # nx.MultiDiGraph — typed loosely to avoid a hard networkx import at top-level
    relations: frozenset[str] | None = None,
) -> list[tuple[str, str, str]]:
    """
    Collect all edges from a NetworkX subgraph whose ``rel`` attribute is in
    ``relations`` and return them as ``(src, dst, rel)`` triples.

    Parameters
    ----------
    subgraph : nx.MultiDiGraph
        Subgraph returned by :class:`~llm_rag.retriever.TemporalGraphRetriever`.
    relations : frozenset[str] | None
        Edge relations to include.  Defaults to
        ``{"BEFORE", "AFTER", "SIMILAR"}``.

    Returns
    -------
    list[tuple[str, str, str]]
    """
    if relations is None:
        relations = frozenset({"BEFORE", "AFTER", "SIMILAR"})

    edges = []
    for u, v, attrs in subgraph.edges(data=True):
        rel = attrs.get("rel", "")
        if rel in relations:
            edges.append((u, v, rel))
    return edges


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample_events = [
        {
            "node_id": "event:0:0",
            "event_type": "Natural Disaster",
            "trigger": "earthquake",
            "summary": "A 6.2 magnitude earthquake struck the coast of Japan.",
            "time_iso": "2026-04-10T08:00:00Z",
        },
        {
            "node_id": "event:1:0",
            "event_type": "Natural Disaster",
            "trigger": "tsunami",
            "summary": "A tsunami warning was issued following the earthquake.",
            "time_iso": "2026-04-10T09:15:00Z",
        },
    ]
    sample_entities = [
        {"node_id": "entity:Location:japan", "node_type": "Location", "name": "Japan"},
        {"node_id": "entity:Org:jma", "node_type": "Org", "name": "Japan Meteorological Agency"},
    ]
    sample_edges = [("event:0:0", "event:1:0", "BEFORE")]

    prompt = build_temporal_prompt(
        query="What events followed the earthquake in Japan?",
        event_nodes=sample_events,
        entity_nodes=sample_entities,
        temporal_edges=sample_edges,
    )
    print(prompt)
