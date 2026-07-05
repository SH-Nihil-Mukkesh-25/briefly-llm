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
    trigger = event.get("trigger", "Unknown")
    event_type = event.get("event_type", "Unknown")
    timestamp = event.get("time_iso", "Unknown")
    summary = event.get("summary", "No summary available.")

    # Rich context fields
    source_title = event.get("source_title", "")
    source_domain = event.get("source_domain", "")
    original_sentence = event.get("original_sentence", "")
    locations = event.get("locations") or []
    organizations = event.get("organizations") or []
    persons = event.get("persons") or []
    aliases = event.get("aliases") or []

    block = [
        f"================ EVENT {index} ================",
        f"Trigger    : {trigger}",
        f"Type       : {event_type}",
        f"Time       : {timestamp}",
    ]

    # Source attribution
    if source_title and source_domain:
        block.append(f'Source     : {source_domain} — "{source_title}"')
    elif source_title:
        block.append(f"Source     : {source_title}")
    elif source_domain:
        block.append(f"Source     : {source_domain}")

    # Inline entities
    if locations:
        block.append(f"Locations  : {', '.join(locations[:5])}")
    if organizations:
        block.append(f"Orgs       : {', '.join(organizations[:5])}")
    if persons:
        block.append(f"Persons    : {', '.join(persons[:5])}")

    # Aliases from deduplication
    if aliases:
        block.append(f"Also called: {', '.join(aliases)}")

    block.append("")
    block.append("Summary:")
    block.append(summary)

    # Original sentence provides grounding evidence
    if original_sentence:
        block.append("")
        block.append("Original Sentence:")
        block.append(f'"{original_sentence}"')

    return "\n".join(block)


def _format_event_line(event: dict, index: int) -> str:
    trigger = event.get("trigger", "Unknown")
    event_type = event.get("event_type", "Unknown")
    timestamp = event.get("time_iso", "Unknown")
    summary = (event.get("summary") or "No summary available.").strip()
    return f"{index}. {timestamp} | {trigger} ({event_type}) - {summary}"


def _format_entity_section(
    entity_nodes: list[dict],
    max_names_per_type: int = 25,
) -> str:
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
            unique_names = sorted(set(names))
            displayed = unique_names[:max_names_per_type]
            suffix = ""
            if len(unique_names) > max_names_per_type:
                suffix = f" (+{len(unique_names) - max_names_per_type} more)"
            lines.append(f"  {label}s : {', '.join(displayed)}{suffix}")

    return "\n".join(lines) if lines else "None identified."


def _format_temporal_relations(
    temporal_edges: list[tuple[str, str, str]],
    event_nodes: list[dict],
) -> str:
    """
    Format temporal relations using human-readable event labels
    instead of internal graph node IDs.
    """

    if not temporal_edges:
        return "No explicit temporal ordering available."

    # ----------------------------------------------------------
    # Build node_id -> readable label lookup
    # ----------------------------------------------------------
    event_lookup = {}

    for idx, event in enumerate(event_nodes, start=1):

        node_id = event.get("node_id", "")

        trigger = event.get("trigger", "Unknown")
        summary = (event.get("summary") or "").strip()
        event_type = event.get("event_type", "")
        timestamp = event.get("time_iso", "")

        # Prefer summary, then trigger
        if summary:
            label = f"[Event {idx}] {trigger}: {summary}"
        else:
            label = f"[Event {idx}] {trigger}"

        if timestamp:
            label += f" ({timestamp})"

        event_lookup[node_id] = label

    # ----------------------------------------------------------
    # Render relations
    # ----------------------------------------------------------
    lines = []
    seen = set()

    for src, dst, rel in temporal_edges:

        key = (src, dst, rel)

        if key in seen:
            continue

        seen.add(key)

        if src not in event_lookup or dst not in event_lookup:
            continue

        src_label = event_lookup[src]
        dst_label = event_lookup[dst]

        if rel == "BEFORE":
            relation = "BEFORE"

        elif rel == "AFTER":
            relation = "AFTER"

        elif rel == "SIMILAR":
            relation = "SIMILAR TO"

        else:
            relation = rel

        lines.append(
            f"""• {src_label}
    {relation}
  {dst_label}"""
        )

    return "\n\n".join(lines) if lines else "No explicit temporal ordering available."


# ---------------------------------------------------------------------------
# Public prompt builders
# ---------------------------------------------------------------------------

_SYSTEM_PREAMBLE = """\
You are an expert analyst of real-world news events and temporal reasoning.

You are given a structured timeline extracted from a temporal knowledge graph.
Each event includes its trigger word, type, timestamp, source article,
original sentence, and related entities.

CRITICAL RULES — you MUST follow all of these:

1. Answer ONLY using the provided retrieval context. Do NOT use outside knowledge.
2. NEVER infer causality from temporal ordering alone.
   "A happened BEFORE B" means A preceded B in time — it does NOT mean A caused B.
   State causal relationships ONLY when the context explicitly describes causation.
3. Clearly distinguish between:
   (a) Explicitly stated facts from the source text
   (b) Temporal co-occurrence (events that happened near each other in time)
   (c) Your uncertainty about relationships
4. If the retrieved evidence is insufficient to fully answer the question, state:
   "The available evidence is insufficient to fully answer this question."
   Then provide what CAN be answered from the context.
5. When referencing events, cite them by their Event number (e.g., [Event 3])
   so the reader can trace your reasoning back to the evidence.
6. NEVER speculate, hallucinate, or fabricate information not present in the context.
7. NEVER refer to internal node IDs such as event:123:0.
8. Use the original sentences and source attributions to ground your answer.
9. Produce a clear, chronological, evidence-grounded answer suitable for a news reader.
10. When multiple events are relevant, focus on the most important ones and
    briefly mention others.
"""



def build_temporal_prompt(
    query: str,
    event_nodes: list[dict],
    entity_nodes: Optional[list[dict]] = None,
    temporal_edges: Optional[list[tuple[str, str, str]]] = None,
    max_events: int = 20,
    anchor_text: Optional[str] = None,
    temporal_direction: Optional[str] = None,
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
    anchor_text : str | None
        Parsed anchor phrase for temporal questions, e.g. ``"earthquake"``.
    temporal_direction : str | None
        Parsed temporal direction: ``"after"``, ``"before"``, or ``"during"``.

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
    relations_section = _format_temporal_relations(
        temporal_edges,
        clipped_events,
    )

    if anchor_text:
        anchor_events = [event for event in clipped_events if event.get("is_anchor")]
        related_events = [event for event in clipped_events if not event.get("is_anchor")]

        if anchor_events:
            anchor_section = "\n\n".join(
                _format_event_block(event, idx)
                for idx, event in enumerate(anchor_events, start=1)
            )
        else:
            anchor_section = f"No event matching '{anchor_text}' exists in the graph."

        direction_label = {
            "after": "after it",
            "before": "before it",
            "during": "during it",
        }.get(temporal_direction or "", "near it")

        if related_events:
            related_section = "\n".join(
                _format_event_line(event, idx)
                for idx, event in enumerate(related_events, start=1)
            )
        else:
            related_section = f"No events occurring {direction_label} were retrieved."

        prompt = f"""{_SYSTEM_PREAMBLE}
=======================================================
TEMPORAL RETRIEVAL CONTEXT
=======================================================

Anchor query:
{anchor_text}

Anchor event:
{anchor_section}

Events occurring {direction_label}:
{related_section}

--- Entities Involved ---
{entity_section}

--- Local Temporal Relations ---
{relations_section}

=======================================================
QUESTION
=======================================================
{query}
"""
        return prompt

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
