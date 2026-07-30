import argparse
import json
import os
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Make `preprocessing.*` importable when running from different working directories.
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing.timestamp_normalizer import TimestampNormalizer


def _parse_iso_z(s: str) -> Optional[datetime]:
    if not s:
        return None
    s = s.strip()
    if not s:
        return None

    # Normalize trailing "Z" to "+00:00" so datetime.fromisoformat can parse it.
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"

    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _safe_cosine(u: list[float], v: list[float]) -> float:
    # Guard against empty / malformed embeddings.
    if not u or not v:
        return float("nan")
    if len(u) != len(v):
        # Best-effort: truncate to the smaller dim.
        m = min(len(u), len(v))
        u = u[:m]
        v = v[:m]
    u_arr = np.asarray(u, dtype=np.float32).reshape(1, -1)
    v_arr = np.asarray(v, dtype=np.float32).reshape(1, -1)
    return float(cosine_similarity(u_arr, v_arr)[0, 0])


@dataclass(frozen=True)
class EventNodeRef:
    record_idx: int
    event_idx: int

    @property
    def node_id(self) -> str:
        return f"event:{self.record_idx}:{self.event_idx}"


def build_temporal_event_graph(
    events_jsonl_path: str,
    *,
    window_days: int = 7,
    similarity_top_k: int = 3,
    similarity_threshold: float = 0.6,
    max_events: Optional[int] = None,
) -> nx.MultiDiGraph:
    """
    Builds a temporal event graph from `outputs/events.jsonl`.

    Nodes:
      - Event nodes
      - Entity nodes (Location/Org/Person)
    Edges:
      - HAS_LOCATION / HAS_ORG / HAS_PERSON
      - BEFORE / AFTER (event-time ordering within a window)
      - SIMILAR (embedding cosine similarity top-k)
    """

    G: nx.MultiDiGraph = nx.MultiDiGraph()

    # Temporarily store event-level embeddings + times for similarity / temporal edges.
    event_nodes: list[EventNodeRef] = []
    event_times: list[Optional[datetime]] = []
    event_embeddings: list[Optional[list[float]]] = []

    with open(events_jsonl_path, "r", encoding="utf-8") as f:
        for record_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            published_iso = record.get("published_iso", "") or ""

            event_objects = record.get("event_objects", []) or []
            context_embeddings = record.get("context_embeddings", []) or []

            # --- Rich context: article-level metadata ---
            article_title = record.get("title", "")
            article_url = record.get("url", "")
            article_source = record.get("source", "")
            article_sentences = record.get("sentences", []) or []

            # We align embeddings by index. If they're missing, we just use None.
            for event_idx, event_obj in enumerate(event_objects):
                if max_events is not None and len(event_nodes) >= max_events:
                    break

                ref = EventNodeRef(record_idx=record_idx, event_idx=event_idx)
                event_nodes.append(ref)

                event_type = event_obj.get("event_type", "")
                trigger = event_obj.get("trigger", "")
                summary = event_obj.get("summary", "")
                locations = event_obj.get("locations", []) or []
                dates = event_obj.get("dates", []) or []
                organizations = event_obj.get("organizations", []) or []
                persons = event_obj.get("persons", []) or []

                # Preferred event time: record published time. Fallback: first extracted DATE.
                time_iso = published_iso
                if not time_iso and dates:
                    time_iso = TimestampNormalizer.normalize(dates[0]) if dates else ""
                time_dt = _parse_iso_z(time_iso)

                emb = None
                if event_idx < len(context_embeddings):
                    emb = context_embeddings[event_idx]

                event_times.append(time_dt)
                event_embeddings.append(emb)

                # --- Rich context: find the original sentence containing the trigger ---
                original_sentence = ""
                if trigger and article_sentences:
                    trigger_lower = trigger.lower()
                    for sent in article_sentences:
                        if trigger_lower in sent.lower():
                            original_sentence = sent.strip()
                            break

                G.add_node(
                    ref.node_id,
                    node_type="Event",
                    record_idx=record_idx,
                    event_idx=event_idx,
                    event_type=event_type,
                    trigger=trigger,
                    summary=summary,
                    time_iso=time_iso,
                    embedding=emb or [],
                    # --- Rich context fields (new) ---
                    original_sentence=original_sentence,
                    source_title=article_title,
                    source_url=article_url,
                    source_domain=article_source,
                    locations=locations,
                    organizations=organizations,
                    persons=persons,
                    dates=dates,
                )

                # Entity nodes + edges (from event -> entity).
                def add_entity(label: str, name: str, edge_rel: str) -> None:
                    name = (name or "").strip()
                    if not name:
                        return
                    ent_id = f"entity:{label}:{name.lower()}"
                    G.add_node(
                        ent_id,
                        node_type=label,
                        name=name,
                    )
                    G.add_edge(ref.node_id, ent_id, rel=edge_rel)

                for loc in locations:
                    add_entity("Location", loc, "HAS_LOCATION")
                for org in organizations:
                    add_entity("Org", org, "HAS_ORG")
                for person in persons:
                    add_entity("Person", person, "HAS_PERSON")

            if max_events is not None and len(event_nodes) >= max_events:
                break

    # --- Temporal edges (BEFORE / AFTER) ---
    window_seconds = window_days * 24 * 60 * 60
    indexed = [
        (i, dt)
        for i, dt in enumerate(event_times)
        if dt is not None
    ]
    # Sort by time so we only consider near-future events.
    indexed.sort(key=lambda x: x[1])  # (event_i, dt)

    max_temporal_edges_per_node = 10
    for a_pos, (a_i, a_dt) in enumerate(indexed):
        edges_added = 0
        for b_pos in range(a_pos + 1, len(indexed)):
            b_i, b_dt = indexed[b_pos]
            dt_delta = (b_dt - a_dt).total_seconds()
            if dt_delta < 0:
                continue
            if dt_delta > window_seconds:
                break

            u = event_nodes[a_i].node_id
            v = event_nodes[b_i].node_id

            # BEFORE and AFTER as explicit directed relations.
            G.add_edge(u, v, rel="BEFORE")
            G.add_edge(v, u, rel="AFTER")
            edges_added += 1
            if edges_added >= max_temporal_edges_per_node:
                break

    # --- Similarity edges (SIMILAR) ---
    # Only use events that have embeddings.
    emb_indices = [i for i, e in enumerate(event_embeddings) if e is not None and len(e) > 0]
    if len(emb_indices) >= 2:
        emb_matrix = np.asarray([event_embeddings[i] for i in emb_indices], dtype=np.float32)
        # Normalize rows once for fast dot-product cosine similarity
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        norm_matrix = emb_matrix / norms

        # Chunked batch matrix multiplication to avoid allocating massive N x N matrix in RAM
        batch_size = 1000
        n_embeddings = len(emb_indices)
        for b_start in range(0, n_embeddings, batch_size):
            b_end = min(b_start + batch_size, n_embeddings)
            # Dot product of batch (B x D) with transposed full matrix (D x N) -> (B x N)
            sub_sims = np.dot(norm_matrix[b_start:b_end], norm_matrix.T)

            for local_idx, ii in enumerate(range(b_start, b_end)):
                i = emb_indices[ii]
                sims = sub_sims[local_idx]
                sorted_j = np.argsort(-sims)

                added = 0
                for jj in sorted_j:
                    if jj == ii:
                        continue
                    s_val = float(sims[jj])
                    if math.isnan(s_val) or s_val < similarity_threshold:
                        break

                    j = emb_indices[jj]
                    u = event_nodes[i].node_id
                    v = event_nodes[j].node_id
                    G.add_edge(u, v, rel="SIMILAR", weight=s_val)
                    added += 1
                    if added >= similarity_top_k:
                        break

    return G


def export_nx_to_json(G: nx.MultiDiGraph, path: str) -> None:
    nodes = []
    for node_id, attrs in G.nodes(data=True):
        nodes.append({"id": node_id, **attrs})

    edges = []
    for u, v, key, attrs in G.edges(keys=True, data=True):
        edges.append({"u": u, "v": v, "key": str(key), **attrs})

    payload = {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "nodes": nodes,
        "edges": edges,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    # Prefer the unified pipeline entry point for NetworkX + Neo4j export:
    #   python temporal_graph/run_graph_pipeline.py --export_neo4j
    parser = argparse.ArgumentParser(
        description="Build a temporal event graph from briefly-llm outputs/events.jsonl"
    )
    parser.add_argument(
        "--events_path",
        type=str,
        default="outputs/events.jsonl",
        help="Path to outputs/events.jsonl",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default="outputs/nx_temporal_event_graph.json",
        help="Where to write the exported NetworkX graph JSON",
    )
    parser.add_argument("--window_days", type=int, default=7)
    parser.add_argument("--similarity_top_k", type=int, default=3)
    parser.add_argument("--similarity_threshold", type=float, default=0.6)
    parser.add_argument("--max_events", type=int, default=None)
    args = parser.parse_args()

    G = build_temporal_event_graph(
        args.events_path,
        window_days=args.window_days,
        similarity_top_k=args.similarity_top_k,
        similarity_threshold=args.similarity_threshold,
        max_events=args.max_events,
    )

    export_nx_to_json(G, args.out_path)
    print(f"Wrote graph JSON to: {args.out_path}")
    print(f"Nodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}")


if __name__ == "__main__":
    main()

