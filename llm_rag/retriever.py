"""
llm_rag/retriever.py
====================
Hybrid retriever for the Briefly-LLM GraphRAG pipeline.

Strategy
--------
1. **Vector search** — Encode the user query with the same EventEmbedder
   (``minilm`` / all-MiniLM-L6-v2, 384-dim) that Member 1 used to produce
   ``context_embeddings``.  Cosine-similarity-rank every Event node stored in
   the exported NetworkX JSON graph and return the top-K seeds.

2. **Graph expansion** — Starting from the seed Event nodes, walk outward
   through a configurable set of edge relations and hop depth to collect a
   temporally and semantically enriched subgraph.

   Supported edge traversal directions
   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
   * ``BEFORE``           (forward-time)
   * ``AFTER``            (backward-time)
   * ``SIMILAR``          (semantic neighbours)
   * ``HAS_LOCATION``     (location context)
   * ``HAS_ORGANIZATION`` (organisation context; stored as ``HAS_ORG`` in NX)

The result is a small, query-focused subgraph that is passed directly to the
prompt builder.

Dependencies (all already in requirements.txt)
----------------------------------------------
* networkx
* numpy
* scikit-learn          (cosine_similarity)
* embeddings.embedder   (EventEmbedder — Member 1 reuse)

Usage Example
-------------
>>> from llm_rag.retriever import TemporalGraphRetriever
>>> retriever = TemporalGraphRetriever(
...     graph_json_path="outputs/nx_temporal_event_graph.json",
...     model_name="minilm",
... )
>>> subgraph = retriever.search("What happened after the earthquake in Japan?")
>>> print(subgraph.number_of_nodes(), subgraph.number_of_edges())
"""

import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from typing import Optional

import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Make the project root importable regardless of where this module is called
# from.  This mirrors the same pattern already used in temporal_graph/.
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from embeddings.embedder import EventEmbedder  # Member 1 reuse


_TEMPORAL_QUERY_PATTERNS: tuple[tuple[str, str], ...] = (
    ("prior_to", r"\bprior\s+to\s+(?P<anchor>[^?.!,;]+)"),
    ("following", r"\bfollowing\s+(?P<anchor>[^?.!,;]+)"),
    ("after", r"\bafter\s+(?P<anchor>[^?.!,;]+)"),
    ("before", r"\bbefore\s+(?P<anchor>[^?.!,;]+)"),
    ("during", r"\bduring\s+(?P<anchor>[^?.!,;]+)"),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "for",
        "in",
        "it",
        "of",
        "on",
        "the",
        "to",
        "what",
        "when",
        "where",
        "who",
        "why",
    }
)


@dataclass(frozen=True)
class TemporalQuestion:
    """Parsed temporal intent and anchor phrase from a user query."""

    direction: str
    anchor_text: str


@dataclass(frozen=True)
class AnchorMatch:
    """Ranked event candidate for the parsed anchor phrase."""

    node_id: str
    score: float
    semantic_score: float
    lexical_score: float


# ---------------------------------------------------------------------------
# Edge relations to traverse during graph expansion.
# ``HAS_ORG`` is the NetworkX internal key; ``HAS_ORGANIZATION`` is the
# Neo4j alias — both are accepted so the retriever works with either source.
# ---------------------------------------------------------------------------
_TRAVERSAL_RELATIONS: frozenset[str] = frozenset(
    {
        "BEFORE",
        "AFTER",
        "SIMILAR",
        "HAS_LOCATION",
        "HAS_ORGANIZATION",
        "HAS_ORG",      # internal NetworkX label used by the graph builder
    }
)


class TemporalGraphRetriever:
    """
    Hybrid vector + temporal-graph retriever.

    Parameters
    ----------
    graph_json_path : str
        Path to ``outputs/nx_temporal_event_graph.json`` produced by Member 2.
    model_name : str
        Embedding model key passed to ``EventEmbedder``.  Must match the model
        used during pipeline execution so that query and node vectors lie in
        the same space.  Defaults to ``"minilm"`` (all-MiniLM-L6-v2, 384-dim).
    top_k_seeds : int
        Number of most-similar Event nodes to use as BFS seeds.
    hop_depth : int
        Number of edge hops to expand from each seed node.
    traversal_relations : frozenset[str] | None
        Edge relation types to follow during expansion.  Defaults to the
        module-level ``_TRAVERSAL_RELATIONS`` set.
    """

    def __init__(
        self,
        graph_json_path: str = "outputs/nx_temporal_event_graph.json",
        model_name: str = "minilm",
        top_k_seeds: int = 5,
        hop_depth: int = 2,
        max_retrieved_events: int = 50,
        traversal_relations: Optional[frozenset[str]] = None,
    ) -> None:
        self.graph_json_path = graph_json_path
        self.top_k_seeds = top_k_seeds
        self.hop_depth = hop_depth
        self.max_retrieved_events = max_retrieved_events
        self.traversal_relations = traversal_relations or _TRAVERSAL_RELATIONS

        # Load the embedding model once at construction time.
        self._embedder = EventEmbedder(model_name=model_name)

        # Load the serialised NetworkX graph once at construction time.
        self._graph: nx.MultiDiGraph = self._load_graph(graph_json_path)

        # Pre-extract Event nodes and their embedding arrays for fast lookup.
        self._event_node_ids: list[str] = []
        self._event_embeddings: list[list[float]] = []
        self._event_search_texts: dict[str, str] = {}
        self._event_search_tokens: dict[str, set[str]] = {}
        self._event_entities: dict[str, list[str]] = {}
        self._index_event_nodes()
        self._index_event_search_text()

    # ------------------------------------------------------------------
    # Graph loading helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_graph(path: str) -> nx.MultiDiGraph:
        """
        Deserialise a NetworkX MultiDiGraph from the JSON format written by
        ``temporal_event_graph_builder.export_nx_to_json``.

        Parameters
        ----------
        path : str
            File system path to the graph JSON file.

        Returns
        -------
        nx.MultiDiGraph

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If the JSON payload is malformed.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Graph JSON not found at '{path}'.  "
                "Run `python temporal_graph/run_graph_pipeline.py` first."
            )

        with open(path, "r", encoding="utf-8") as f:
            payload: dict = json.load(f)

        if "nodes" not in payload or "edges" not in payload:
            raise ValueError(
                f"Graph JSON at '{path}' is missing 'nodes' or 'edges' keys."
            )

        G: nx.MultiDiGraph = nx.MultiDiGraph()

        for node_data in payload["nodes"]:
            node_id = node_data.pop("id")
            G.add_node(node_id, **node_data)

        for edge_data in payload["edges"]:
            u = edge_data.pop("u")
            v = edge_data.pop("v")
            _key = edge_data.pop("key", None)
            G.add_edge(u, v, **edge_data)

        return G

    def _index_event_nodes(self) -> None:
        """
        Walk all graph nodes and collect those with ``node_type == "Event"``
        that carry a non-empty embedding array.  Used for fast vector lookup.
        """
        for node_id, attrs in self._graph.nodes(data=True):
            if attrs.get("node_type") != "Event":
                continue
            emb = attrs.get("embedding") or []
            if emb:
                self._event_node_ids.append(node_id)
                self._event_embeddings.append(emb)

    def _index_event_search_text(self) -> None:
        """
        Build lexical search text for anchor matching.

        The exported graph may contain only ``trigger`` and ``summary`` today,
        but this also consumes richer fields when they exist: event text,
        normalized text, aliases, and linked entity names.
        """
        for node_id, attrs in self._graph.nodes(data=True):
            if attrs.get("node_type") != "Event":
                continue

            linked_entities = self._linked_entity_names(node_id)
            pieces: list[str] = []
            for key in (
                "trigger",
                "summary",
                "event_type",
                "text",
                "event_text",
                "normalized_text",
                "aliases",
            ):
                value = attrs.get(key)
                if isinstance(value, list):
                    pieces.extend(str(item) for item in value)
                elif value:
                    pieces.append(str(value))
            pieces.extend(linked_entities)

            search_text = " ".join(pieces)
            self._event_entities[node_id] = linked_entities
            self._event_search_texts[node_id] = search_text
            self._event_search_tokens[node_id] = self._tokenize(search_text)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k_seeds: Optional[int] = None,
        hop_depth: Optional[int] = None,
    ) -> nx.MultiDiGraph:
        """
        Retrieve a temporal subgraph most relevant to ``query``.

        The method performs two stages:
        1. **Vector seed selection** — embed the query and cosine-rank all
           Event nodes with stored embeddings.
        2. **Graph BFS expansion** — starting from the top-K seed nodes,
           expand outward following ``traversal_relations`` for ``hop_depth``
           hops.

        Parameters
        ----------
        query : str
            Natural-language user question or topic.
        top_k_seeds : int | None
            Override for ``self.top_k_seeds``.
        hop_depth : int | None
            Override for ``self.hop_depth``.

        Returns
        -------
        nx.MultiDiGraph
            A subgraph of ``self._graph`` containing the seed nodes, all
            expanded neighbours, and all edges between them.

        Raises
        ------
        RuntimeError
            If the graph contains no Event nodes with embeddings.
        """
        k = top_k_seeds or self.top_k_seeds
        depth = hop_depth or self.hop_depth

        if not self._event_node_ids:
            raise RuntimeError(
                "The graph has no Event nodes with embeddings.  "
                "Re-run `run_full_pipeline.py` and then the graph pipeline."
            )

        temporal_question = self._parse_temporal_question(query)
        if temporal_question is not None:
            anchors = self._search_anchor_events(temporal_question.anchor_text, k)
            if not anchors:
                subgraph = nx.MultiDiGraph()
                subgraph.graph["anchor_text"] = temporal_question.anchor_text
                subgraph.graph["temporal_direction"] = temporal_question.direction
                subgraph.graph["no_anchor_found"] = True
                return subgraph

            return self._expand_anchor_temporal_subgraph(
                query=query,
                temporal_question=temporal_question,
                anchors=anchors,
                depth=depth,
            )

        seed_nodes = self._vector_search(query, k)
        subgraph = self._expand_subgraph(seed_nodes, depth)
        return subgraph

    def get_event_nodes(self, subgraph: nx.MultiDiGraph) -> list[dict]:
        """
        Return all Event-type nodes from a subgraph as plain dicts, sorted
        chronologically by ``time_iso`` (empty timestamps last).

        Parameters
        ----------
        subgraph : nx.MultiDiGraph
            A subgraph returned by :meth:`search`.

        Returns
        -------
        list[dict]
            Each dict contains the node ID (``node_id`` key) and all node
            attributes.
        """
        events = []
        for node_id, attrs in subgraph.nodes(data=True):
            if attrs.get("node_type") == "Event":
                events.append({"node_id": node_id, **attrs})

        if any("retrieval_rank" in event for event in events):
            events.sort(
                key=lambda e: (
                    0 if e.get("is_anchor") else 1,
                    e.get("retrieval_rank", 10**9),
                    e.get("time_iso") or "",
                )
            )
        else:
            events.sort(key=lambda e: e.get("time_iso") or "")
        return events

    def get_entity_nodes(self, subgraph: nx.MultiDiGraph) -> list[dict]:
        """
        Return all non-Event nodes (Location, Org, Person) from a subgraph.

        Parameters
        ----------
        subgraph : nx.MultiDiGraph

        Returns
        -------
        list[dict]
        """
        return [
            {"node_id": node_id, **attrs}
            for node_id, attrs in subgraph.nodes(data=True)
            if attrs.get("node_type") != "Event"
        ]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    @classmethod
    def _tokenize(cls, text: str) -> set[str]:
        return {
            token
            for token in cls._normalize_text(text).split()
            if token and token not in _STOPWORDS
        }

    @classmethod
    def _clean_anchor_text(cls, anchor: str) -> str:
        anchor = cls._normalize_text(anchor)
        anchor = re.sub(r"^(the|a|an)\s+", "", anchor)
        anchor = re.split(
            r"\s+\b(?:after|before|during|following|prior\s+to)\b\s+",
            anchor,
            maxsplit=1,
        )[0]
        return anchor.strip()

    @classmethod
    def _parse_temporal_question(cls, query: str) -> TemporalQuestion | None:
        for direction, pattern in _TEMPORAL_QUERY_PATTERNS:
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if not match:
                continue

            anchor_text = cls._clean_anchor_text(match.group("anchor"))
            if not anchor_text:
                return None

            if direction == "following":
                direction = "after"
            elif direction == "prior_to":
                direction = "before"

            return TemporalQuestion(
                direction=direction,
                anchor_text=anchor_text,
            )

        return None

    def _linked_entity_names(self, event_node_id: str) -> list[str]:
        names: list[str] = []

        for _u, v, attrs in self._graph.out_edges(event_node_id, data=True):
            if not str(attrs.get("rel", "")).startswith("HAS_"):
                continue
            name = str(self._graph.nodes[v].get("name", "")).strip()
            if name:
                names.append(name)

        for u, _v, attrs in self._graph.in_edges(event_node_id, data=True):
            if not str(attrs.get("rel", "")).startswith("HAS_"):
                continue
            name = str(self._graph.nodes[u].get("name", "")).strip()
            if name:
                names.append(name)

        return sorted(set(names))

    def _search_anchor_events(
        self,
        anchor_text: str,
        top_k: int,
    ) -> list[AnchorMatch]:
        anchor_tokens = self._tokenize(anchor_text)
        anchor_norm = self._normalize_text(anchor_text)
        anchor_vec = np.asarray(
            self._embedder.encode(anchor_text),
            dtype=np.float32,
        ).reshape(1, -1)
        emb_matrix = np.asarray(self._event_embeddings, dtype=np.float32)
        semantic_scores = cosine_similarity(anchor_vec, emb_matrix)[0]

        matches: list[AnchorMatch] = []
        for idx, semantic_score in enumerate(semantic_scores):
            node_id = self._event_node_ids[idx]
            attrs = self._graph.nodes[node_id]
            search_text = self._event_search_texts.get(node_id, "")
            search_norm = self._normalize_text(search_text)
            event_tokens = self._event_search_tokens.get(node_id, set())
            trigger_norm = self._normalize_text(str(attrs.get("trigger", "")))

            lexical_score = 0.0
            if anchor_norm and anchor_norm == trigger_norm:
                lexical_score += 0.70
            elif anchor_norm and anchor_norm in search_norm:
                lexical_score += 0.55

            if anchor_tokens:
                lexical_score += 0.30 * (
                    len(anchor_tokens & event_tokens) / len(anchor_tokens)
                )

            if anchor_norm and search_norm:
                lexical_score += 0.20 * SequenceMatcher(
                    None,
                    anchor_norm,
                    search_norm,
                ).ratio()

            lexical_score = min(1.0, lexical_score)
            total_score = 0.55 * float(semantic_score) + 0.45 * lexical_score

            if (
                lexical_score >= 0.35
                or semantic_score >= 0.45
                or total_score >= 0.42
            ):
                matches.append(
                    AnchorMatch(
                        node_id=node_id,
                        score=float(total_score),
                        semantic_score=float(semantic_score),
                        lexical_score=float(lexical_score),
                    )
                )

        matches.sort(key=lambda match: match.score, reverse=True)
        return matches[:top_k]

    def _expand_anchor_temporal_subgraph(
        self,
        query: str,
        temporal_question: TemporalQuestion,
        anchors: list[AnchorMatch],
        depth: int,
    ) -> nx.MultiDiGraph:
        query_vec = np.asarray(
            self._embedder.encode(query),
            dtype=np.float32,
        ).reshape(1, -1)

        selected_events: dict[str, dict] = {}
        traversed_edges: dict[tuple[str, str, str], dict] = {}
        best_rank_inputs: dict[str, tuple[float, int, float, float]] = {}
        anchor_node_ids = {anchor.node_id for anchor in anchors}

        for anchor_rank, anchor in enumerate(anchors, start=1):
            anchor_attrs = dict(self._graph.nodes[anchor.node_id])
            anchor_attrs.update(
                {
                    "is_anchor": True,
                    "anchor_score": anchor.score,
                    "retrieval_score": anchor.score,
                    "retrieval_rank": anchor_rank,
                    "temporal_distance": 0,
                    "matched_anchor_text": temporal_question.anchor_text,
                }
            )
            selected_events[anchor.node_id] = anchor_attrs

            frontier = {anchor.node_id}
            visited_for_anchor = {anchor.node_id}

            for distance in range(1, depth + 1):
                next_frontier: set[str] = set()
                for current_node in frontier:
                    for src, dst, rel, attrs in self._iter_temporal_neighbors(
                        current_node,
                        temporal_question.direction,
                    ):
                        neighbor = dst if src == current_node else src
                        if neighbor in visited_for_anchor:
                            continue
                        if self._graph.nodes[neighbor].get("node_type") != "Event":
                            continue
                        if not self._is_temporal_match(
                            anchor.node_id,
                            neighbor,
                            temporal_question.direction,
                        ):
                            continue

                        confidence = self._edge_confidence(attrs)
                        semantic_score = self._semantic_score(
                            query_vec,
                            self._graph.nodes[neighbor].get("embedding") or [],
                        )
                        distance_score = 1.0 / (distance + 1.0)
                        score = (
                            0.45 * semantic_score
                            + 0.25 * anchor.score
                            + 0.20 * distance_score
                            + 0.10 * confidence
                        )

                        old = best_rank_inputs.get(neighbor)
                        if neighbor in anchor_node_ids:
                            edge_key = (src, dst, rel)
                            traversed_edges[edge_key] = dict(attrs)
                            continue

                        if old is None or score > old[0]:
                            best_rank_inputs[neighbor] = (
                                score,
                                distance,
                                semantic_score,
                                confidence,
                            )
                            event_attrs = dict(self._graph.nodes[neighbor])
                            event_attrs.update(
                                {
                                    "is_anchor": False,
                                    "retrieval_score": score,
                                    "anchor_score": anchor.score,
                                    "semantic_score": semantic_score,
                                    "graph_confidence": confidence,
                                    "temporal_distance": distance,
                                    "matched_anchor_id": anchor.node_id,
                                    "matched_anchor_text": temporal_question.anchor_text,
                                }
                            )
                            selected_events[neighbor] = event_attrs

                        edge_key = (src, dst, rel)
                        traversed_edges[edge_key] = dict(attrs)
                        next_frontier.add(neighbor)

                visited_for_anchor |= next_frontier
                frontier = next_frontier
                if not frontier:
                    break

        ranked_neighbors = sorted(
            (
                (node_id, values)
                for node_id, values in best_rank_inputs.items()
                if node_id in selected_events
            ),
            key=lambda item: item[1][0],
            reverse=True,
        )

        max_related_events = max(0, self.max_retrieved_events - len(anchors))
        kept_neighbor_ids = {
            node_id for node_id, _values in ranked_neighbors[:max_related_events]
        }
        selected_events = {
            node_id: attrs
            for node_id, attrs in selected_events.items()
            if attrs.get("is_anchor") or node_id in kept_neighbor_ids
        }

        for rank, (node_id, _values) in enumerate(
            ranked_neighbors[:max_related_events],
            start=len(anchors) + 1,
        ):
            selected_events[node_id]["retrieval_rank"] = rank

        subgraph = nx.MultiDiGraph()
        subgraph.graph["anchor_text"] = temporal_question.anchor_text
        subgraph.graph["temporal_direction"] = temporal_question.direction
        subgraph.graph["anchor_node_ids"] = [anchor.node_id for anchor in anchors]
        subgraph.graph["no_anchor_found"] = False

        for node_id, attrs in selected_events.items():
            subgraph.add_node(node_id, **attrs)

        for (src, dst, _rel), attrs in traversed_edges.items():
            if src in selected_events and dst in selected_events:
                subgraph.add_edge(src, dst, **attrs)

        self._attach_direct_entity_context(subgraph, selected_events)
        return subgraph

    def _iter_temporal_neighbors(
        self,
        node_id: str,
        direction: str,
    ):
        relations = {"SIMILAR"} if direction == "during" else {"BEFORE", "AFTER"}

        for _u, v, attrs in self._graph.out_edges(node_id, data=True):
            rel = attrs.get("rel", "")
            if rel in relations and self._edge_can_move(node_id, v, node_id, v, rel, direction):
                yield node_id, v, rel, attrs

        for u, _v, attrs in self._graph.in_edges(node_id, data=True):
            rel = attrs.get("rel", "")
            if rel in relations and self._edge_can_move(node_id, u, u, node_id, rel, direction):
                yield u, node_id, rel, attrs

    @staticmethod
    def _edge_can_move(
        current_node: str,
        neighbor: str,
        src: str,
        dst: str,
        rel: str,
        direction: str,
    ) -> bool:
        if direction == "during":
            return rel == "SIMILAR"
        if direction == "after":
            return (
                (src == current_node and dst == neighbor and rel == "BEFORE")
                or (src == neighbor and dst == current_node and rel == "AFTER")
                or (src == current_node and dst == neighbor and rel == "AFTER")
            )
        if direction == "before":
            return (
                (src == current_node and dst == neighbor and rel == "AFTER")
                or (src == neighbor and dst == current_node and rel == "BEFORE")
                or (src == current_node and dst == neighbor and rel == "BEFORE")
            )
        return False

    def _is_temporal_match(
        self,
        anchor_node_id: str,
        neighbor_node_id: str,
        direction: str,
    ) -> bool:
        if direction == "during":
            return True

        anchor_time = self._parse_time(
            self._graph.nodes[anchor_node_id].get("time_iso")
        )
        neighbor_time = self._parse_time(
            self._graph.nodes[neighbor_node_id].get("time_iso")
        )
        if anchor_time is None or neighbor_time is None:
            return True

        if direction == "after":
            return neighbor_time > anchor_time
        if direction == "before":
            return neighbor_time < anchor_time
        return True

    @staticmethod
    def _parse_time(value: object) -> datetime | None:
        if not value:
            return None
        text = str(value)
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None

    @staticmethod
    def _edge_confidence(attrs: dict) -> float:
        try:
            return float(attrs.get("confidence", 1.0))
        except (TypeError, ValueError):
            return 1.0

    @staticmethod
    def _semantic_score(query_vec: np.ndarray, embedding: list[float]) -> float:
        if not embedding:
            return 0.0
        emb = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        return float(cosine_similarity(query_vec, emb)[0][0])

    def _attach_direct_entity_context(
        self,
        subgraph: nx.MultiDiGraph,
        selected_events: dict[str, dict],
    ) -> None:
        for event_node_id in selected_events:
            for _u, v, attrs in self._graph.out_edges(event_node_id, data=True):
                if not str(attrs.get("rel", "")).startswith("HAS_"):
                    continue
                subgraph.add_node(v, **self._graph.nodes[v])
                subgraph.add_edge(event_node_id, v, **attrs)

    def _vector_search(self, query: str, top_k: int) -> list[str]:
        """
        Hybrid retrieval:
        1. Vector similarity
        2. Keyword-aware reranking
        """

        query_lower = query.lower()

        query_vec = np.asarray(
            self._embedder.encode(query),
            dtype=np.float32,
        ).reshape(1, -1)

        emb_matrix = np.asarray(
            self._event_embeddings,
            dtype=np.float32,
        )

        scores = cosine_similarity(query_vec, emb_matrix)[0]

        ranked = []

        for idx, score in enumerate(scores):

            node_id = self._event_node_ids[idx]
            attrs = self._graph.nodes[node_id]

            trigger = str(attrs.get("trigger", "")).lower()
            summary = str(attrs.get("summary", "")).lower()
            event_type = str(attrs.get("event_type", "")).lower()

            keyword_bonus = 0.0

            if trigger and trigger in query_lower:
                keyword_bonus += 0.50

            if summary and any(word in summary for word in query_lower.split()):
                keyword_bonus += 0.25

            if event_type and event_type in query_lower:
                keyword_bonus += 0.20

            ranked.append(
                (
                    node_id,
                    score + keyword_bonus,
                )
            )

        ranked.sort(
            key=lambda x: x[1],
            reverse=True,
        )

        return [node for node, _ in ranked[:top_k]]

    def _expand_subgraph(
        self,
        seed_nodes: list[str],
        depth: int,
    ) -> nx.MultiDiGraph:
            """
            BFS from ``seed_nodes`` up to ``depth`` hops following
            ``self.traversal_relations``.  Returns the induced subgraph.

            Parameters
            ----------
            seed_nodes : list[str]
                Starting node IDs.
            depth : int
                Maximum number of hops from any seed.

            Returns
            -------
            nx.MultiDiGraph
        """
            visited: set[str] = set(seed_nodes)
            frontier: set[str] = set(seed_nodes)

            for _ in range(depth):
                next_frontier: set[str] = set()
                for node in frontier:
                    # Follow outgoing edges
                    for _u, v, attrs in self._graph.out_edges(node, data=True):
                        if attrs.get("rel") in self.traversal_relations:
                            if v not in visited:
                                next_frontier.add(v)
                    # Follow incoming edges (for BEFORE/AFTER bidirectionality)
                    for u, _v, attrs in self._graph.in_edges(node, data=True):
                        if attrs.get("rel") in self.traversal_relations:
                            if u not in visited:
                                next_frontier.add(u)
                visited |= next_frontier
                frontier = next_frontier
                if not frontier:
                    break

            return self._graph.subgraph(visited).copy()


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import pprint

    retriever = TemporalGraphRetriever(
        graph_json_path="outputs/nx_temporal_event_graph.json",
        top_k_seeds=5,
        hop_depth=2,
    )
    sample_query = "What events happened after the earthquake?"
    sg = retriever.search(sample_query)

    print(f"Query   : {sample_query}")
    print(f"Subgraph: {sg.number_of_nodes()} nodes, {sg.number_of_edges()} edges")
    print("\nEvent nodes (chronological):")
    for ev in retriever.get_event_nodes(sg):
        pprint.pprint({k: v for k, v in ev.items() if k != "embedding"})
        print()
