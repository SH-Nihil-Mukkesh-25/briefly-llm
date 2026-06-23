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

from __future__ import annotations

import json
import os
import sys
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
        traversal_relations: Optional[frozenset[str]] = None,
    ) -> None:
        self.graph_json_path = graph_json_path
        self.top_k_seeds = top_k_seeds
        self.hop_depth = hop_depth
        self.traversal_relations = traversal_relations or _TRAVERSAL_RELATIONS

        # Load the embedding model once at construction time.
        self._embedder = EventEmbedder(model_name=model_name)

        # Load the serialised NetworkX graph once at construction time.
        self._graph: nx.MultiDiGraph = self._load_graph(graph_json_path)

        # Pre-extract Event nodes and their embedding arrays for fast lookup.
        self._event_node_ids: list[str] = []
        self._event_embeddings: list[list[float]] = []
        self._index_event_nodes()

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

    def _vector_search(self, query: str, top_k: int) -> list[str]:
        """
        Encode ``query`` and return the IDs of the ``top_k`` most-similar
        Event nodes ranked by cosine similarity.

        Parameters
        ----------
        query : str
        top_k : int

        Returns
        -------
        list[str]
            Node IDs, best-first.
        """
        query_vec = np.asarray(self._embedder.encode(query), dtype=np.float32).reshape(1, -1)
        emb_matrix = np.asarray(self._event_embeddings, dtype=np.float32)

        scores = cosine_similarity(query_vec, emb_matrix)[0]  # shape (N,)
        k = min(top_k, len(scores))
        top_indices = np.argsort(-scores)[:k]
        return [self._event_node_ids[i] for i in top_indices]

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
