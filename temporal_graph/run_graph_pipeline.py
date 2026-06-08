"""
Temporal graph pipeline:

  outputs/events.jsonl  →  NetworkX graph  →  Neo4j (optional)

NetworkX is the working graph for development and visualization.
Neo4j is the persistent graph database for demos and faculty review.
"""

import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from temporal_graph.neo4j_exporter import export_to_neo4j
from temporal_graph.temporal_event_graph_builder import (
    build_temporal_event_graph,
    export_nx_to_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build temporal event graph (NetworkX) and optionally export to Neo4j."
    )
    parser.add_argument(
        "--events_path",
        type=str,
        default="outputs/events.jsonl",
        help="Graph input produced by run_full_pipeline.py",
    )
    parser.add_argument(
        "--nx_out",
        type=str,
        default="outputs/nx_temporal_event_graph.json",
        help="NetworkX graph JSON export path",
    )
    parser.add_argument("--window_days", type=int, default=7)
    parser.add_argument("--similarity_top_k", type=int, default=3)
    parser.add_argument("--similarity_threshold", type=float, default=0.6)
    parser.add_argument("--max_events", type=int, default=None)

    parser.add_argument(
        "--export_neo4j",
        action="store_true",
        help="Also persist the graph into Neo4j",
    )
    parser.add_argument("--neo4j_uri", type=str, default=None)
    parser.add_argument("--neo4j_user", type=str, default=None)
    parser.add_argument("--neo4j_password", type=str, default=None)
    parser.add_argument("--neo4j_database", type=str, default="neo4j")
    parser.add_argument(
        "--neo4j_clear",
        action="store_true",
        help="Delete all existing Neo4j nodes/relationships before export",
    )
    args = parser.parse_args()

    print(f"Building NetworkX graph from: {args.events_path}")
    graph = build_temporal_event_graph(
        args.events_path,
        window_days=args.window_days,
        similarity_top_k=args.similarity_top_k,
        similarity_threshold=args.similarity_threshold,
        max_events=args.max_events,
    )

    export_nx_to_json(graph, args.nx_out)
    print(f"NetworkX JSON: {args.nx_out}")
    print(f"  Nodes: {graph.number_of_nodes()}  Edges: {graph.number_of_edges()}")

    if args.export_neo4j:
        print("Exporting to Neo4j...")
        result = export_to_neo4j(
            graph,
            uri=args.neo4j_uri,
            user=args.neo4j_user,
            password=args.neo4j_password,
            database=args.neo4j_database,
            clear_existing=args.neo4j_clear,
        )
        print(
            f"Neo4j export complete → {result['uri']} "
            f"({result['nodes']} nodes, {result['edges']} edges)"
        )


if __name__ == "__main__":
    main()
