"""
Temporal graph pipeline:

  outputs/events.jsonl  →  NetworkX graph  →  Neo4j (optional)

NetworkX is the working graph for development and visualization.
Neo4j is the persistent graph database for demos and faculty review.
"""

import argparse
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from temporal_graph.neo4j_exporter import export_to_neo4j
from temporal_graph.gnn_temporal_link_predictor import (
    GNNTrainingConfig,
    train_temporal_link_predictor,
)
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
        "--train_gnn",
        action="store_true",
        help="Train BEFORE/AFTER temporal link prediction GNN after graph build",
    )
    parser.add_argument(
        "--gnn_model_out",
        type=str,
        default="outputs/gnn_temporal_link_predictor.pt",
    )
    parser.add_argument(
        "--gnn_metrics_out",
        type=str,
        default="outputs/gnn_temporal_link_metrics.json",
    )
    parser.add_argument("--gnn_epochs", type=int, default=200)
    parser.add_argument("--gnn_hidden_dim", type=int, default=128)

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

    import time
    t0_const = time.time()

    print(f"Building NetworkX graph from: {args.events_path}")
    graph = build_temporal_event_graph(
        args.events_path,
        window_days=args.window_days,
        similarity_top_k=args.similarity_top_k,
        similarity_threshold=args.similarity_threshold,
        max_events=args.max_events,
    )

    export_nx_to_json(graph, args.nx_out)
    t_const = time.time() - t0_const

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

    t_gnn = 0.0
    if args.train_gnn:
        print("Training GNN for BEFORE/AFTER temporal link prediction...")
        t0_gnn = time.time()
        metrics = train_temporal_link_predictor(
            GNNTrainingConfig(
                events_path=args.events_path,
                model_out=args.gnn_model_out,
                metrics_out=args.gnn_metrics_out,
                window_days=args.window_days,
                similarity_top_k=args.similarity_top_k,
                similarity_threshold=args.similarity_threshold,
                max_events=args.max_events,
                epochs=args.gnn_epochs,
                hidden_dim=args.gnn_hidden_dim,
            )
        )
        t_gnn = time.time() - t0_gnn
        print(f"GNN model: {args.gnn_model_out}")
        print(f"GNN metrics: {args.gnn_metrics_out}")
        print(
            "GNN test accuracy: "
            f"{metrics['test']['accuracy']:.4f}  macro-F1: {metrics['test']['macro_f1']:.4f}"
        )

    print("\n" + "=" * 40)
    print("STAGE TIMINGS")
    print(f"Graph Construction ...... {t_const:.2f} s")
    if args.train_gnn:
        print(f"GNN Training ............ {t_gnn:.2f} s")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    main()
