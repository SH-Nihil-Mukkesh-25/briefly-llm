"""
GNN training for temporal BEFORE/AFTER link prediction.

The model consumes the NetworkX temporal event graph produced from
`outputs/events.jsonl` and trains a PyTorch GraphSAGE-style encoder plus a
pair classifier over directed event pairs:

    NO_REL, BEFORE, AFTER

This keeps the research focus on temporal reasoning while making evaluation a
real link-prediction task.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Optional

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import networkx as nx
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from temporal_graph.temporal_event_graph_builder import build_temporal_event_graph


LABEL_TO_ID = {"NO_REL": 0, "BEFORE": 1, "AFTER": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


@dataclass
class GNNTrainingConfig:
    events_path: str = "outputs/events.jsonl"
    model_out: str = "outputs/gnn_temporal_link_predictor.pt"
    metrics_out: str = "outputs/gnn_temporal_link_metrics.json"
    window_days: int = 7
    similarity_top_k: int = 3
    similarity_threshold: float = 0.6
    max_events: Optional[int] = None
    hidden_dim: int = 128
    gnn_layers: int = 2
    dropout: float = 0.2
    epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-4
    train_ratio: float = 0.8
    negative_ratio: float = 1.0
    seed: int = 42


def _parse_iso_z(value: str) -> Optional[datetime]:
    if not value:
        return None
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _stable_hash_bucket(text: str, buckets: int) -> int:
    value = 0
    for ch in (text or "").lower():
        value = (value * 131 + ord(ch)) % buckets
    return value


def _event_nodes(graph: nx.MultiDiGraph) -> list[str]:
    return [
        node_id
        for node_id, attrs in graph.nodes(data=True)
        if attrs.get("node_type") == "Event"
    ]


def _build_node_features(
    graph: nx.MultiDiGraph,
    event_nodes: list[str],
    *,
    hash_buckets: int = 32,
) -> torch.Tensor:
    embeddings = [graph.nodes[n].get("embedding", []) or [] for n in event_nodes]
    emb_dim = max((len(e) for e in embeddings), default=0)

    times: list[float] = []
    parsed_times: list[Optional[datetime]] = []
    for node_id in event_nodes:
        parsed_times.append(_parse_iso_z(graph.nodes[node_id].get("time_iso", "") or ""))

    valid_timestamps = [dt.timestamp() for dt in parsed_times if dt is not None]
    mean_ts = float(np.mean(valid_timestamps)) if valid_timestamps else 0.0
    std_ts = float(np.std(valid_timestamps)) if len(valid_timestamps) > 1 else 1.0
    if std_ts == 0.0:
        std_ts = 1.0

    rows: list[list[float]] = []
    for node_id, emb, dt in zip(event_nodes, embeddings, parsed_times):
        padded = list(map(float, emb[:emb_dim]))
        if len(padded) < emb_dim:
            padded.extend([0.0] * (emb_dim - len(padded)))

        ts = dt.timestamp() if dt is not None else mean_ts
        time_feature = (ts - mean_ts) / std_ts
        has_time = 1.0 if dt is not None else 0.0

        type_bucket = _stable_hash_bucket(graph.nodes[node_id].get("event_type", ""), hash_buckets)
        trigger_bucket = _stable_hash_bucket(graph.nodes[node_id].get("trigger", ""), hash_buckets)
        hashed = [0.0] * (hash_buckets * 2)
        hashed[type_bucket] = 1.0
        hashed[hash_buckets + trigger_bucket] = 1.0

        rows.append(padded + [time_feature, has_time] + hashed)

    return torch.tensor(rows, dtype=torch.float32)


def _build_context_adjacency(graph: nx.MultiDiGraph, event_nodes: list[str]) -> torch.Tensor:
    node_to_idx = {node_id: i for i, node_id in enumerate(event_nodes)}
    n = len(event_nodes)
    adj = torch.eye(n, dtype=torch.float32)

    for u, v, attrs in graph.edges(data=True):
        if u not in node_to_idx or v not in node_to_idx:
            continue
        rel = attrs.get("rel")
        # Exclude target labels from message passing to avoid label leakage.
        if rel in {"BEFORE", "AFTER"}:
            continue
        i = node_to_idx[u]
        j = node_to_idx[v]
        adj[i, j] = 1.0
        adj[j, i] = 1.0

    degree = adj.sum(dim=1, keepdim=True).clamp_min(1.0)
    return adj / degree


def _temporal_pairs(graph: nx.MultiDiGraph, event_nodes: list[str]) -> dict[tuple[int, int], str]:
    node_to_idx = {node_id: i for i, node_id in enumerate(event_nodes)}
    labels: dict[tuple[int, int], str] = {}
    for u, v, attrs in graph.edges(data=True):
        rel = attrs.get("rel")
        if rel not in {"BEFORE", "AFTER"}:
            continue
        if u in node_to_idx and v in node_to_idx:
            labels[(node_to_idx[u], node_to_idx[v])] = rel
    return labels


def _sample_examples(
    positive_pairs: dict[tuple[int, int], str],
    num_nodes: int,
    *,
    negative_ratio: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)

    examples: list[tuple[int, int, int]] = [
        (u, v, LABEL_TO_ID[label]) for (u, v), label in positive_pairs.items()
    ]

    positive_set = set(positive_pairs)
    all_candidates = [
        (u, v)
        for u in range(num_nodes)
        for v in range(num_nodes)
        if u != v and (u, v) not in positive_set
    ]
    rng.shuffle(all_candidates)

    neg_target = max(1, int(len(examples) * negative_ratio)) if examples else 0
    for u, v in all_candidates[:neg_target]:
        examples.append((u, v, LABEL_TO_ID["NO_REL"]))

    rng.shuffle(examples)
    pair_index = torch.tensor([[u, v] for u, v, _label in examples], dtype=torch.long)
    labels = torch.tensor([label for _u, _v, label in examples], dtype=torch.long)
    return pair_index, labels


def _split_indices(num_examples: int, train_ratio: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    indices = list(range(num_examples))
    random.Random(seed).shuffle(indices)
    split = int(num_examples * train_ratio)
    if num_examples > 1:
        split = min(max(split, 1), num_examples - 1)
    train_idx = torch.tensor(indices[:split], dtype=torch.long)
    test_idx = torch.tensor(indices[split:], dtype=torch.long)
    return train_idx, test_idx


class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim * 2, out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        neigh = adj_norm @ x
        return self.linear(torch.cat([x, neigh], dim=-1))


class TemporalLinkGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        *,
        layers: int,
        dropout: float,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            GraphSAGELayer(hidden_dim, hidden_dim) for _ in range(max(1, layers))
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def encode(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.input(x))
        for layer in self.layers:
            h = F.relu(layer(h, adj_norm))
            h = self.dropout(h)
        return h

    def forward(
        self,
        x: torch.Tensor,
        adj_norm: torch.Tensor,
        pair_index: torch.Tensor,
    ) -> torch.Tensor:
        z = self.encode(x, adj_norm)
        src = z[pair_index[:, 0]]
        dst = z[pair_index[:, 1]]
        pair_repr = torch.cat([src, dst, torch.abs(src - dst), src * dst], dim=-1)
        return self.classifier(pair_repr)


def _classification_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, Any]:
    y_true_np = y_true.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()

    metrics: dict[str, Any] = {
        "accuracy": float((y_true_np == y_pred_np).mean()) if len(y_true_np) else 0.0,
        "per_class": {},
    }

    f1_values: list[float] = []
    for label_id, label_name in ID_TO_LABEL.items():
        tp = int(((y_true_np == label_id) & (y_pred_np == label_id)).sum())
        fp = int(((y_true_np != label_id) & (y_pred_np == label_id)).sum())
        fn = int(((y_true_np == label_id) & (y_pred_np != label_id)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1_values.append(f1)
        metrics["per_class"][label_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int((y_true_np == label_id).sum()),
        }

    metrics["macro_f1"] = float(np.mean(f1_values)) if f1_values else 0.0
    return metrics


def train_temporal_link_predictor(config: GNNTrainingConfig) -> dict[str, Any]:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    graph = build_temporal_event_graph(
        config.events_path,
        window_days=config.window_days,
        similarity_top_k=config.similarity_top_k,
        similarity_threshold=config.similarity_threshold,
        max_events=config.max_events,
    )

    event_nodes = _event_nodes(graph)
    if len(event_nodes) < 2:
        raise ValueError("GNN training needs at least two Event nodes.")

    positive_pairs = _temporal_pairs(graph, event_nodes)
    if not positive_pairs:
        raise ValueError(
            "No BEFORE/AFTER edges found. Increase --window_days or provide more timestamped events."
        )

    x = _build_node_features(graph, event_nodes)
    adj_norm = _build_context_adjacency(graph, event_nodes)
    pair_index, labels = _sample_examples(
        positive_pairs,
        len(event_nodes),
        negative_ratio=config.negative_ratio,
        seed=config.seed,
    )
    train_idx, test_idx = _split_indices(len(labels), config.train_ratio, config.seed)

    from utils.device import get_device
    device = get_device()

    # Move GNN tensors to device
    x = x.to(device)
    adj_norm = adj_norm.to(device)
    pair_index = pair_index.to(device)
    labels = labels.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)

    model = TemporalLinkGNN(
        x.shape[1],
        config.hidden_dim,
        layers=config.gnn_layers,
        dropout=config.dropout,
    ).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, adj_norm, pair_index)
        loss = F.cross_entropy(logits[train_idx], labels[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_logits = model(x, adj_norm, pair_index)
            train_loss = F.cross_entropy(eval_logits[train_idx], labels[train_idx]).item()
            test_loss = (
                F.cross_entropy(eval_logits[test_idx], labels[test_idx]).item()
                if len(test_idx) > 0
                else train_loss
            )

        history.append({"epoch": epoch, "train_loss": train_loss, "test_loss": test_loss})
        if test_loss < best_loss:
            best_loss = test_loss
            # Save best state on CPU to ensure portability
            best_state = {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(x, adj_norm, pair_index)
        predictions = logits.argmax(dim=-1)

    train_metrics = _classification_metrics(labels[train_idx], predictions[train_idx])
    test_metrics = (
        _classification_metrics(labels[test_idx], predictions[test_idx])
        if len(test_idx) > 0
        else train_metrics
    )

    # Save portable payload
    payload = {
        "config": asdict(config),
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "event_nodes": event_nodes,
        "input_dim": x.shape[1],
        "label_to_id": LABEL_TO_ID,
    }

    os.makedirs(os.path.dirname(config.model_out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(config.metrics_out) or ".", exist_ok=True)
    torch.save(payload, config.model_out)

    metrics = {
        "task": "BEFORE/AFTER temporal link prediction",
        "classes": ID_TO_LABEL,
        "num_event_nodes": len(event_nodes),
        "num_positive_temporal_pairs": len(positive_pairs),
        "num_examples": len(labels),
        "num_train_examples": len(train_idx),
        "num_test_examples": len(test_idx),
        "train": train_metrics,
        "test": test_metrics,
        "history_tail": history[-10:],
        "model_out": config.model_out,
    }
    with open(config.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a GNN for temporal BEFORE/AFTER link prediction."
    )
    parser.add_argument("--events_path", type=str, default=GNNTrainingConfig.events_path)
    parser.add_argument("--model_out", type=str, default=GNNTrainingConfig.model_out)
    parser.add_argument("--metrics_out", type=str, default=GNNTrainingConfig.metrics_out)
    parser.add_argument("--window_days", type=int, default=GNNTrainingConfig.window_days)
    parser.add_argument("--similarity_top_k", type=int, default=GNNTrainingConfig.similarity_top_k)
    parser.add_argument("--similarity_threshold", type=float, default=GNNTrainingConfig.similarity_threshold)
    parser.add_argument("--max_events", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=GNNTrainingConfig.hidden_dim)
    parser.add_argument("--gnn_layers", type=int, default=GNNTrainingConfig.gnn_layers)
    parser.add_argument("--dropout", type=float, default=GNNTrainingConfig.dropout)
    parser.add_argument("--epochs", type=int, default=GNNTrainingConfig.epochs)
    parser.add_argument("--lr", type=float, default=GNNTrainingConfig.lr)
    parser.add_argument("--weight_decay", type=float, default=GNNTrainingConfig.weight_decay)
    parser.add_argument("--train_ratio", type=float, default=GNNTrainingConfig.train_ratio)
    parser.add_argument("--negative_ratio", type=float, default=GNNTrainingConfig.negative_ratio)
    parser.add_argument("--seed", type=int, default=GNNTrainingConfig.seed)
    args = parser.parse_args()

    metrics = train_temporal_link_predictor(GNNTrainingConfig(**vars(args)))
    print("GNN temporal link prediction training complete.")
    print(f"Model: {metrics['model_out']}")
    print(f"Metrics: {args.metrics_out}")
    print(
        "Test accuracy: "
        f"{metrics['test']['accuracy']:.4f}  macro-F1: {metrics['test']['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
