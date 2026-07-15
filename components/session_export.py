"""
components/session_export.py
============================
Export a research session (queries, answers, events, graph metadata,
retrieval explanation) as JSON or Markdown.

Design Decision
---------------
Full JSON export captures everything: every message, every event score,
every ranking reason, every pipeline stat.  This lets researchers
reproduce and analyse sessions offline.  Markdown export is a
human-readable summary suitable for reports.
"""

from __future__ import annotations

import json
from datetime import datetime


def export_session_json(messages: list[dict]) -> str:
    """Export the full research session as a pretty-printed JSON string."""
    session = {
        "exported_at": datetime.now().isoformat(),
        "application": "GraphRAG Research Assistant",
        "version": "1.0.0",
        "num_exchanges": sum(1 for m in messages if m["role"] == "user"),
        "conversation": [],
    }

    for msg in messages:
        entry: dict = {
            "role": msg["role"],
            "content": msg["content"],
        }

        if msg["role"] == "assistant" and "metadata" in msg:
            meta = msg["metadata"]
            entry["pipeline"] = {
                "provider": meta.get("provider_name", ""),
                "model_name": meta.get("model_name", ""),
                "temperature": meta.get("temperature", 0),
                "total_retrieved": meta.get("total_retrieved", 0),
                "total_after_dedup": meta.get("total_after_dedup", 0),
                "total_after_ranking": meta.get("total_after_ranking", 0),
                "num_graph_nodes": meta.get("num_graph_nodes", 0),
                "num_graph_edges": meta.get("num_graph_edges", 0),
                "retrieval_latency": meta.get("retrieval_latency", 0),
                "generation_latency": meta.get("generation_latency", 0),
                "total_latency": meta.get("total_latency", 0),
                "input_tokens": meta.get("input_tokens"),
                "output_tokens": meta.get("output_tokens"),
                "total_tokens": meta.get("total_tokens"),
                "finish_reason": meta.get("finish_reason", ""),
            }
            entry["ranked_events"] = meta.get("ranked_event_details", [])
            entry["retrieval_explanation"] = meta.get(
                "retrieval_explanation", {}
            )
            entry["temporal_edges"] = meta.get("temporal_edges", [])
            entry["entity_nodes"] = meta.get("entity_nodes", [])
            entry["subgraph_summary"] = {
                "num_nodes": meta.get("num_graph_nodes", 0),
                "num_edges": meta.get("num_graph_edges", 0),
            }

        session["conversation"].append(entry)

    return json.dumps(session, indent=2, ensure_ascii=False, default=str)


def export_session_markdown(messages: list[dict]) -> str:
    """Export the conversation as a Markdown document."""
    lines = [
        "# GraphRAG Research Session",
        "",
        f"*Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
        "",
        "---",
        "",
    ]

    for msg in messages:
        if msg["role"] == "user":
            lines.append("## 🧑 User")
            lines.append("")
            lines.append(f"> {msg['content']}")
            lines.append("")
        else:
            lines.append("## 🤖 Assistant")
            lines.append("")
            lines.append(msg["content"])
            lines.append("")

            if "metadata" in msg:
                meta = msg["metadata"]
                lines.append(
                    "<details><summary>📊 Pipeline Statistics</summary>"
                )
                lines.append("")
                lines.append("| Metric | Value |")
                lines.append("|--------|-------|")
                lines.append(
                    f"| Retrieved Events | "
                    f"{meta.get('total_retrieved', 'N/A')} |"
                )
                lines.append(
                    f"| After Dedup | "
                    f"{meta.get('total_after_dedup', 'N/A')} |"
                )
                lines.append(
                    f"| After Ranking | "
                    f"{meta.get('total_after_ranking', 'N/A')} |"
                )
                lines.append(
                    f"| Graph Nodes | "
                    f"{meta.get('num_graph_nodes', 'N/A')} |"
                )
                lines.append(
                    f"| Graph Edges | "
                    f"{meta.get('num_graph_edges', 'N/A')} |"
                )
                ret_lat = meta.get("retrieval_latency", 0)
                gen_lat = meta.get("generation_latency", 0)
                tot_lat = meta.get("total_latency", 0)
                provider = meta.get("provider_name", "N/A")
                lines.append(f"| Provider | {provider} |")
                lines.append(f"| Retrieval Latency | {ret_lat:.2f}s |")
                lines.append(f"| Generation Latency | {gen_lat:.2f}s |")
                lines.append(f"| Total Latency | {tot_lat:.2f}s |")
                lines.append(
                    f"| Model | {meta.get('model_name', 'N/A')} |"
                )
                lines.append(
                    f"| Temperature | {meta.get('temperature', 'N/A')} |"
                )
                in_tok = meta.get("input_tokens")
                out_tok = meta.get("output_tokens")
                if in_tok is not None:
                    lines.append(f"| Input Tokens | {in_tok:,} |")
                if out_tok is not None:
                    lines.append(f"| Output Tokens | {out_tok:,} |")
                lines.append("")
                lines.append("</details>")
                lines.append("")

        lines.append("---")
        lines.append("")

    return "\n".join(lines)
