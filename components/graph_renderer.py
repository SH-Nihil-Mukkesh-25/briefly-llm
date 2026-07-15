"""
components/graph_renderer.py
============================
Builds interactive PyVis network graphs from serialised subgraph data.

Design Decision
---------------
We generate the graph HTML in-memory and return it as a string for embedding
via ``st.components.v1.html``.  This avoids filesystem I/O on every rerender
and works cleanly with Streamlit's execution model.

Colour palette is consistent with GitHub Dark for a professional research feel.
"""

from __future__ import annotations

import os
import tempfile

from pyvis.network import Network


# ── Node colour palette by type ──
_NODE_COLORS = {
    "Event": "#58a6ff",
    "Person": "#3fb950",
    "Location": "#d29922",
    "Org": "#bc8cff",
}
_DEFAULT_NODE_COLOR = "#8b949e"

# ── Edge colour palette by relation ──
_EDGE_COLORS = {
    "BEFORE": "#58a6ff",
    "AFTER": "#58a6ff",
    "SIMILAR": "#d29922",
    "HAS_LOCATION": "#484f58",
    "HAS_ORG": "#484f58",
    "HAS_PERSON": "#484f58",
}
_DEFAULT_EDGE_COLOR = "#484f58"

# ── Vis.js options JSON ──
_OPTIONS_PHYSICS_ON = """{
  "physics": {
    "forceAtlas2Based": {
      "gravitationalConstant": -50,
      "centralGravity": 0.005,
      "springConstant": 0.08,
      "springLength": 150,
      "damping": 0.4
    },
    "solver": "forceAtlas2Based",
    "stabilization": {"iterations": 150}
  },
  "edges": {
    "smooth": {"type": "continuous"},
    "arrows": {"to": {"enabled": true, "scaleFactor": 0.5}},
    "color": {"inherit": false}
  },
  "interaction": {
    "hover": true,
    "tooltipDelay": 100,
    "zoomView": true,
    "dragView": true,
    "dragNodes": true
  },
  "nodes": {
    "borderWidth": 2,
    "borderWidthSelected": 3,
    "font": {"size": 12}
  }
}"""

_OPTIONS_PHYSICS_OFF = """{
  "physics": {"enabled": false},
  "edges": {
    "smooth": {"type": "continuous"},
    "arrows": {"to": {"enabled": true, "scaleFactor": 0.5}},
    "color": {"inherit": false}
  },
  "interaction": {
    "hover": true,
    "tooltipDelay": 100,
    "zoomView": true,
    "dragView": true,
    "dragNodes": true
  },
  "nodes": {
    "borderWidth": 2,
    "borderWidthSelected": 3,
    "font": {"size": 12}
  }
}"""


def build_graph_html(
    subgraph_data: dict,
    *,
    show_physics: bool = True,
    show_edge_labels: bool = True,
    show_entity_nodes: bool = True,
    height: str = "480px",
) -> str:
    """Build an interactive PyVis graph and return its HTML as a string.

    Parameters
    ----------
    subgraph_data : dict
        Serialised subgraph from ``pipeline_adapter.serialize_subgraph``.
    show_physics : bool
        Enable / disable force-directed physics.
    show_edge_labels : bool
        Show / hide edge relation labels.
    show_entity_nodes : bool
        Show / hide non-Event (entity) nodes.
    height : str
        CSS height for the graph container.
    """
    if not subgraph_data or not subgraph_data.get("nodes"):
        return _empty_graph_html(height)

    net = Network(
        height=height,
        width="100%",
        bgcolor="#0d1117",
        font_color="#c9d1d9",
        directed=True,
        select_menu=False,
        filter_menu=False,
    )
    net.set_options(_OPTIONS_PHYSICS_ON if show_physics else _OPTIONS_PHYSICS_OFF)

    # ── Add nodes ──
    for node in subgraph_data["nodes"]:
        node_id = node["id"]
        node_type = node.get("node_type", "Unknown")

        if not show_entity_nodes and node_type != "Event":
            continue

        color = _NODE_COLORS.get(node_type, _DEFAULT_NODE_COLOR)

        if node_type == "Event":
            _add_event_node(net, node, node_id, color)
        else:
            _add_entity_node(net, node, node_id, node_type, color)

    added_ids = {n["id"] for n in net.nodes}

    # ── Add edges ──
    for edge in subgraph_data.get("edges", []):
        src, tgt = edge["source"], edge["target"]
        if src not in added_ids or tgt not in added_ids:
            continue

        rel = edge.get("rel", "")
        color = _EDGE_COLORS.get(rel, _DEFAULT_EDGE_COLOR)

        kwargs: dict = {
            "color": color,
            "width": 2 if rel in ("BEFORE", "AFTER") else 1,
        }
        if show_edge_labels:
            kwargs["label"] = rel
            kwargs["font"] = {"size": 9, "color": "#8b949e", "align": "middle"}

        title = rel
        weight = edge.get("weight")
        if weight is not None:
            title += f" ({weight:.2f})"
        kwargs["title"] = title

        net.add_edge(src, tgt, **kwargs)

    return _generate_html(net)


# ---------------------------------------------------------------------------
# Node helpers
# ---------------------------------------------------------------------------

def _add_event_node(
    net: Network, node: dict, node_id: str, color: str
) -> None:
    trigger = node.get("trigger", "?")
    summary = node.get("summary", "")
    time_iso = node.get("time_iso", "")
    is_anchor = node.get("is_anchor", False)
    score = node.get("retrieval_score", 0)
    event_type = node.get("event_type", "Unknown")

    label = trigger[:25] + ("…" if len(trigger) > 25 else "")
    size = 30 if is_anchor else 20

    parts = [f"<b>{trigger}</b>"]
    if time_iso:
        parts.append(f"Time: {time_iso}")
    if event_type:
        parts.append(f"Type: {event_type}")
    if summary:
        parts.append(f"Summary: {summary[:160]}")
    if score:
        parts.append(f"Score: {score:.3f}")
    if is_anchor:
        parts.append("<b>⚓ Anchor Event</b>")
    title = "<br>".join(parts)

    net.add_node(
        node_id,
        label=label,
        title=title,
        color="#f0883e" if is_anchor else color,
        size=size,
        borderWidth=3 if is_anchor else 2,
        borderWidthSelected=4,
        shape="dot",
    )


def _add_entity_node(
    net: Network, node: dict, node_id: str, node_type: str, color: str
) -> None:
    name = node.get("name", node_id)
    label = name[:20] + ("…" if len(name) > 20 else "")
    title = f"<b>{name}</b><br>Type: {node_type}"

    net.add_node(
        node_id,
        label=label,
        title=title,
        color=color,
        size=12,
        shape="diamond",
    )


# ---------------------------------------------------------------------------
# HTML generation
# ---------------------------------------------------------------------------

def _generate_html(net: Network) -> str:
    """Generate HTML string from a PyVis ``Network``."""
    # PyVis >= 0.3.1 has generate_html()
    if hasattr(net, "generate_html"):
        try:
            return net.generate_html()
        except Exception:
            pass

    # Fallback: save to temp file, read, delete
    fd, temp_path = tempfile.mkstemp(suffix=".html")
    os.close(fd)
    try:
        net.save_graph(temp_path)
        with open(temp_path, "r", encoding="utf-8") as f:
            return f.read()
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass


def _empty_graph_html(height: str) -> str:
    """Return placeholder HTML when no graph data is available."""
    return f"""
    <div style="
        height: {height};
        display: flex; align-items: center; justify-content: center;
        background: #0d1117; border-radius: 8px;
        color: #8b949e;
        font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        font-size: 14px;
    ">
        <div style="text-align: center;">
            <div style="font-size: 36px; margin-bottom: 10px;">🕸️</div>
            <div>Ask a question to visualise the knowledge graph</div>
        </div>
    </div>
    """
