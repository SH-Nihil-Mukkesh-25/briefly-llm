"""
ui/graph_view.py
================
Interactive PyVis graph visualisation tab.

Design Decision
---------------
Graph controls (physics, edge labels, entity nodes) live directly in the
Graph tab rather than the sidebar.  This keeps controls contextual — users
only see them when the graph is the focus — and avoids sidebar clutter.
The graph is re-rendered on each control change via Streamlit's reactive model.
"""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from components.graph_renderer import build_graph_html


def render_graph_tab(subgraph_data: dict | None) -> None:
    """Render the interactive graph visualisation tab.

    Parameters
    ----------
    subgraph_data : dict | None
        Serialised subgraph from ``pipeline_adapter.serialize_subgraph``.
        ``None`` when no query has been submitted yet.
    """
    if not subgraph_data or not subgraph_data.get("nodes"):
        st.info("🕸️ Submit a query to visualise the retrieved knowledge graph.")
        return

    # ── Graph controls ──
    ctrl_cols = st.columns(4)
    with ctrl_cols[0]:
        show_physics = st.checkbox("Physics", value=True, key="gv_physics")
    with ctrl_cols[1]:
        show_labels = st.checkbox("Edge Labels", value=True, key="gv_labels")
    with ctrl_cols[2]:
        show_entities = st.checkbox("Entities", value=True, key="gv_entities")
    with ctrl_cols[3]:
        if st.button("↻ Reset", key="gv_reset"):
            st.rerun()

    # ── Build and embed graph ──
    html = build_graph_html(
        subgraph_data,
        show_physics=show_physics,
        show_edge_labels=show_labels,
        show_entity_nodes=show_entities,
        height="480px",
    )

    st.markdown('<div class="graph-container">', unsafe_allow_html=True)
    components.html(html, height=500, scrolling=False)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Legend ──
    st.markdown(
        """
        <div style="
            display: flex; gap: 1rem; justify-content: center;
            padding: 0.4rem 0; flex-wrap: wrap; font-size: 0.72rem;
        ">
            <span style="color:#f0883e;">● Anchor</span>
            <span style="color:#58a6ff;">● Event</span>
            <span style="color:#3fb950;">◆ Person</span>
            <span style="color:#d29922;">◆ Location</span>
            <span style="color:#bc8cff;">◆ Organisation</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Quick stats ──
    n_nodes = subgraph_data.get("num_nodes", len(subgraph_data.get("nodes", [])))
    n_edges = subgraph_data.get("num_edges", len(subgraph_data.get("edges", [])))
    st.caption(f"{n_nodes} nodes · {n_edges} edges")
