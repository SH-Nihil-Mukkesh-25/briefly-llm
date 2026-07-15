"""
ui/welcome.py
=============
Welcome screen displayed when no conversation exists yet.

Design Decision
---------------
Instead of showing an empty chat and blank analysis panels, we render a clean
onboarding experience with:
  1. Feature highlights (graph, retrieval, explainability)
  2. Clickable example queries that populate the chat input

This makes the first impression feel like a polished research product and
guides new users toward productive queries.
"""

from __future__ import annotations

import streamlit as st


EXAMPLE_QUERIES: list[tuple[str, str]] = [
    ("🌊", "What happened after the earthquake?"),
    ("📰", "Describe the timeline of natural disasters"),
    ("👤", "Who was involved in the flood events?"),
    ("⏪", "What events occurred before the tsunami warning?"),
    ("📅", "Summarize the key events from last week"),
    ("🏢", "What organizations responded to the crisis?"),
]


def render_welcome() -> str | None:
    """Render the welcome screen.

    Returns
    -------
    str | None
        The example query selected by the user, or ``None``.
    """
    st.markdown(
        """
        <div class="welcome-container">
            <div class="welcome-title">GraphRAG Research Assistant</div>
            <div class="welcome-subtitle">
                Ask natural language questions about events extracted from
                news articles.  The system retrieves relevant events from a
                temporal knowledge graph, ranks them by relevance, and
                generates evidence-grounded answers using a local LLM.
            </div>
            <div class="welcome-features">
                <div class="welcome-feature">
                    <div class="icon">🔍</div>
                    <div class="label">Semantic + Graph<br>Retrieval</div>
                </div>
                <div class="welcome-feature">
                    <div class="icon">🕸️</div>
                    <div class="label">Interactive Graph<br>Visualisation</div>
                </div>
                <div class="welcome-feature">
                    <div class="icon">📊</div>
                    <div class="label">Explainable<br>Retrieval Pipeline</div>
                </div>
            </div>
            <div class="welcome-examples-title">Try an example query</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected: str | None = None
    cols = st.columns(2)
    for idx, (icon, query) in enumerate(EXAMPLE_QUERIES):
        with cols[idx % 2]:
            if st.button(
                f"{icon}  {query}",
                key=f"welcome_example_{idx}",
                use_container_width=True,
            ):
                selected = query

    return selected
