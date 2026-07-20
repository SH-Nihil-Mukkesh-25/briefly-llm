"""
ui/sidebar.py
=============
Settings sidebar with pipeline parameters, LLM provider selection,
display toggles, recent queries, and session export controls.

Design Decision
---------------
All settings are returned as a single dict consumed by the main app.  Settings
that affect the GraphRAG pipeline (top_k, hop_depth, …) only apply to
*future* queries — they never retroactively change past results.

The LLM section dynamically shows provider-specific controls:
  * **Ollama** → model selectbox + custom input
  * **Groq**   → model selectbox + API key (password field)

Model lists are sourced from ``SUPPORTED_MODELS`` in ``base_client.py``
so they stay consistent across CLI and GUI.

Recent queries are kept in ``st.session_state`` for quick re-execution;
clicking one repopulates the chat input via ``st.session_state.pending_query``.
"""

from __future__ import annotations

import os

import streamlit as st

from components.session_export import (
    export_session_json,
    export_session_markdown,
)
from llm_rag.base_client import SUPPORTED_MODELS


def render_sidebar() -> dict:
    """Render the settings sidebar and return the current settings dict.

    Returns
    -------
    dict
        Keys: ``top_k_seeds``, ``hop_depth``, ``max_events_in_prompt``,
        ``top_k_after_ranking``, ``llm_provider``, ``llm_model``,
        ``llm_temperature``, ``groq_api_key``, ``ollama_host``,
        ``show_prompt``, ``show_explanation``.
    """
    with st.sidebar:
        # ── Branding ──
        st.markdown(
            "<div style='text-align:center;margin-bottom:0.5rem;'>"
            "<span style='font-size:1.3rem;'>🔬</span> "
            "<b style='font-size:0.95rem;'>GraphRAG</b>"
            "</div>",
            unsafe_allow_html=True,
        )

        # ── Pipeline Settings ──
        st.markdown(
            '<div class="sidebar-section-title">⚙️ Retrieval</div>',
            unsafe_allow_html=True,
        )

        top_k = st.slider(
            "Top K Seeds",
            min_value=1,
            max_value=20,
            value=5,
            help="Number of vector-nearest event nodes used as BFS seeds.",
        )
        hop_depth = st.slider(
            "Hop Depth",
            min_value=1,
            max_value=5,
            value=2,
            help="BFS expansion depth from each seed node.",
        )
        max_events = st.slider(
            "Max Events in Prompt",
            min_value=5,
            max_value=50,
            value=20,
            help="Cap on events injected into the LLM prompt.",
        )
        top_k_ranking = st.slider(
            "Top K After Ranking",
            min_value=5,
            max_value=30,
            value=15,
            help="Events retained after intelligent multi-signal ranking.",
        )

        # ── LLM Provider Selection ──
        st.markdown(
            '<div class="sidebar-section-title">🤖 LLM</div>',
            unsafe_allow_html=True,
        )

        default_provider = os.environ.get("LLM_PROVIDER", "ollama").lower()
        provider_index = 1 if default_provider == "groq" else 0

        provider = st.radio(
            "LLM Provider",
            options=["Ollama", "Groq"],
            index=provider_index,
            horizontal=True,
            help="Choose a local (Ollama) or cloud (Groq) LLM provider.",
        )
        provider_key = provider.lower()  # "ollama" or "groq"

        # ── Provider-specific controls ──
        groq_api_key: str = ""
        ollama_host: str = os.environ.get(
            "OLLAMA_HOST", "http://localhost:11434"
        )

        if provider_key == "ollama":
            # Ollama model selector
            ollama_models = SUPPORTED_MODELS.get("ollama", ["qwen3:8b"])
            default_ollama = os.environ.get("OLLAMA_MODEL", "qwen3:8b")

            selected_model = st.selectbox(
                "Model",
                options=ollama_models + ["(custom)"],
                index=(
                    ollama_models.index(default_ollama)
                    if default_ollama in ollama_models
                    else 0
                ),
                help="Select a pulled Ollama model or enter a custom tag.",
            )

            if selected_model == "(custom)":
                selected_model = st.text_input(
                    "Custom Model Tag",
                    value=default_ollama,
                    help="Any model tag pulled via `ollama pull`.",
                )

            llm_model = selected_model

        else:
            # Groq model selector
            groq_models = SUPPORTED_MODELS.get("groq", [])
            llm_model = st.selectbox(
                "Model",
                options=groq_models,
                index=0,
                help="Select a Groq-hosted model.",
            )

            # API key — pre-fill from env, store in session_state only
            env_key = os.environ.get("GROQ_API_KEY", "")
            groq_api_key = st.text_input(
                "Groq API Key",
                value=env_key,
                type="password",
                help=(
                    "Your Groq API key. Set GROQ_API_KEY environment variable "
                    "to pre-fill. Stored in session only — never saved to disk."
                ),
            )

            if not groq_api_key:
                st.warning(
                    "⚠️ Groq API key is required. "
                    "Set `GROQ_API_KEY` env var or enter it above.",
                    icon="🔑",
                )

        # ── Provider badge ──
        st.markdown(
            f'<div style="font-size:0.72rem;color:#8b949e;margin:0.3rem 0;">'
            f'<b>Provider:</b> {provider} · <b>Model:</b> {llm_model}'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Temperature (shared) ──
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="LLM sampling temperature.  Lower → more deterministic.",
        )

        # ── Display Toggles ──
        st.markdown(
            '<div class="sidebar-section-title">👁️ Display</div>',
            unsafe_allow_html=True,
        )
        show_prompt = st.checkbox(
            "Show Prompt",
            value=False,
            help="Show the full prompt sent to the LLM inside each response.",
        )
        show_explanation = st.checkbox(
            "Show Retrieved Context",
            value=True,
            help="Show retrieved events inside each response.",
        )

        st.markdown("---")

        # ── Recent Queries ──
        recent = st.session_state.get("recent_queries", [])
        if recent:
            st.markdown(
                '<div class="sidebar-section-title">🕐 Recent Queries</div>',
                unsafe_allow_html=True,
            )
            # Show most recent first, up to 6
            for idx, q in enumerate(reversed(recent[-6:])):
                display = q[:45] + ("…" if len(q) > 45 else "")
                if st.button(
                    f"↩ {display}",
                    key=f"recent_q_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.pending_query = q
                    st.rerun()

            st.markdown("---")

        # ── Actions ──
        st.markdown(
            '<div class="sidebar-section-title">📁 Actions</div>',
            unsafe_allow_html=True,
        )

        act_col1, act_col2 = st.columns(2)
        with act_col1:
            if st.button("🗑️ Reset", use_container_width=True, help="Clear conversation"):
                st.session_state.messages = []
                st.session_state.recent_queries = []
                st.session_state.latest_result = None
                st.rerun()

        with act_col2:
            messages = st.session_state.get("messages", [])
            if messages:
                st.download_button(
                    "📥 JSON",
                    data=export_session_json(messages),
                    file_name="graphrag_session.json",
                    mime="application/json",
                    use_container_width=True,
                )
            else:
                st.button("📥 JSON", disabled=True, use_container_width=True)

        messages = st.session_state.get("messages", [])
        if messages:
            st.download_button(
                "📝 Export Markdown",
                data=export_session_markdown(messages),
                file_name="graphrag_session.md",
                mime="text/markdown",
                use_container_width=True,
            )

    return {
        "top_k_seeds": top_k,
        "hop_depth": hop_depth,
        "max_events_in_prompt": max_events,
        "top_k_after_ranking": top_k_ranking,
        "llm_provider": provider_key,
        "llm_model": llm_model,
        "llm_temperature": temperature,
        "groq_api_key": groq_api_key,
        "ollama_host": ollama_host,
        "show_prompt": show_prompt,
        "show_explanation": show_explanation,
    }
