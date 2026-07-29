"""
streamlit_app.py
================
GraphRAG Research Assistant — Main Application Entry Point

A modern, interactive Streamlit interface for the Briefly-LLM GraphRAG pipeline.
Provides a ChatGPT-like conversation interface (left panel) with interactive
graph visualisation, temporal timeline, retrieval explanation, and pipeline
statistics (right panel — tabbed).

Launch
------
    streamlit run streamlit_app.py

Architecture
------------
This file is a thin coordinator:
  1. Initialises session state and injects CSS
  2. Renders the sidebar (settings + recent queries + exports)
  3. Processes any pending query (with spinner) before rendering
  4. Renders the two-column layout: chat | analysis tabs
  5. Handles ``st.chat_input`` at the bottom

All GraphRAG backend components remain untouched.  The ``pipeline_adapter``
composes the same retriever / deduplicator / ranker / prompt builder / LLM
client used by the CLI, but captures all intermediate results.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ── Ensure project root is importable ──
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

# ── UI modules ──
from ui.styles import get_css
from ui.welcome import render_welcome
from ui.chat import render_chat_history
from ui.graph_view import render_graph_tab
from ui.timeline_view import render_timeline_tab
from ui.retrieval_panel import (
    render_events_tab,
    render_explanation_tab,
    render_stats_tab,
)
from ui.sidebar import render_sidebar
from ui.dataset_uploader import render_dataset_uploader

# ── Backend integration ──
from components.pipeline_adapter import init_retriever, run_pipeline


# ═════════════════════════════════════════════════════════════════════
# 1.  PAGE CONFIG
# ═════════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

st.set_page_config(
    page_title="GraphRAG Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═════════════════════════════════════════════════════════════════════
# 2.  CUSTOM CSS
# ═════════════════════════════════════════════════════════════════════
st.markdown(get_css(), unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════
# 3.  SESSION STATE
# ═════════════════════════════════════════════════════════════════════
if "messages" not in st.session_state:
    st.session_state.messages = []
if "recent_queries" not in st.session_state:
    st.session_state.recent_queries = []
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# ═════════════════════════════════════════════════════════════════════
# 4.  CACHED RETRIEVER
# ═════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading knowledge graph and embedding model…")
def _get_retriever(graph_path: str = "outputs/nx_temporal_event_graph.json"):
    """Cache the expensive ``TemporalGraphRetriever`` initialisation.

    The retriever loads the full graph JSON + sentence-transformer model
    into memory — this is the only slow step (~5-15 s).  Everything else
    is cheap per-query.
    """
    return init_retriever(graph_path)


# ═════════════════════════════════════════════════════════════════════
# 5.  SIDEBAR  (rendered first so settings are available for processing)
# ═════════════════════════════════════════════════════════════════════
settings = render_sidebar()


# ═════════════════════════════════════════════════════════════════════
# 6.  PROCESS PENDING QUERY
# ═════════════════════════════════════════════════════════════════════
def _submit_query(query: str) -> None:
    """Add user message and set pending flag for processing on rerun."""
    st.session_state.messages.append({"role": "user", "content": query})
    # Track recent queries (deduplicate, keep last 10)
    if query not in st.session_state.recent_queries:
        st.session_state.recent_queries.append(query)
    st.session_state.recent_queries = st.session_state.recent_queries[-10:]
    st.session_state.pending_query = query


def _process_pending(settings: dict) -> None:
    """Run the GraphRAG pipeline for the pending query, store results."""
    query = st.session_state.pending_query
    st.session_state.pending_query = None

    with st.spinner(f"🔍 Running GraphRAG pipeline…"):
        try:
            retriever = _get_retriever()
        except Exception as exc:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": (
                        f"⚠️ **Failed to load the knowledge graph.**\n\n"
                        f"`{exc}`\n\n"
                        "Make sure the graph file exists at "
                        "`outputs/nx_temporal_event_graph.json`.\n\n"
                        "Run:\n```\npython run_full_pipeline.py\n"
                        "python temporal_graph/run_graph_pipeline.py\n```"
                    ),
                }
            )
            return

        result = run_pipeline(
            query=query,
            retriever=retriever,
            top_k_seeds=settings["top_k_seeds"],
            hop_depth=settings["hop_depth"],
            max_events_in_prompt=settings["max_events_in_prompt"],
            top_k_after_ranking=settings["top_k_after_ranking"],
            llm_provider=settings["llm_provider"],
            llm_model=settings["llm_model"],
            llm_temperature=settings["llm_temperature"],
            ollama_host=settings.get("ollama_host", "http://localhost:11434"),
            groq_api_key=settings.get("groq_api_key"),
        )

    # Build metadata dict for session storage
    metadata = {
        "subgraph_data": result.subgraph_data,
        "ranked_events": result.ranked_events,
        "ranked_event_details": result.ranked_event_details,
        "entity_nodes": result.entity_nodes,
        "temporal_edges": result.temporal_edges,
        "retrieval_explanation": result.retrieval_explanation,
        "dedup_merges": result.dedup_merges,
        "prompt_used": result.prompt_used,
        "total_retrieved": result.total_retrieved,
        "total_after_dedup": result.total_after_dedup,
        "total_after_ranking": result.total_after_ranking,
        "num_graph_nodes": result.num_graph_nodes,
        "num_graph_edges": result.num_graph_edges,
        "retrieval_latency": result.retrieval_latency,
        "generation_latency": result.generation_latency,
        "total_latency": result.total_latency,
        "model_name": result.model_name,
        "provider_name": result.provider_name,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "total_tokens": result.total_tokens,
        "finish_reason": result.finish_reason,
        "temperature": settings["llm_temperature"],
        "error": result.error,
    }

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "metadata": metadata,
        }
    )
    st.session_state.latest_result = metadata


# ═════════════════════════════════════════════════════════════════════
# 6.5 PIPELINE SETUP — ensure all artefacts exist before main app
# ═════════════════════════════════════════════════════════════════════
from components.pipeline_builder import (
    check_pipeline_status,
    run_full_build,
    PipelineStage,
    IngestionMode,
    GRAPH_OUTPUT_PATH,
)

pipeline_status = check_pipeline_status()

if not pipeline_status.ready:
    st.markdown(
        """
        <div class="app-header">
            <h1>🔬 GraphRAG Research Assistant</h1>
            <p>Temporal Knowledge Graph · Retrieval-Augmented Generation · Explainable AI</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🏗️ Knowledge Graph Setup")
    st.markdown(
        "The GraphRAG pipeline needs to build a temporal knowledge graph "
        "before you can ask questions. This is a one-time process."
    )

    # ── Show dependency status ──
    for stage_info in pipeline_status.stages:
        icon = "✅" if stage_info.exists else "⬜"
        st.markdown(
            f"**{icon} {stage_info.label}** — "
            f"`{stage_info.artefact_path}`"
        )

    st.markdown("---")

    # ── Dataset source selection ──
    if pipeline_status.dataset_path:
        st.success(
            f"📂 Dataset found: `{pipeline_status.dataset_path}`",
            icon="✅",
        )
        dataset_source = "local"
        dataset_path = pipeline_status.dataset_path
    else:
        st.info(
            "No local dataset detected. You can upload one or fetch from GDELT.",
            icon="📂",
        )
        dataset_source = st.radio(
            "Dataset Source",
            options=["Upload dataset", "Fetch from GDELT"],
            horizontal=True,
            help="Choose how to provide news articles for the pipeline.",
        )

    gdelt_query = "earthquake sourcelang:English"

    if not pipeline_status.dataset_path:
        dataset_path = ""
        if dataset_source == "Upload dataset":
            dataset_path = render_dataset_uploader()
        else:
            gdelt_query = st.text_input(
                "GDELT Query",
                value="earthquake sourcelang:English",
                help="GDELT v2 query string for fetching news articles.",
            )

    max_records = st.slider(
        "Max Articles",
        min_value=2,
        max_value=50,
        value=5,
        help="Number of articles to process. More articles = richer graph but slower build.",
    )

    # ── Build button ──
    if st.button(
        "🚀 Build Knowledge Graph",
        type="primary",
        use_container_width=True,
    ):
        with st.status("Building GraphRAG Pipeline…", expanded=True) as status:
            log_placeholder = st.empty()
            logs: list[str] = []
            current_stage_label = ""
            success = True

            if dataset_source == "local" or dataset_source == "Upload dataset":
                ingestion_mode = IngestionMode.LOCAL
            else:
                ingestion_mode = IngestionMode.GDELT

            build_gen = run_full_build(
                ingestion_mode=ingestion_mode,
                dataset_path=dataset_path or pipeline_status.dataset_path,
                max_records=max_records,
                query=gdelt_query,
                force_rebuild=False,
            )

            try:
                for progress in build_gen:
                    if progress.stage_label != current_stage_label:
                        current_stage_label = progress.stage_label
                        status.update(
                            label=f"Stage: {current_stage_label}…"
                        )

                    if progress.status == "skipped":
                        logs.append(f"⏭️ {progress.message}\n")
                    elif progress.status == "running" and progress.log_line:
                        logs.append(progress.log_line)
                    elif progress.status == "running" and progress.message:
                        logs.append(f"🔄 {progress.message}\n")
                    elif progress.status == "done":
                        logs.append(f"✅ {progress.message}\n")
                    elif progress.status == "error":
                        logs.append(f"❌ {progress.message}\n")
                        success = False

                    log_placeholder.code(
                        "".join(logs[-30:]), language="log"
                    )

            except Exception as exc:
                import traceback
                tb = traceback.format_exc()
                logging.getLogger(__name__).error(
                    "Pipeline build raised an exception:\n%s", tb
                )
                logs.append(f"❌ Unexpected error: {exc}\n")
                log_placeholder.code("".join(logs[-30:]), language="log")
                success = False

            if success and os.path.exists(GRAPH_OUTPUT_PATH):
                status.update(
                    label="Knowledge graph built successfully!",
                    state="complete",
                    expanded=False,
                )
                st.balloons()
                st.rerun()
            elif not success:
                upload_stage = "Extraction & Embedding"
                if current_stage_label == upload_stage:
                    st.error(
                        f"✅ **Upload successful** — but the **{current_stage_label}** "
                        "processing stage failed.\n\n"
                        "Check the logs above. The uploaded file is saved and you can "
                        "retry the build.",
                        icon="⚙️",
                    )
                else:
                    st.error(
                        f"The **{current_stage_label}** stage failed. "
                        "Check the logs above for details.",
                        icon="❌",
                    )
                status.update(
                    label=f"Failed at: {current_stage_label}",
                    state="error",
                    expanded=True,
                )

    st.stop()


# Process any pending query BEFORE rendering
if st.session_state.pending_query:
    _process_pending(settings)


# ═════════════════════════════════════════════════════════════════════
# 7.  HEADER
# ═════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <div class="app-header">
        <h1>🔬 GraphRAG Research Assistant</h1>
        <p>Temporal Knowledge Graph · Retrieval-Augmented Generation · Explainable AI</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ═════════════════════════════════════════════════════════════════════
# 8.  MAIN LAYOUT
# ═════════════════════════════════════════════════════════════════════
if not st.session_state.messages:
    # ── Welcome screen (no conversation yet) ──
    selected_example = render_welcome()
    if selected_example:
        _submit_query(selected_example)
        st.rerun()
else:
    # ── Two-column layout: Chat (60%) | Analysis (40%) ──
    chat_col, analysis_col = st.columns([0.60, 0.40], gap="medium")

    with chat_col:
        render_chat_history(
            st.session_state.messages,
            show_prompt=settings["show_prompt"],
            show_explanation=settings["show_explanation"],
        )

    with analysis_col:
        latest = st.session_state.latest_result

        (
            tab_graph,
            tab_timeline,
            tab_events,
            tab_explain,
            tab_stats,
        ) = st.tabs(
            [
                "🕸️ Graph",
                "📅 Timeline",
                "📋 Events",
                "🔍 Explanation",
                "📊 Statistics",
            ]
        )

        with tab_graph:
            subgraph = latest.get("subgraph_data") if latest else None
            render_graph_tab(subgraph)

        with tab_timeline:
            events = (
                latest.get("ranked_event_details") if latest else None
            )
            render_timeline_tab(events)

        with tab_events:
            events = (
                latest.get("ranked_event_details") if latest else None
            )
            render_events_tab(events)

        with tab_explain:
            explanation = (
                latest.get("retrieval_explanation") if latest else None
            )
            render_explanation_tab(explanation)

        with tab_stats:
            render_stats_tab(latest)


# ═════════════════════════════════════════════════════════════════════
# 9.  CHAT INPUT  (always at bottom, handled last)
# ═════════════════════════════════════════════════════════════════════
if prompt := st.chat_input("Ask anything about the events…"):
    _submit_query(prompt)
    st.rerun()
