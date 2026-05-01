"""
Main application entry point via Streamlit.
"""

import logging
import streamlit as st
from dotenv import load_dotenv

# Load environment variables early for Neo4j Aura stability
load_dotenv(override=True)
import os
import logging

# Initialize logger for app.py
logger = logging.getLogger(__name__)

from ingestion import process_urls
from chunking import process_documents
from embeddings import EmbeddingGenerator
from vector_store import FAISSIndexManager
from rag_pipeline import RAGPipeline
from graph_db import GraphDB
from query_router import QueryRouter, QueryPath

# Basic layout config
st.set_page_config(page_title="RAG Article Assistant", page_icon="📖", layout="centered")

# ==========================================
# State Management
# ==========================================
if "documents" not in st.session_state:
    st.session_state["documents"] = []
if "vector_store" not in st.session_state:
    st.session_state["vector_store"] = None
if "rag_pipeline" not in st.session_state:
    st.session_state["rag_pipeline"] = None
if "graph_db" not in st.session_state:
    st.session_state["graph_db"] = None
if "is_ingested" not in st.session_state:
    st.session_state["is_ingested"] = False

def get_or_create_components():
    """Initializes embeddings, FAISS, RAG, and GraphDB classes with fallback."""
    if st.session_state["vector_store"] is None:
        embedder = EmbeddingGenerator()
        vector_store = FAISSIndexManager(embedding_function=embedder.embed_query)
        st.session_state["vector_store"] = vector_store
        
        # Safe GraphDB Initialization
        try:
            graph_db = GraphDB()
            st.session_state["graph_db"] = graph_db
            logger.info("Knowledge Graph (Neo4j) initialized successfully.")
        except Exception as e:
            st.session_state["graph_db"] = None
            st.warning("⚠️ Knowledge Graph features are disabled (Connection Failed). Semantic RAG will still work.")
            logger.warning(f"GraphDB initialization skipped: {e}")

        # Initialize RAG Pipeline (handles None graph_db gracefully)
        st.session_state["rag_pipeline"] = RAGPipeline(
            vector_store=vector_store, 
            graph_db=st.session_state["graph_db"]
        )
        
    return st.session_state["vector_store"], st.session_state["rag_pipeline"]

def handle_ingestion_pipeline(urls: list[str]):
    """Orchestrates ingestion -> chunking -> embedding -> faiss."""
    vector_store, _ = get_or_create_components()
    embedder = EmbeddingGenerator()
    
    # 1. Ingestion
    docs = process_urls(urls)
    valid_docs = [doc for doc in docs if doc["content"].strip()]
    
    if not valid_docs:
         raise RuntimeError("Failed to extract meaningful text from any of the URLs provided.")
         
    # 2. Chunking
    chunks = process_documents(valid_docs)
    
    # 3. Embeddings mapping
    embedded_chunks = embedder.process_chunks(chunks)
    
    # 4. Add to Memory Index
    if embedded_chunks:
        vector_store.add_documents(embedded_chunks)
        st.session_state["documents"].extend(valid_docs)
        st.session_state["is_ingested"] = True
    else:
        raise RuntimeError("Failed to generate embeddings for the documents.")

# ==========================================
# App UI Layout
# ==========================================
st.title("📖 Briefly LLM: Hybrid Intelligence")
st.markdown(
    "Synthesize deep insights using **Hybrid RAG + Temporal Knowledge Graphs**.",
    unsafe_allow_html=True,
)

# SECTION 1: URL Ingestion
with st.container():
    st.subheader("1. URL Ingestion", anchor=False)
    
    urls_input = st.text_area(
        "Paste multiple URLs (one per line):", 
        height=130, 
        placeholder="https://en.wikipedia.org/wiki/Retrieval-augmented_generation\nhttps://..."
    )
    
    if st.button("Ingest", type="primary"):
        urls_list = [url.strip() for url in urls_input.split('\n') if url.strip()]
        
        if not urls_list:
            st.error("Please enter at least one URL to ingest.")
        else:
            with st.spinner("Processing documents (downloading, chunking, and embedding)..."):
                try:
                    handle_ingestion_pipeline(urls_list)
                    st.success(f"Successfully processed {len(urls_list)} URLs!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error during framework ingestion: {str(e)}")
                    logging.exception("Ingestion runtime error.")
            
    # Conditional success info
    if st.session_state["is_ingested"]:
         st.info(f"✅ Total documents successfully loaded into memory: **{len(st.session_state['documents'])}**")

st.divider()

# SECTION 2: Hybrid Search & Analysis
with st.container():
    st.subheader("2. Hybrid Intelligence Query", anchor=False)
    
    query = st.text_input(
        "Enter your query (e.g., 'Timeline of events before X' or 'What happened?'):",
        placeholder="Reasoning automatically switches between Vector RAG and Knowledge Graph..."
    )
    
    is_disabled = not st.session_state["is_ingested"]
    
    if st.button("🧠 Search Intelligence", disabled=is_disabled, type="primary"):
        if not query.strip():
            st.warning("Please enter a query.")
        else:
            with st.spinner("Reasoning across knowledge..."):
                try:
                    # 1. Component Access
                    _, pipeline = get_or_create_components()
                    router = QueryRouter()
                    
                    # 2. Initial Routing (Hard Rules + Scoring)
                    path = router.classify_intent(query)
                    graph_results = {}
                    final_answer = ""
                    sources = []
                    graph_used = False
                    
                    # 3. Execution (Hybrid Orchestration)
                    _, pipeline = get_or_create_components()
                    
                    if path == QueryPath.GRAPH:
                        # ALWAYS RUN TIMELINE FOR GRAPH PATH
                        graph_results = pipeline.generate_timeline(query)
                        events = graph_results.get("events", [])
                        mode_display = "🧠 Graph Mode (Intent Detected)"
                        
                        if events:
                            graph_used = True
                            # Force hybrid reasoning if events found
                            hybrid_result = pipeline.hybrid_query(query)
                            final_answer = hybrid_result.get("answer", "")
                            sources = hybrid_result.get("sources", [])
                        else:
                            # Fallback if extraction failed despite intent
                            logger.info("Graph path selected but no events extracted. Falling back to semantic RAG.")
                            final_answer, sources = pipeline.generate_answer(query)
                            st.warning("No events extracted → fallback to RAG")
                    else:
                        # Standard Vector RAG
                        final_answer, sources = pipeline.generate_answer(query)
                        mode_display = "🔍 RAG Mode (Semantic Retrieval)"

                    # 4. UI RENDERING
                    st.divider()
                    st.write("DEBUG GRAPH OUTPUT:", graph_results)
                    
                    # 4.1 Mode Indicator
                    if graph_used:
                        st.success(mode_display)
                    else:
                        st.info(mode_display)
                    
                    # 4.2 Timeline Section
                    events = graph_results.get("events", [])
                    if events:
                        st.subheader("📅 Strategic Timeline", anchor=False)
                        for i, e in enumerate(events, 1):
                            with st.container():
                                col1, col2 = st.columns([1, 4])
                                with col1:
                                    st.markdown(f"**{e.get('timestamp', 'N/A')}**")
                                    st.caption(e.get('temporal_relation', ''))
                                with col2:
                                    st.markdown(f"**Actor:** {e.get('actor', 'Unknown')}")
                                    st.markdown(f"**Action:** {e.get('action', 'Unknown')}")
                                    st.markdown(f"**Location:** {e.get('location', 'N/A')}")
                                st.markdown("---")

                    # 4.3 Final Answer
                    if final_answer:
                        st.subheader("💡 Final Answer", anchor=False)
                        st.write(final_answer)
                    else:
                        st.warning("No results found. Try a different query.")

                    # 4.4 Sources
                    if sources:
                        with st.expander("🔗 Evidence Sources"):
                            for idx, source in enumerate(sources, start=1):
                                st.markdown(f"{idx}. [{source}]({source})")

                    # 4.5 Debug Panel
                    with st.expander("🛠️ System Debug"):
                        st.json({
                            "intent_path": path.value,
                            "events_count": len(events),
                            "graph_database_used": graph_used,
                            "extraction_status": graph_results.get("message", "N/A")
                        })
                                
                except Exception as e:
                    st.error(f"Intelligence synthesis failed: {str(e)}")
                    logging.exception("Hybrid search error.")
