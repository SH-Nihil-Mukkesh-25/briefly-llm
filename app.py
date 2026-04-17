"""
Main application entry point via Streamlit.
"""

import streamlit as st
import logging
from dotenv import load_dotenv

# Load environment variables (like GOOGLE_API_KEY) from .env file
load_dotenv()

from ingestion import process_urls
from chunking import process_documents
from embeddings import EmbeddingGenerator
from vector_store import FAISSIndexManager
from rag_pipeline import RAGPipeline

# Basic layout config
st.set_page_config(page_title="RAG Article Assistant", page_icon="📖", layout="centered")

# ==========================================
# State Management
# ==========================================
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None
if "embedder" not in st.session_state:
    st.session_state.embedder = None
if "ingested_count" not in st.session_state:
    st.session_state.ingested_count = 0

def get_or_create_components():
    """Initializes embeddings, FAISS, and RAG classes if not alive."""
    if st.session_state.vector_store is None:
        embedder = EmbeddingGenerator()
        vector_store = FAISSIndexManager(embedding_function=embedder.embed_query)
        rag_pipeline = RAGPipeline(vector_store=vector_store)
        
        st.session_state.embedder = embedder
        st.session_state.vector_store = vector_store
        st.session_state.rag_pipeline = rag_pipeline
        
    return st.session_state.embedder, st.session_state.vector_store, st.session_state.rag_pipeline

def handle_ingestion_pipeline(urls: list[str]):
    """Orchestrates ingestion -> chunking -> embedding -> faiss."""
    embedder, vector_store, _ = get_or_create_components()
    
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
        st.session_state.ingested_count += len(valid_docs)
    else:
        raise RuntimeError("Failed to generate embeddings for the documents.")

# ==========================================
# App UI Layout
# ==========================================
st.title("📖 RAG Article Assistant")
st.markdown("Load articles from the web and interactively ask questions about them using Google Gemini.", unsafe_allow_html=True)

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
                except Exception as e:
                    st.error(f"Error during framework ingestion: {str(e)}")
                    logging.exception("Ingestion runtime error.")
            
    # Conditional success info
    if st.session_state.ingested_count > 0:
         st.info(f"✅ Total documents successfully loaded into memory: **{st.session_state.ingested_count}**")

st.divider()

# SECTION 2: Ask Questions
with st.container():
    st.subheader("2. Ask Questions", anchor=False)
    
    query = st.text_input("Ask a question about the ingested articles:")
    
    # Bonus Feature: Disable button if no state
    is_disabled = st.session_state.ingested_count == 0
    
    if st.button("Get Answer", disabled=is_disabled):
        if not query.strip():
            st.warning("Please enter a question to search for.")
        else:
            with st.spinner("Analyzing context and generating answer..."):
                try:
                    _, _, pipeline = get_or_create_components()
                    answer, sources = pipeline.generate_answer(query)
                    
                    st.markdown("### Answer")
                    st.write(answer)
                    
                    if sources:
                        st.markdown("### Sources")
                        for idx, source in enumerate(sources, start=1):
                            st.markdown(f"{idx}. [{source}]({source})")
                except Exception as e:
                    st.error(f"Error during generative response: {str(e)}")
                    logging.exception("QA runtime error.")
