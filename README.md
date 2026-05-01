# Briefly LLM

> **Hybrid RAG + Temporal Knowledge Graph pipeline for structured reasoning over time.**

Standard RAG systems retrieve *what* happened. Briefly LLM answers *when*, *in what order*, and *why* — by fusing semantic vector search with a live Neo4j Knowledge Graph.

---

## The Problem

Proximity in vector space ≠ chronological sequence.

When you ask *"What events directly led to the acquisition?"*, a standard RAG pipeline pulls contextually similar chunks — but has no mechanism to traverse causal chains or enforce temporal ordering. It hallucinates sequences. It loses the thread.

---

## The Solution

Briefly LLM runs a **5-phase pipeline** that treats time as a first-class citizen:

```
URL Input → Semantic Chunking → Temporal Extraction → Graph Construction → Hybrid Query Routing
```

Queries that require temporal traversal are routed to Neo4j (Cypher). Everything else hits the FAISS vector store. The result is fused into a single, grounded response.

---

## Pipeline

### Phase 1 — Advanced RAG Orchestration
Ingests unstructured text from any URL using a fallback-heavy scraping engine (Playwright for JS-heavy sites). Content is chunked and indexed into a **FAISS** vector store for high-recall retrieval.

### Phase 2 — Structured Temporal Extraction
Uses **Gemini 1.5 Flash/Pro** to parse retrieved chunks into structured event objects, each capturing:
- **Actors** — who was involved
- **Actions** — what occurred
- **Locations** — where it happened
- **Raw time mentions** — the unparsed temporal signal

### Phase 3 — Chronological Normalization
Resolves relative time expressions (`"three days later"`, `"the following quarter"`) into **ISO-8601 timestamps** and assigns ordinal positions to establish sequence.

### Phase 4 — Knowledge Graph Construction (Neo4j)
Persists events as nodes with deterministic hashing for deduplication. Three relationship types are established:

| Relationship | Meaning |
|---|---|
| `(Entity)-[:INVOLVED_IN]->(Event)` | Actor participation |
| `(Event)-[:BEFORE]->(Event)` | Temporal chaining |
| `(Event)-[:AFFECTS]->(Entity)` | Causal linking |

### Phase 5 — Hybrid Query Routing
An intent classifier routes each query to the optimal retrieval path:
- **Temporal / relational queries** → Cypher traversal on Neo4j
- **Semantic / factual queries** → FAISS vector search
- **Complex queries** → Both, fused by the hybrid orchestrator

---

## Architecture

```
app.py                   # Streamlit frontend
├── rag_pipeline.py      # Vector search & answer generation
├── graph_db.py          # Neo4j driver, schema, multi-hop traversal
├── query_router.py      # Intent classification (RAG vs. Graph)
├── hybrid_orchestrator.py  # Context fusion: graph timeline + doc snippets
└── temporal_extraction.py  # LLM-powered event & entity extraction
```

---

## Setup

### Prerequisites

- Python 3.9+
- Neo4j instance — local or [AuraDB free tier](https://neo4j.com/cloud/platform/aura-graph-database/)
- Google Gemini API key — from [Google AI Studio](https://aistudio.google.com/)

### Install

```bash
# Clone and enter the repo
git clone <repo-url>
cd briefly-llm

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install Playwright browser for scraping
playwright install chromium
```

### Configure

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key_here

NEO4J_URI=bolt://localhost:7687     # or neo4j+s://... for AuraDB
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password_here
```

### Run

```bash
python -m streamlit run app.py
```

1. **Ingest** — paste article URLs into the ingestion panel (Wikipedia, news sites, etc.)
2. **Query** — ask temporal questions: *"What happened before X?"*, *"What caused Y?"*
3. **Inspect** — view the answer, extracted timeline, and system debug panel side-by-side

---

## Use Cases

This architecture is purpose-built for domains where **sequence of events matters as much as content**:

- **Legal research** — reconstructing chains of actions and decisions
- **Investigative journalism** — mapping timelines from disparate sources
- **Financial analysis** — ordering events to establish causality

---

## Technical Highlights

| Capability | Implementation |
|---|---|
| Hallucination reduction | Graph-constrained temporal reasoning |
| Multi-hop reasoning | Cypher traversal across causal `[:BEFORE]` / `[:AFFECTS]` chains |
| Deduplication | Deterministic node hashing in Neo4j |
| Latency optimization | Intent-based routing avoids unnecessary graph traversal |
| JS-heavy site support | Playwright fallback in ingestion layer |