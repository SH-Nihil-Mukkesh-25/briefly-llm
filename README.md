# Briefly LLM: 3-Phase RAG + Timeline Pipeline

This project implements an end-to-end research pipeline:

- **Phase 1 - RAG Pipeline**: ingest URLs, clean text, chunk content, generate embeddings, retrieve context, answer questions.
- **Phase 2 - Temporal Event Extraction**: extract structured events from retrieved context (`who`, `what`, `when`, `where`, `how`).
- **Phase 3 - Temporal Ordering**: sort extracted events chronologically and assign temporal relations (`before`, `after`, `during`, `subsequent`).

The app is built with **Streamlit** and uses **Google Gemini** for generation + extraction.

## Project Structure

- `app.py` - Streamlit UI and orchestration
- `ingestion.py` - URL fetching, readability extraction, JS fallback with Playwright
- `chunking.py` - text chunking for retrieval
- `embeddings.py` - Gemini embedding generation
- `vector_store.py` - in-memory vector index and semantic search
- `rag_pipeline.py` - QA generation and timeline generation entry points
- `temporal_extraction.py` - Phase 2 structured event extraction
- `temporal_ordering.py` - Phase 3 ordering and temporal relation inference

## Requirements

- Python 3.9+
- Google Gemini API key

Install dependencies:

```bash
pip install -r requirements.txt
```

Install browser runtime for JS-heavy pages:

```bash
playwright install chromium
```

Create `.env` in project root:

```env
GOOGLE_API_KEY="your_api_key_here"
```

## Run the App

```bash
streamlit run app.py
```

## How to Use

### Step 1: Ingest URLs (Phase 1)

1. Paste one URL per line.
2. Click **Ingest**.
3. Wait for chunking + embedding to complete.

### Step 2: Ask RAG Questions (Phase 1)

1. Enter a question.
2. Click **Get Answer**.
3. Review generated answer + sources.

### Step 3: Generate Timeline (Phase 2 + 3)

1. Enter a timeline-focused query (example: `Build timeline of attacks and response actions`).
2. Click **Generate Timeline**.
3. Review:
   - extracted event records
   - chronological ordering
   - inferred temporal relation per event
   - source links

## Timeline Output Fields

Each timeline row contains:

- `order` - chronological position
- `actor` - who performed the action
- `action` - what happened
- `timestamp` - original time mention from source texts
- `normalized_timestamp` - parsed ISO timestamp when possible
- `location` - where event occurred
- `method` - how it occurred
- `temporal_relation` - relation to prior event
- `evidence` - supporting text snippet
- `source_url` - originating URL

## Notes

- Timeline quality depends on source article quality and timestamp clarity.
- Events without parseable timestamps are placed after timestamped events.
- The system never intentionally fabricates events; extraction is constrained to retrieved context.
