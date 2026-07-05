# Briefly-LLM

Briefly-LLM is a modular research pipeline for news ingestion, preprocessing, event extraction, embeddings, temporal graph construction, and **LLM-powered temporal summarisation**. It collects articles from GDELT, extracts article text, runs local NLP/SLM components, builds a temporal event graph, and uses a Retrieval-Augmented Generation (RAG) system backed by a **local Ollama LLM (qwen3)** to answer temporal queries over the event graph. No cloud API keys are required — the entire pipeline runs offline.

The project is useful for research on hybrid LLM-based news summarisation, event intelligence, temporal reasoning, and graph-based analysis of real-world news streams.

## What This Project Does

1. Downloads English news article metadata from the GDELT v2 API.
2. Extracts readable article text from URLs using `trafilatura`.
3. Cleans text, tokenizes sentences, and normalizes timestamps.
4. Runs NLP extraction for sentiment, named entities, event triggers, temporal expressions, and event-entity relations.
5. Enriches events with OpenStreetMap geocoding, FLAN-T5 summaries, and semantic embeddings.
6. Writes complete JSONL outputs for downstream use.
7. Builds a temporal event graph with NetworkX and optionally exports it to Neo4j.
8. Performs hybrid vector + graph retrieval over the temporal event graph to find query-relevant event subgraphs.
9. Generates temporal-aware summaries using a local Ollama LLM (`qwen3` by default) via the RAG pipeline, grounded in BEFORE / AFTER / SIMILAR relations.
10. Evaluates generated summaries using ROUGE, BERTScore, token-level F1, and event-extraction F1.

## Project Team Responsibilities

| Member | Responsibility | Main files | Contract |
|---|---|---|---|
| Member 1 | News ingestion, preprocessing, SLM/NLP extraction, event enrichment, summaries, and embeddings | `main.py`, `run_full_pipeline.py`, `ingestion/`, `preprocessing/`, `extraction/`, `embeddings/`, `utils/` | Produces standardized event records |
| Member 2 | Temporal graph construction, NetworkX working graph, Neo4j export support, and temporal reasoning / GNN task | `temporal_graph/` | Consumes `outputs/events.jsonl`, produces `outputs/nx_temporal_event_graph.json` |
| Member 3 | LLM integration, GraphRAG pipeline, temporal prompt engineering, Gemini summarisation, and evaluation metrics | `llm_rag/`, `evaluation/`, `run_rag_pipeline.py` | Consumes `outputs/nx_temporal_event_graph.json`, produces LLM-generated temporal summaries |

The agreed integration contract is:

```text
Member 1 extraction modules
        |
        v
run_full_pipeline.py
        |
        v
outputs/events.jsonl          ← Member 1 → Member 2 boundary
        |
        v
Member 2 graph builder
        |
        v
NetworkX graph
        |
        v
outputs/nx_temporal_event_graph.json   ← Member 2 → Member 3 boundary
        |
        v
Member 3 GraphRAG retriever
        |
        v
Gemini LLM (temporal summarisation)
        |
        v
Final answer + evaluation metrics
```

Each member consumes only stable file-based outputs from the previous stage, so internals can be updated independently.

## Key Features

**Member 1 — Ingestion & Extraction**
- GDELT v2 news ingestion with retry/backoff and local cache fallback.
- Article body extraction with `trafilatura`.
- Text cleaning and NLTK sentence tokenization.
- Timestamp normalization for GDELT and natural date strings.
- DistilBERT sentiment classification.
- spaCy named entity recognition.
- Keyword event detection for natural disasters, conflict, and politics.
- TimeML/TIMEX3-style temporal expression extraction.
- Event-object construction from event triggers and named entities.
- FLAN-T5 Small event summarization.
- MiniLM default embeddings with optional DistilBERT, TinyBERT, and MobileBERT backends.
- OpenStreetMap Nominatim geocoding through `geopy`.

**Member 2 — Temporal Graph**
- NetworkX temporal graph construction with BEFORE / AFTER / SIMILAR / HAS_LOCATION / HAS_ORG / HAS_PERSON edges.
- Optional Neo4j graph persistence.
- GraphSAGE-style GNN for BEFORE / AFTER temporal link prediction.

**Member 3 — LLM / RAG / Evaluation**
- Hybrid vector + graph retriever: cosine-similarity seed selection over event embeddings, then BFS expansion through temporal and semantic edges.
- Temporal-aware prompt engineering that injects events in strict chronological order with explicit BEFORE / AFTER relation labels.
- Local Ollama LLM integration (`qwen3` by default) for grounded news summarisation — fully offline, no API key required.
- Evaluation suite: ROUGE-1/2/L, BERTScore, token-level Precision/Recall/F1, and event-extraction F1.
- CLI (`run_rag_pipeline.py`) with single-query and batch evaluation modes.
- Component verification script for all major modules.

## Repository Structure

```text
briefly-llm/
├── embeddings/                          # Member 1
│   └── embedder.py
├── evaluation/                          # Member 3 — NEW
│   ├── __init__.py
│   └── metrics.py                       # ROUGE, BERTScore, Token-F1, Event-F1
├── extraction/                          # Member 1
│   ├── event_detector.py
│   ├── flan_summarizer.py
│   ├── ner.py
│   ├── relation_extractor.py
│   ├── temporal_extractor.py
│   └── timeml_extractor.py
├── ingestion/                           # Member 1
│   ├── article_extractor.py
│   ├── gdelt_downloader.py
│   └── geo_enricher.py
├── llm_rag/                             # Member 3 — NEW
│   ├── __init__.py
│   ├── llm_client.py                    # Gemini API wrapper
│   ├── prompts.py                       # Temporal-aware prompt templates
│   ├── retriever.py                     # Hybrid vector + BFS graph retriever
│   └── summarizer.py                   # Pipeline orchestrator (SummaryResult)
├── preprocessing/                       # Member 1
│   ├── cleaner.py
│   ├── sentiment_analyzer.py
│   ├── timestamp_normalizer.py
│   └── tokenizer.py
├── temporal_graph/                      # Member 2
│   ├── __init__.py
│   ├── gnn_temporal_link_predictor.py
│   ├── neo4j_exporter.py
│   ├── run_graph_pipeline.py
│   └── temporal_event_graph_builder.py
├── tests/
│   └── test_all_modules.py
├── utils/
│   └── entity_filter.py
├── main.py
├── run_full_pipeline.py
├── run_rag_pipeline.py                  # Member 3 — NEW CLI entry point
├── requirements.txt
└── README.md
```

Runtime outputs are created automatically:

```text
data/
├── raw/raw_articles.jsonl
└── processed/processed_articles.jsonl

outputs/
├── full_pipeline.jsonl
├── events.jsonl
├── nx_temporal_event_graph.json
├── gnn_temporal_link_predictor.pt       # Member 2 (optional)
├── gnn_temporal_link_metrics.json       # Member 2 (optional)
└── rag_eval_results.json                # Member 3 batch evaluation output
```

## System Architecture

```mermaid
flowchart TD
    A[GDELT v2 API] --> B[Article metadata]
    B --> C{Article text available?}
    C -- Yes --> E[Raw article record]
    C -- No --> D[trafilatura article extraction]
    D --> E

    E --> F[TextCleaner]
    F --> G[SentenceTokenizer]
    E --> H[TimestampNormalizer]

    G --> I[SentimentAnalyzer<br/>DistilBERT SST-2]
    G --> J[NERExtractor<br/>spaCy en_core_web_sm]
    G --> K[EventDetector<br/>Keyword rules]
    G --> L[TimeMLExtractor<br/>TIMEX3-style dates]

    J --> M[RelationExtractor]
    K --> M
    M --> N[Event objects]
    N --> O[GeoEnricher<br/>OSM Nominatim]
    N --> P[FlanSummarizer<br/>FLAN-T5 Small]
    N --> Q[EventEmbedder<br/>MiniLM default]

    H --> R[Full pipeline records]
    I --> R
    L --> R
    O --> R
    P --> R
    Q --> R

    R --> S[outputs/full_pipeline.jsonl]
    R --> T[outputs/events.jsonl]
    T --> U[Member 2 Graph Builder]
    U --> V[NetworkX temporal graph]
    V --> W[outputs/nx_temporal_event_graph.json]
    V --> X[Neo4j optional export]
    V --> Y[Temporal GNN task<br/>BEFORE/AFTER link prediction]

    W --> Z1[TemporalGraphRetriever<br/>Member 3]
    Z1 -->|vector seed + BFS| Z2[Temporal Subgraph]
    Z2 --> Z3[build_temporal_prompt<br/>chronological context]
    Z3 --> Z4[GeminiClient<br/>gemini-2.0-flash]
    Z4 --> Z5[SummaryResult]
    Z5 --> Z6[RAGEvaluator<br/>ROUGE · BERTScore · F1]
```

## Workflow Diagram

```mermaid
sequenceDiagram
    participant User
    participant Pipeline as run_full_pipeline.py
    participant GDELT as GDELT API
    participant Cache as Local Cache
    participant NLP as NLP Modules
    participant Output as JSONL Outputs
    participant Graph as Graph Pipeline
    participant Neo4j

    User->>Pipeline: python run_full_pipeline.py
    Pipeline->>GDELT: Fetch article list
    alt API available
        GDELT-->>Pipeline: Article metadata
    else API rate-limited or offline
        Pipeline->>Cache: Read data/raw/raw_articles.jsonl
        Cache-->>Pipeline: Cached articles
    end
    Pipeline->>Pipeline: Extract article body
    Pipeline->>Pipeline: Clean and tokenize text
    Pipeline->>NLP: Sentiment, NER, events, time, relations
    NLP-->>Pipeline: Structured event objects
    Pipeline->>NLP: Summaries, geocoding, embeddings
    Pipeline->>Output: Write full_pipeline.jsonl and events.jsonl
    User->>Graph: python temporal_graph/run_graph_pipeline.py
    Graph->>Output: Read outputs/events.jsonl
    Graph->>Graph: Add entity, temporal, and similarity edges
    Graph->>Output: Write nx_temporal_event_graph.json
    opt --export_neo4j
        Graph->>Neo4j: Persist graph
    end
```

## Module Breakdown

### Member 1 — Ingestion, Preprocessing, Extraction

| Stage | Module | Responsibility | Main Output |
|---|---|---|---|
| News download | `ingestion/gdelt_downloader.py` | Fetches GDELT articles, retries failures, falls back to cache | Article metadata |
| Article extraction | `ingestion/article_extractor.py` | Extracts article text from URLs | Plain text |
| Geocoding | `ingestion/geo_enricher.py` | Converts locations to coordinates | Lat/lon records |
| Cleaning | `preprocessing/cleaner.py` | Removes URLs and normalizes whitespace | Clean text |
| Tokenization | `preprocessing/tokenizer.py` | Splits article text into sentences | Sentence list |
| Timestamp normalization | `preprocessing/timestamp_normalizer.py` | Converts date strings to ISO-like UTC timestamps | `YYYY-MM-DDTHH:MM:SSZ` |
| Sentiment | `preprocessing/sentiment_analyzer.py` | Runs DistilBERT SST-2 classification | Sentiment label/score |
| NER | `extraction/ner.py` | Extracts named entities with spaCy | Entity list |
| Event detection | `extraction/event_detector.py` | Detects rule-based event triggers | Event trigger list |
| Temporal extraction | `extraction/timeml_extractor.py` | Extracts DATE/TIME/DURATION values | TIMEX3-like records |
| Basic date extraction | `extraction/temporal_extractor.py` | Extracts spaCy DATE entities | Date strings |
| Relation extraction | `extraction/relation_extractor.py` | Binds events to locations, dates, orgs, persons | Event objects |
| SLM summarization | `extraction/flan_summarizer.py` | Generates event summaries with FLAN-T5 Small | One-sentence summary |
| Embeddings | `embeddings/embedder.py` | Encodes titles and event contexts | Dense vectors (384-dim) |
| Entity filtering | `utils/entity_filter.py` | Removes noisy/duplicate entities | Clean entities |

### Member 2 — Temporal Graph

| Stage | Module | Responsibility | Main Output |
|---|---|---|---|
| Graph builder | `temporal_graph/temporal_event_graph_builder.py` | Builds NetworkX temporal event graph with BEFORE/AFTER/SIMILAR/entity edges | `MultiDiGraph` / JSON |
| Neo4j exporter | `temporal_graph/neo4j_exporter.py` | Persists graph to Neo4j | Neo4j graph |
| GNN trainer | `temporal_graph/gnn_temporal_link_predictor.py` | GraphSAGE-style BEFORE/AFTER link prediction | Model checkpoint + metrics |

### Member 3 — LLM / RAG / Evaluation

| Stage | Module | Responsibility | Main Output |
|---|---|---|---|
| Graph retrieval | `llm_rag/retriever.py` | Embeds query via `EventEmbedder`, cosine-ranks Event nodes, BFS-expands through temporal/entity edges | `nx.MultiDiGraph` subgraph |
| Prompt engineering | `llm_rag/prompts.py` | Converts subgraph into chronologically ordered context; injects BEFORE/AFTER/SIMILAR labels | LLM prompt string |
| LLM client | `llm_rag/llm_client.py` | Wraps `google-generativeai` Gemini SDK; reads key from env | Generated text |
| Summarizer | `llm_rag/summarizer.py` | Orchestrates retriever → prompt → LLM; returns `SummaryResult` | `SummaryResult` dataclass |
| Evaluation | `evaluation/metrics.py` | ROUGE-1/2/L, BERTScore, token-level P/R/F1, event-extraction F1 | Score dicts |

## Event Categories

`EventDetector` currently uses deterministic keyword matching.

| Event type | Keywords |
|---|---|
| Natural Disaster | `earthquake`, `flood`, `tsunami`, `cyclone`, `hurricane`, `wildfire`, `volcano` |
| Conflict | `war`, `attack`, `bombing`, `protest`, `riot` |
| Politics | `election`, `vote`, `parliament`, `government` |

## Models and Services

| Component | Model/service | Member | Purpose |
|---|---|---|---|
| Sentiment | `distilbert-base-uncased-finetuned-sst-2-english` | 1 | Positive/negative sentiment |
| SLM Summarization | `google/flan-t5-small` | 1 | Per-event summary generation |
| Default embeddings | `all-MiniLM-L6-v2` | 1 | 384-dimensional context vectors |
| Alternative embeddings | `distilbert-base-uncased` | 1 | 768-dimensional mean-pooled embeddings |
| Alternative embeddings | `huawei-noah/TinyBERT_General_4L_312D` | 1 | 312-dimensional embeddings |
| Alternative embeddings | `google/mobilebert-uncased` | 1 | 512-dimensional embeddings |
| NER/time entities | `en_core_web_sm` | 1 | Named entities and DATE/TIME detection |
| Article extraction | `trafilatura` | 1 | Main article text extraction |
| Geocoding | OpenStreetMap Nominatim | 1 | Location to coordinates |
| Graph database | Neo4j | 2 | Optional persistent graph storage |
| LLM backend | `qwen3` via Ollama (default) | 3 | Temporal news summarisation — fully local, no API key needed |
| Semantic evaluation | BERTScore (auto BERT) | 3 | Semantic similarity between generated and reference text |

## Installation

Create a virtual environment:

```bash
python -m venv venv
```

Activate it.

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU acceleration (NVIDIA RTX 5060 / Blackwell `sm_120` support), install the CUDA 12.8 enabled PyTorch nightly build:

```bash
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128 --force-reinstall
```

Download the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

The first run may also download Hugging Face, sentence-transformers, and NLTK assets.


## Quick Start

### Local Dataset Mode (Offline, Reproducible & Rate-Limit-Free)

To run the pipeline entirely offline without hitting GDELT API rate limits or OpenStreetMap geocoding delays, download the CC-News dataset once:

```bash
# Download a 1,000 article English news sample from Common Crawl/Hugging Face
python dataset/download_cc_news.py --max_articles 1000
```

Then run the pipeline using the `--local_dataset` flag. It bypasses GDELT, reads from the local Parquet file, and runs fully offline:

```bash
python run_full_pipeline.py --local_dataset dataset/cc_news.parquet --max_records 100 --force_rebuild_processed
```

### Step 1 — Fetch from GDELT & Run NLP Extraction (Online Mode)

Fetch 20 earthquake articles from the GDELT v2 API, extract full article text, and run the complete NLP/SLM pipeline:

```bash
python run_full_pipeline.py --query "earthquake sourcelang:English" --max_records 20 --force_rebuild_processed
```

Other useful queries:

```bash
# Floods
python run_full_pipeline.py --query "flood sourcelang:English" --max_records 20 --force_rebuild_processed

# Conflict
python run_full_pipeline.py --query "attack protest sourcelang:English" --max_records 20 --force_rebuild_processed

# Basic ingestion only (no NLP extraction)
python main.py
```

**Outputs:**

```text
data/raw/raw_articles.jsonl
data/processed/processed_articles.jsonl
outputs/events.jsonl          ← input for Step 2
outputs/full_pipeline.jsonl
```

### GPU Acceleration & Stage Timings

When CUDA is available, all compatible deep learning components (BERT, DistilBERT, FLAN-T5, SentenceTransformer MiniLM, PyTorch Geometric GNN, and Ollama Qwen3:8B) automatically run on the GPU. Timings for each major stage are printed at the end of the script execution:

```text
========================================
STAGE TIMINGS
Preprocessing ............ 0.12 s
Event Detection ......... 47.11 s
Embeddings .............. 11.70 s
========================================
```

### Step 2 — Build the Temporal Knowledge Graph

```bash
python temporal_graph/run_graph_pipeline.py
```

With custom settings:

```bash
python temporal_graph/run_graph_pipeline.py --window_days 14 --similarity_top_k 5 --similarity_threshold 0.7
```

Optionally train the GNN for BEFORE/AFTER link prediction:

```bash
python temporal_graph/run_graph_pipeline.py --train_gnn
```

**Output:**

```text
outputs/nx_temporal_event_graph.json   ← input for Step 3
```

### Step 3 — Run the RAG Pipeline (Ollama + qwen3)

Make sure Ollama is running first:

```bash
ollama serve
```

Then run a single query:

```bash
python run_rag_pipeline.py --query "What happened after the earthquake?"
```

### Full Pipeline at a Glance

```text
GDELT API (free, no key)
   ↓
run_full_pipeline.py          → outputs/events.jsonl
   ↓
temporal_graph/run_graph_pipeline.py  → outputs/nx_temporal_event_graph.json
   ↓
run_rag_pipeline.py + Ollama (qwen3)  → answer + ROUGE/BERTScore/F1 metrics
```

Run component checks:

```bash
python tests/test_all_modules.py
```

## Entry Points

### `main.py`

A lightweight ingestion and preprocessing runner. It fetches articles, extracts text, writes raw article records, cleans text, tokenizes sentences, and writes processed records.

Outputs:

- `data/raw/raw_articles.jsonl`
- `data/processed/processed_articles.jsonl`

### `run_full_pipeline.py`

The main end-to-end event extraction runner. It reuses `data/processed/processed_articles.jsonl` if present, unless `--force_rebuild_processed` is passed.

Outputs:

- `outputs/full_pipeline.jsonl`
- `outputs/events.jsonl`

Arguments:

| Argument | Default | Description |
|---|---:|---|
| `--max_records` | `5` | Maximum GDELT articles to request |
| `--query` | `earthquake sourcelang:English` | GDELT query string |
| `--force_rebuild_processed` | `False` | Re-run ingestion and preprocessing |

### `temporal_graph/run_graph_pipeline.py`

Builds a temporal event graph from `outputs/events.jsonl` and optionally exports it to Neo4j.

Arguments:

| Argument | Default | Description |
|---|---:|---|
| `--events_path` | `outputs/events.jsonl` | Graph input file |
| `--nx_out` | `outputs/nx_temporal_event_graph.json` | NetworkX JSON export path |
| `--window_days` | `7` | Temporal edge window |
| `--similarity_top_k` | `3` | Similar events per event |
| `--similarity_threshold` | `0.6` | Minimum cosine similarity |
| `--max_events` | `None` | Optional event cap |
| `--export_neo4j` | `False` | Persist graph to Neo4j |
| `--neo4j_uri` | `bolt://localhost:7687` | Neo4j URI |
| `--neo4j_user` | `neo4j` | Neo4j username |
| `--neo4j_password` | env `NEO4J_PASSWORD` | Neo4j password |
| `--neo4j_database` | `neo4j` | Neo4j database |
| `--neo4j_clear` | `False` | Clear graph before export |

## Output Files

| Path | Produced by | Member | Description |
|---|---|---|---|
| `data/raw/raw_articles.jsonl` | `main.py`, `run_full_pipeline.py` | 1 | Raw article records and local fallback cache |
| `data/processed/processed_articles.jsonl` | `main.py`, `run_full_pipeline.py` | 1 | Cleaned text and sentence lists |
| `outputs/full_pipeline.jsonl` | `run_full_pipeline.py` | 1 | Complete structured extraction records |
| `outputs/events.jsonl` | `run_full_pipeline.py` | 1 | Graph-ready copy of full records (Member 2 input) |
| `outputs/nx_temporal_event_graph.json` | `temporal_graph/run_graph_pipeline.py` | 2 | Serialised NetworkX temporal event graph (Member 3 input) |
| `outputs/gnn_temporal_link_predictor.pt` | `temporal_graph/run_graph_pipeline.py --train_gnn` | 2 | Saved GNN model checkpoint |
| `outputs/gnn_temporal_link_metrics.json` | `temporal_graph/run_graph_pipeline.py --train_gnn` | 2 | GNN accuracy, macro-F1, per-class metrics |
| `outputs/rag_eval_results.json` | `run_rag_pipeline.py --batch_file` | 3 | Batch RAG evaluation results (ROUGE, BERTScore, F1) |

## Full Pipeline Output Schema

Each line in `outputs/full_pipeline.jsonl` and `outputs/events.jsonl` is one JSON object.

```json
{
  "title": "Example article title",
  "url": "https://example.com/article",
  "source": "example.com",
  "language": "English",
  "published_raw": "20260414T173000Z",
  "published_iso": "2026-04-14T17:30:00Z",
  "sentences": ["Sentence one.", "Sentence two."],
  "sentiment": {
    "label": "NEGATIVE",
    "score": 0.9995
  },
  "entities": [
    {
      "text": "Ottawa",
      "label": "GPE"
    }
  ],
  "timeml_dates": [
    {
      "text": "April 14, 2026",
      "type": "DATE",
      "value": "2026-04-14T00:00:00Z"
    }
  ],
  "event_objects": [
    {
      "event_type": "Natural Disaster",
      "trigger": "earthquake",
      "locations": ["Ottawa"],
      "dates": ["April 14, 2026"],
      "organizations": ["Earthquakes Canada"],
      "persons": [],
      "geo": [
        {
          "name": "Ottawa",
          "lat": 45.42088,
          "lon": -75.69011,
          "display_name": "Ottawa, Ontario, Canada"
        }
      ],
      "summary": "An earthquake occurred in Ottawa on April 14, 2026."
    }
  ],
  "title_embedding": [0.0123, -0.0456],
  "context_embeddings": [[0.0345, 0.0789]]
}
```

## Graph Model

The graph component is the completed Member 2 task. It follows a two-layer design:

```text
Standardized events
        |
        v
NetworkX working graph
        |
        v
Neo4j persistent graph database
```

NetworkX is used first because it is lightweight, easier to debug, and convenient for development and visualization. Neo4j export is included because the research design benefits from a persistent graph database that can be queried and demonstrated during review.

```mermaid
flowchart LR
    E1((Event))
    E2((Event))
    L((Location))
    O((Organization))
    P((Person))
    T((Time))

    E1 -- HAS_LOCATION --> L
    E1 -- HAS_ORGANIZATION --> O
    E1 -- HAS_PERSON --> P
    E1 -- OCCURS_AT --> T
    E1 -- BEFORE --> E2
    E2 -- AFTER --> E1
    E1 -- SIMILAR --> E2
```

NetworkX node types:

| Node type | Properties |
|---|---|
| `Event` | `record_idx`, `event_idx`, `event_type`, `trigger`, `summary`, `time_iso` |
| `Location` | `name` |
| `Org` | `name` |
| `Person` | `name` |

Neo4j labels:

| NetworkX type | Neo4j labels |
|---|---|
| `Event` | `:Event` |
| `Location` | `:Entity:Location` |
| `Org` | `:Entity:Organization` |
| `Person` | `:Entity:Person` |
| Time nodes | `:Time` |

Relationships:

| Relationship | Meaning |
|---|---|
| `HAS_LOCATION` | Event mentions a location |
| `HAS_ORGANIZATION` | Event mentions an organization |
| `HAS_PERSON` | Event mentions a person |
| `OCCURS_AT` | Event is linked to a time node in Neo4j |
| `BEFORE` | Source event occurs before target event |
| `AFTER` | Reverse temporal relation |
| `SIMILAR` | Events are semantically similar by embedding cosine similarity |

## GNN Learning Objective

For the research topic, Hybrid SLM + Temporal Graph + LLM for Temporal News Summarization, the intended graph learning task is:

```text
BEFORE/AFTER link prediction
```

This is the best fit because temporal reasoning is central to the project. The graph represents event evolution over time, so the model should learn whether one event is likely to occur before or after another event.

Example:

```text
Cyclone formation
        ?
Heavy rain

Predicted relation:

Cyclone formation -- BEFORE --> Heavy rain
```

This task is easier to demonstrate and evaluate than causality prediction while still matching the temporal-news summarization goal.

## Build the Temporal Graph

Run the full pipeline first:

```bash
python run_full_pipeline.py
```

Build the NetworkX graph:

```bash
python temporal_graph/run_graph_pipeline.py
```

Use custom graph settings:

```bash
python temporal_graph/run_graph_pipeline.py --window_days 14 --similarity_top_k 5 --similarity_threshold 0.7
```

## Export to Neo4j

Set credentials.

Windows PowerShell:

```powershell
$env:NEO4J_URI = "bolt://localhost:7687"
$env:NEO4J_USER = "neo4j"
$env:NEO4J_PASSWORD = "your_password"
```

macOS/Linux:

```bash
export NEO4J_URI="bolt://localhost:7687"
export NEO4J_USER="neo4j"
export NEO4J_PASSWORD="your_password"
```

Export:

```bash
python temporal_graph/run_graph_pipeline.py --export_neo4j

# NetworkX + BEFORE/AFTER GNN training
python temporal_graph/run_graph_pipeline.py --train_gnn

# GNN only
python temporal_graph/gnn_temporal_link_predictor.py --events_path outputs/events.jsonl
```

Clear existing Neo4j data before export:

```bash
python temporal_graph/run_graph_pipeline.py --export_neo4j --neo4j_clear
```

## Temporal RAG Summarisation (Member 3)

### Prerequisites

Install the RAG and evaluation dependencies:

```bash
pip install ollama rouge-score bert-score
```

Install and start Ollama, then pull the default model:

```bash
# Install Ollama from https://ollama.com then:
ollama pull qwen3
ollama serve
```

Copy the provided `.env.example` to `.env` (loaded automatically at runtime):

```bash
cp .env.example .env
```

The `.env` file controls which Ollama server and model are used:

```env
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen3
```

To override without editing `.env`, set environment variables in your terminal session.

Windows PowerShell:

```powershell
$env:OLLAMA_HOST  = "http://localhost:11434"
$env:OLLAMA_MODEL = "qwen3"
```

macOS/Linux:

```bash
export OLLAMA_HOST=http://localhost:11434
export OLLAMA_MODEL=qwen3
```

Build both upstream outputs first (Steps 1 and 2 above).

### Single query

```bash
python run_rag_pipeline.py --query "What happened after the earthquake?"
```

### Single query with evaluation

```bash
python run_rag_pipeline.py \
  --query "What happened after the earthquake?" \
  --reference "A tsunami warning was issued following the quake." \
  --triggers "earthquake,tsunami" \
  --skip_bertscore
```

### Verbose mode (inspect the full prompt sent to the LLM)

```bash
python run_rag_pipeline.py --query "What caused the flood?" --verbose
```

### Batch evaluation

Create a JSON file (e.g. `eval_queries.json`):

```json
[
  {
    "query": "What events followed the earthquake in Japan?",
    "reference": "A tsunami warning was issued after the quake.",
    "triggers": ["earthquake", "tsunami"]
  },
  {
    "query": "Where did the cyclone make landfall?"
  }
]
```

Run batch evaluation:

```bash
python run_rag_pipeline.py \
  --batch_file eval_queries.json \
  --batch_out  outputs/rag_eval_results.json
```

### Retrieval and model settings

| Argument | Default | Description |
|---|---|---|
| `--query` / `-q` | — | Natural-language question |
| `--graph_path` | `outputs/nx_temporal_event_graph.json` | Path to NetworkX graph JSON |
| `--top_k` | `5` | Number of seed Event nodes (vector search) |
| `--hop_depth` | `2` | BFS expansion depth from seeds |
| `--max_events` | `20` | Maximum events injected into the prompt |
| `--ollama_model` | `qwen3` | Ollama model tag (any model pulled via `ollama pull`) |
| `--temperature` | `0.3` | LLM sampling temperature |
| `--max_tokens` | `1024` | Maximum output tokens |
| `--reference` | — | Human reference text for evaluation |
| `--triggers` | — | Comma-separated event trigger words for event-F1 |
| `--skip_bertscore` | `False` | Skip BERTScore (faster, no model download) |
| `--batch_file` / `-b` | — | JSON file for batch mode |
| `--batch_out` | `outputs/rag_eval_results.json` | Batch results output path |
| `--verbose` / `-v` | `False` | Print the full LLM prompt |

## Verification

### Member 1 + 2 component checks

```bash
python tests/test_all_modules.py
```

The verification suite checks:

- Text cleaner.
- Sentence tokenizer.
- Timestamp normalizer.
- DistilBERT sentiment analyzer.
- spaCy NER extractor.
- Event keyword detector.
- TimeML/TIMEX3 temporal extractor.
- Event-entity relation builder.
- FLAN-T5 Small summarizer.
- Sentence-transformers embedder.
- OSM Nominatim geocoder.
- GDELT downloader with local fallback.

Model-based tests require installed dependencies and either internet access for first-time downloads or already cached model files.

### Member 3 smoke-tests

Each Member 3 module contains a `__main__` block for quick standalone verification:

```bash
# Retriever — loads graph, runs a sample search
python -m llm_rag.retriever

# Prompt builder — prints a sample formatted prompt
python -m llm_rag.prompts

# Ollama client — sends a single test prompt (requires `ollama serve` + model pulled)
python -m llm_rag.llm_client

# Summarizer — runs the full pipeline end-to-end
python -m llm_rag.summarizer

# Evaluator — runs all metrics with synthetic examples (no API key needed)
python -m evaluation.metrics
```

### GNN temporal link prediction

The GNN learns directed temporal relations between event nodes:

| Class | Meaning |
|---|---|
| `BEFORE` | Source event happens before target event |
| `AFTER` | Source event happens after target event |
| `NO_REL` | No temporal link is observed for the pair |

The trainer uses event context embeddings from the SLM pipeline, normalized event time, event type, trigger features, and graph neighborhood aggregation over non-temporal context edges. `BEFORE` / `AFTER` edges are kept as prediction labels and are excluded from message passing to avoid label leakage.

Outputs:

| File | Purpose |
|---|---|
| `outputs/gnn_temporal_link_predictor.pt` | Saved PyTorch model checkpoint |
| `outputs/gnn_temporal_link_metrics.json` | Accuracy, macro-F1, and per-class precision/recall/F1 |

## Cache and Fallback Behavior

`fetch_gdelt_news()` first calls GDELT. If GDELT is rate-limited, unreachable, or returns an error, it attempts to load cached records from:

```text
data/raw/raw_articles.jsonl
```

The cache is converted into the same article shape expected by the pipeline.

## Notes and Limitations

- Event detection is rule-based. It is predictable and easy to extend, but it does not detect implicit events.
- `RelationExtractor` currently attaches all cleaned article-level entities to each detected event in that article.
- `TimeMLExtractor` is a Python-native TIMEX3-style approximation, not a full HeidelTime replacement.
- Geocoding uses Nominatim and sleeps one second for each uncached location to respect public API limits.
- First run can be slow because transformer, sentence-transformers, spaCy, and NLTK assets may download.
- The pipeline is CPU-compatible. GPU acceleration depends on the installed PyTorch/runtime environment.
- No OpenAI key or paid API is required.

## Suggested Extensions

- Add more event categories and trigger keywords in `extraction/event_detector.py`.
- Add sentence-level or dependency-aware event argument extraction.
- Add persistent on-disk geocoding cache.
- Add graph visualization notebooks or a Streamlit dashboard.
- Add mocked unit tests for faster CI.
- Add a config file for model choices, GDELT query presets, and graph thresholds.
- Swap the Ollama model by changing `OLLAMA_MODEL` in `.env` (e.g. `llama3`, `mistral`, `phi3`).
- Add a FAISS index over event embeddings for faster retrieval on very large event sets.
- Extend `RAGEvaluator` to support human-in-the-loop annotation files.

## Research Context

Briefly-LLM is the complete three-member implementation of a hybrid LLM-based news summarisation workflow. Member 1 provides structured event extraction, Member 2 provides temporal graph reasoning, and Member 3 closes the loop with Retrieval-Augmented Generation: a user query is embedded, semantically matched to graph events, expanded through temporal edges, and answered by a local Ollama LLM (`qwen3` by default) for a grounded, chronologically-ordered summary. The pipeline is **entirely local and offline** — it uses GDELT (free, no key), local transformer models, and a local Ollama LLM. No paid APIs or cloud services are required. Summaries are evaluated quantitatively via ROUGE, BERTScore, and event-extraction metrics.
