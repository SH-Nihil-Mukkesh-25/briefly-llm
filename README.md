# briefly-llm · Data Pipeline & SLM Event Extraction

> **Research Paper Component — Member 1**
> Build the complete preprocessing and event extraction pipeline for a Hybrid LLM-Based News Summarisation system.

---

## Overview

`briefly-llm` is a research pipeline that ingests live news from the **GDELT v2 API**, preprocesses and cleans article text, performs deep NLP analysis using **Small Language Models (SLMs)**, and extracts structured event objects enriched with geo-coordinates and semantic embeddings.

The system is designed to be modular, CPU-friendly, and reproducible — all models run locally with no external API keys required.

---

## Architecture

```
GDELT API
    │
    ▼
┌─────────────────────┐
│  1. Data Collection  │  gdelt_downloader.py  ←→  Local Cache Fallback
│     Article Scraper  │  article_extractor.py
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  2. Preprocessing    │  cleaner.py           (URL / whitespace stripping)
│                      │  tokenizer.py          (NLTK sentence splitting)
│                      │  timestamp_normalizer  (ISO 8601 normalisation)
│                      │  sentiment_analyzer    (DistilBERT SST-2)
└────────┬────────────┘
         │
         ▼
┌─────────────────────────┐
│  3. SLM Event Extraction │
│                          │  ner.py              (spaCy en_core_web_sm NER)
│                          │  event_detector.py   (keyword trigger detection)
│                          │  timeml_extractor.py (TIMEX3 temporal parsing)
│                          │  relation_extractor  (event-entity binding)
│                          │  flan_summarizer.py  (FLAN-T5 Small summary)
└────────┬────────────────┘
         │
         ▼
┌─────────────────────┐
│  4. Enrichment       │  geo_enricher.py      (OSM Nominatim lat/lon)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  5. Embeddings       │  embedder.py          (MiniLM / DistilBERT /
│                      │                         TinyBERT / MobileBERT)
└────────┬────────────┘
         │
         ▼
  outputs/full_pipeline.jsonl
```

---

## Project Structure

```
briefly-llm/
├── ingestion/
│   ├── gdelt_downloader.py       # GDELT v2 API fetch + exponential-backoff retry + local cache
│   ├── article_extractor.py      # trafilatura-based article body extraction
│   └── geo_enricher.py           # OSM Nominatim geocoding → lat/lon/country
│
├── preprocessing/
│   ├── cleaner.py                # URL stripping, whitespace normalisation
│   ├── tokenizer.py              # NLTK sentence tokeniser (punkt)
│   ├── timestamp_normalizer.py   # GDELT seendate + arbitrary strings → ISO 8601
│   └── sentiment_analyzer.py     # DistilBERT SST-2 sentiment (POSITIVE/NEGATIVE)
│
├── extraction/
│   ├── ner.py                    # spaCy en_core_web_sm Named Entity Recognition
│   ├── event_detector.py         # Keyword trigger detection (Disaster/Conflict/Politics)
│   ├── timeml_extractor.py       # TIMEX3-style temporal extraction (DATE/TIME/DURATION)
│   ├── temporal_extractor.py     # spaCy DATE entity extractor (basic)
│   ├── relation_extractor.py     # Event-entity binding with EntityFilter deduplication
│   └── flan_summarizer.py        # FLAN-T5 Small one-sentence event summarisation
│
├── embeddings/
│   └── embedder.py               # Multi-backend: MiniLM (384-d) · DistilBERT (768-d)
│                                 #               TinyBERT (312-d) · MobileBERT (512-d)
│
├── utils/
│   └── entity_filter.py          # BAD_DATES filtering, deduplication, @ handle removal
│
├── tests/
│   └── test_all_modules.py       # 12-component automated verification suite
│
├── data/
│   └── raw/raw_articles.jsonl    # Local article cache (GDELT fallback)
│
├── outputs/
│   └── full_pipeline.jsonl       # End-to-end structured output (per article)
│
├── main.py                       # Basic pipeline runner
├── run_full_pipeline.py          # Unified 9-stage end-to-end runner
├── requirements.txt
└── README.md
```

---

## Models Used

| Component | Model | Size | Task |
|---|---|---|---|
| Sentiment Analysis | `distilbert-base-uncased-finetuned-sst-2-english` | ~67M | Positive/Negative classification |
| Event Summarisation | `google/flan-t5-small` | ~80M | Abstractive one-sentence summary |
| Default Embeddings | `all-MiniLM-L6-v2` | ~22M | 384-dim sentence embeddings |
| Alt. Embeddings | `distilbert-base-uncased` | ~67M | 768-dim mean-pooled embeddings |
| Alt. Embeddings | `huawei-noah/TinyBERT_General_4L_312D` | ~14M | 312-dim compact embeddings |
| Alt. Embeddings | `google/mobilebert-uncased` | ~25M | 512-dim mobile-optimised embeddings |
| NER | `en_core_web_sm` (spaCy) | ~12MB | Named entity recognition |
| Temporal Parsing | TIMEX3-style regex + spaCy DATE/TIME | — | Date/Time/Duration extraction |
| Geocoding | OSM Nominatim via geopy | — | Location → lat/lon (free, no API key) |
| Article Scraping | trafilatura | — | Web article body extraction |

---

## Installation

### 1. Create and activate virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download spaCy model

```bash
python -m spacy download en_core_web_sm
```

---

## Running the Pipeline

### Full End-to-End Pipeline

Fetches news, processes all stages, and writes structured output to `outputs/full_pipeline.jsonl` (and a graph-ready alias `outputs/events.jsonl`):

```bash
python run_full_pipeline.py
```

### Basic Pipeline

```bash
python main.py
```

### Automated Component Verification (12 Tests)

Verifies every module loads correctly and produces expected outputs:

```bash
python tests/test_all_modules.py
```

Expected output:

```
============================================================
      Briefly-LLM: Pipeline Component Verification Suite
============================================================
Testing Text Cleaner................................. [PASS]
Testing Sentence Tokenizer........................... [PASS]
Testing Timestamp Normalizer......................... [PASS]
Testing DistilBERT Sentiment......................... [PASS]
Testing spaCy Named Entity Recognition............... [PASS]
Testing Event Keyword Detector....................... [PASS]
Testing TimeML / TIMEX3 Temporal Extractor........... [PASS]
Testing Event-Entity Relation Builder................ [PASS]
Testing FLAN-T5 Small Event Summarizer............... [PASS]
Testing Sentence-Transformers Embedder............... [PASS]
Testing OSM Nominatim Geocode Enricher............... [PASS]
Testing GDELT API Downloader (w/ local fallback)..... [PASS]
============================================================
ALL 12 TESTS PASSED! Your data pipeline & SLM extraction modules are fully functional.
```

---

## Output Format

Each record in `outputs/full_pipeline.jsonl` (and `outputs/events.jsonl`) has the following schema:

```json
{
  "title": "...",
  "url": "...",
  "source": "express.co.uk",
  "language": "English",
  "published_raw": "20260414T173000Z",
  "published_iso": "2026-04-14T17:30:00Z",
  "sentences": ["...", "..."],
  "sentiment": { "label": "NEGATIVE", "score": 0.9995 },
  "entities": [{ "text": "Ottawa", "label": "GPE" }, "..."],
  "timeml_dates": [
    { "text": "April 14, 2026", "type": "DATE", "value": "2026-04-14T00:00:00Z" },
    { "text": "years-long", "type": "DURATION", "value": "years-long" }
  ],
  "event_objects": [
    {
      "event_type": "Natural Disaster",
      "trigger": "earthquake",
      "locations": ["Ottawa", "Canada", "Ontario", "Quebec"],
      "dates": ["April 14, 2026"],
      "organizations": ["Earthquakes Canada"],
      "persons": ["Bill McCleary"],
      "geo": [
        { "name": "Ottawa", "lat": 45.42088, "lon": -75.69011, "display_name": "Ottawa, Ontario, Canada" }
      ],
      "summary": "An earthquake struck Ottawa, Canada on April 14, 2026."
    }
  ],
  "title_embedding": [0.049, -0.045, "..."],
  "context_embeddings": [[0.028, 0.007, "..."]]
}
```

---

## Temporal Graph (NetworkX + Neo4j)

After `run_full_pipeline.py` produces `outputs/events.jsonl`, build the temporal graph:

```bash
# NetworkX only (working graph + JSON export)
python temporal_graph/run_graph_pipeline.py

# NetworkX + Neo4j persistence
set NEO4J_PASSWORD=your_password
python temporal_graph/run_graph_pipeline.py --export_neo4j

# NetworkX + BEFORE/AFTER GNN training
python temporal_graph/run_graph_pipeline.py --train_gnn

# GNN only
python temporal_graph/gnn_temporal_link_predictor.py --events_path outputs/events.jsonl
```

**Graph schema**

| Node labels | Edge types |
|---|---|
| `:Event`, `:Entity:Location`, `:Entity:Organization`, `:Entity:Person`, `:Time` | `HAS_LOCATION`, `HAS_ORGANIZATION`, `HAS_PERSON`, `BEFORE`, `AFTER`, `SIMILAR`, `OCCURS_AT` |

NetworkX JSON is written to `outputs/nx_temporal_event_graph.json`.

**GNN temporal link prediction**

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

---

## Notes

- **GDELT rate-limiting**: The downloader automatically retries with exponential backoff (up to 5 attempts). If all attempts fail, it falls back to the local cache at `data/raw/raw_articles.jsonl`.
- **All models run locally** — no OpenAI or other cloud API keys needed.
- **HeidelTime** (Java-based) is replaced by a Python-native TIMEX3-compatible extractor that mirrors its output format.
- **CPU-only inference** — all models are tested on CPU. GPU acceleration is automatically used if CUDA is available.
