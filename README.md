# Briefly-LLM: Temporal GraphRAG & GNN-Based News Summarization Pipeline

Briefly-LLM is a research-grade, end-to-end framework for **Temporal News Event Extraction, Graph Neural Network (GNN) Temporal Reasoning, and Graph-Augmented LLM Summarization**.

It ingests raw news streams from GDELT or local Parquet/JSONL datasets, performs NLP extraction using Small Language Models (SLMs), constructs a multi-relational Temporal Event Graph in NetworkX and Neo4j, trains PyTorch Graph Neural Networks for temporal reasoning, and generates grounded, evidence-backed summaries via local LLMs (Ollama) or high-speed cloud LLMs (Groq).

---

## 🏗️ System Architecture & Workflow Pipeline

The pipeline processes news articles through 10 distinct sequential stages:

```mermaid
flowchart TD
    %% 1. Ingestion
    subgraph S1["1. Data Collection & Ingestion"]
        GDELT["GDELT v2 API"] --> Ingest["Ingestion Providers"]
        Parquet["Local Parquet / JSONL"] --> Ingest
    end

    %% 2. Preprocessing
    subgraph S2["2. Preprocessing & Cleaning"]
        Ingest --> Clean["Text Cleaning & Whitespace Normalization"]
        Clean --> Sent["Sentence Tokenization (NLTK)"]
        Clean --> TimeNorm["Timestamp Normalization (ISO 8601)"]
        Clean --> SentVal["Sentiment Analysis (VADER / Tone)"]
    end

    %% 3. Embeddings
    subgraph S3["3. Dense Representation"]
        Clean --> BERT["BERT / Sentence-Transformers (MiniLM)"]
        BERT --> Vectors["Dense Context Vectors (384-d)"]
    end

    %% 4. SLM Detection
    subgraph S4["4. SLM-Based Event Detection"]
        Sent --> NER["spaCy NER (Person, Org, Loc, Date)"]
        Sent --> Triggers["Event Trigger Detection (Disaster, Conflict, Politics)"]
        Sent --> TimeML["TimeML TIMEX3 Parser (DATE, TIME, DURATION)"]
        NER & Triggers & TimeML --> RelExt["Relation Extractor"]
        RelExt --> FLAN["FLAN-T5 Small (SLM Summarization)"]
    end

    %% 5 & 6. Graph & GNN
    subgraph S56["5 & 6. Temporal Graph & GNN Reasoning"]
        Vectors & FLAN --> GraphBuild["Temporal Event Graph Builder"]
        GraphBuild --> NXGraph["NetworkX MultiDiGraph (BEFORE/AFTER/SIMILAR)"]
        NXGraph --> Neo4j["Neo4j Cypher Database Export"]
        NXGraph --> TGNN["PyTorch Temporal GNN (GraphSAGE Link Predictor)"]
    end

    %% 7 & 8. RAG & Summarization
    subgraph S78["7 & 8. LLM Contextual Understanding & Summarization"]
        UserQ["User Query"] --> Retriever["Temporal Graph Retriever (Vector Seed + BFS)"]
        NXGraph --> Retriever
        Retriever --> Dedup["Event Deduplicator"]
        Dedup --> Ranker["Multi-Signal Event Ranker"]
        Ranker --> Prompt["Temporal Prompt Builder"]
        Prompt --> LLM["LLM Engine (Ollama: Qwen3/Llama3 | Groq: Llama-3.3-70B)"]
    end

    %% 9 & 10. Output & Eval
    subgraph S910["9 & 10. Output Generation & Evaluation"]
        LLM --> UI["Streamlit Dashboard / Real-Time Monitoring"]
        UI --> Timelines["Interactive Timeline & PyVis Graph"]
        LLM --> Eval["Evaluation Metrics (ROUGE, BERTScore, Token F1, Event F1, GNN F1)"]
    end
```

---

## 🗺️ Pipeline Stage to File Mapping

The table below maps each specified conceptual stage of the framework directly to its implementing code files, classes, and primary functions in the repository:

| Stage # | Conceptual Stage | Repository File | Key Class / Function | Primary Responsibilities |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Data Collection & Ingestion** | [`ingestion/providers.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/providers.py)<br>[`ingestion/gdelt_downloader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/gdelt_downloader.py)<br>[`ingestion/local_dataset_loader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/local_dataset_loader.py)<br>[`ingestion/article_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/article_extractor.py)<br>[`ingestion/geo_enricher.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/geo_enricher.py) | `GDELTIngestionProvider`<br>`LocalDatasetProvider`<br>`fetch_gdelt_news`<br>`extract_article`<br>`GeoEnricher` | Fetches global GDELT v2 news events & local datasets (Parquet/JSONL). Extracts titles, publication timestamps (`seendate`), source URLs, domain metadata, full body text via `trafilatura`, and OpenStreetMap geographic coordinates. |
| **2** | **Preprocessing** | [`preprocessing/cleaner.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/cleaner.py)<br>[`preprocessing/tokenizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/tokenizer.py)<br>[`preprocessing/timestamp_normalizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/timestamp_normalizer.py)<br>[`preprocessing/sentiment_analyzer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/sentiment_analyzer.py) | `TextCleaner.clean_text`<br>`SentenceTokenizer.split_sentences`<br>`TimestampNormalizer.normalize`<br>`SentimentAnalyzer.analyze_batch` | Cleans raw HTML/noise, tokenizes text into sentence arrays using NLTK, normalizes ambiguous date strings into ISO 8601 format, and scores sentiment polarity/tone. |
| **3** | **BERT Embedding** | [`embeddings/embedder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/embeddings/embedder.py) | `EventEmbedder.encode_batch`<br>`EventEmbedder.encode_event_contexts` | Encodes article titles, sentence blocks, and event context tuples into 384-dimensional dense contextual vectors using HuggingFace sentence-transformers (`all-MiniLM-L6-v2` / BERT-family encoders) with PyTorch GPU acceleration. |
| **4** | **SLM-Based Temporal Event Detection** | [`extraction/ner.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/ner.py)<br>[`extraction/event_detector.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/event_detector.py)<br>[`extraction/timeml_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/timeml_extractor.py)<br>[`extraction/relation_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/relation_extractor.py)<br>[`extraction/flan_summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/flan_summarizer.py) | `NERExtractor.extract_entities`<br>`EventDetector.detect_events`<br>`TimeMLExtractor.extract`<br>`RelationExtractor.build_event_objects`<br>`FlanSummarizer.summarize_event_batch` | Uses Small Language Models (SLMs) and NLP toolkits for lightweight extraction:<br>• **NER**: Named entities (`Person`, `Org`, `Location`, `Date`) via spaCy.<br>• **Triggers**: Keyword event trigger detection (Disasters, Conflict, Politics).<br>• **TimeML**: TIMEX3 temporal expression parsing (`DATE`, `TIME`, `DURATION`).<br>• **SLM Summarization**: `google/flan-t5-small` for single-sentence atomic event summaries. |
| **5** | **Temporal Event Graph Construction** | [`temporal_graph/temporal_event_graph_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/temporal_event_graph_builder.py)<br>[`temporal_graph/neo4j_exporter.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/neo4j_exporter.py)<br>[`temporal_graph/run_graph_pipeline.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/run_graph_pipeline.py) | `build_temporal_event_graph`<br>`export_nx_to_json`<br>`Neo4jExporter.export` | Assembles extracted events into a temporal MultiDiGraph.<br>• **Nodes**: `Event`, `Location`, `Org`, `Person`.<br>• **Edges**: `BEFORE`, `AFTER` (sliding time-window relations), `SIMILAR` (cosine similarity top-K), and `HAS_LOCATION`/`HAS_ORG`/`HAS_PERSON`. Exports to NetworkX JSON and Neo4j Cypher graph databases. |
| **6** | **GNN-Based Temporal Reasoning** | [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py) | `TemporalLinkGNN`<br>`GraphSAGELayer`<br>`train_temporal_link_predictor` | Implements a PyTorch Graph Neural Network (GNN/TGNN) for dynamic temporal link prediction (`BEFORE`, `AFTER`, `NO_REL`).<br>• Message passing using GraphSAGE layers.<br>• Concatenated node embeddings: dense MiniLM vectors + normalized timestamps + hash buckets for triggers.<br>• Evaluates macro-F1, precision, and recall on temporal edge predictions. |
| **7** | **LLM-Based Contextual Understanding & RAG** | [`llm_rag/retriever.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/retriever.py)<br>[`llm_rag/deduplicator.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/deduplicator.py)<br>[`llm_rag/ranker.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/ranker.py)<br>[`llm_rag/prompts.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/prompts.py)<br>[`llm_rag/llm_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/llm_client.py)<br>[`llm_rag/groq_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/groq_client.py) | `TemporalGraphRetriever.search`<br>`EventDeduplicator.deduplicate`<br>`EventRanker.rank`<br>`build_temporal_prompt`<br>`OllamaClient.generate`<br>`GroqClient.generate` | Deep contextual reasoning & temporal question answering:<br>• **Retriever**: Vector seed selection + BFS graph expansion along temporal/semantic edges.<br>• **RAG Engine**: Merges near-duplicate events, ranks by temporal proximity and semantic score, builds chronologically ordered temporal prompts.<br>• **LLM Providers**: Local Ollama (`qwen3`, `llama3`) or cloud Groq (`llama-3.3-70b-versatile`, `mixtral-8x7b`). |
| **8** | **Summarization Module** | [`extraction/flan_summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/flan_summarizer.py)<br>[`llm_rag/summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/summarizer.py) | `FlanSummarizer`<br>`TemporalSummarizer.summarize` | Hybrid summarization architecture:<br>• **SLM Component**: Extracts key event triggers, entity attributes, and atomic single-sentence summaries.<br>• **LLM Component**: Generates coherent, abstractive, time-aware multi-event summaries grounded in the retrieved graph. |
| **9** | **Output Generation** | [`streamlit_app.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/streamlit_app.py)<br>[`ui/chat.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/chat.py)<br>[`ui/graph_view.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/graph_view.py)<br>[`ui/timeline_view.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/timeline_view.py)<br>[`ui/retrieval_panel.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/retrieval_panel.py)<br>[`components/graph_renderer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/components/graph_renderer.py) | `render_chat_tab`<br>`render_graph_view`<br>`render_timeline_tab`<br>`render_retrieval_panel`<br>`render_interactive_pyvis` | Real-time monitoring GUI and interactive web interface:<br>• **Temporal Summaries**: Interactive chat interface.<br>• **Graph Visualizations**: 2D PyVis network graphs with node filtering.<br>• **Timeline View**: Chronological sequence of event evolution.<br>• **Retrieval Explanations**: Grounding evidence, deduplication logs, and source article lineage. |
| **10** | **Evaluation Metrics** | [`evaluation/metrics.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/evaluation/metrics.py)<br>[`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py) | `RAGEvaluator.evaluate`<br>`compute_rouge`<br>`compute_bertscore`<br>`compute_event_extraction_f1`<br>`_classification_metrics` | Full evaluation suite:<br>• **Summarization**: ROUGE-1, ROUGE-2, ROUGE-L (`rouge-score`) and BERTScore (`bert-score`).<br>• **Event Extraction**: Token F1 & domain trigger recall F1.<br>• **Graph / GNN**: Node/edge link prediction accuracy, precision, recall, and macro-F1.<br>• **System**: Retrieval and generation latency profiling in seconds. |

---

## 🔍 Detailed Component Deep-Dive

### 1. Data Collection & Ingestion
- **Dataset Source**: Global Database of Events, Language and Tone (GDELT v2 API) & Local Datasets (CC-News Parquet / JSONL).
- **Features Captured**:
  - `Event Timestamp`: `seendate` / published ISO timestamps.
  - `Actor & Entity Info`: Entities involved (Persons, Organizations, Locations).
  - `Event Category`: Trigger classifications (Disaster, Conflict, Politics).
  - `Location & Geo`: OpenStreetMap geocoded bounding boxes and lat/lon coordinates.
  - `Source URL & Metadata`: Domain, original URL, language tag, and full extracted article text.
- **Files**: [`ingestion/providers.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/providers.py), [`ingestion/gdelt_downloader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/gdelt_downloader.py), [`ingestion/local_dataset_loader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/local_dataset_loader.py), [`ingestion/article_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/article_extractor.py), [`ingestion/geo_enricher.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/geo_enricher.py).

### 2. Preprocessing
- **Pipeline Operations**:
  - HTML tag stripping and whitespace normalization (`TextCleaner`).
  - Sentence splitting using `nltk.sent_tokenize` (`SentenceTokenizer`).
  - Robust multi-format timestamp normalization to standard ISO 8601 UTC strings (`TimestampNormalizer`).
  - Multi-article batch sentiment analysis scoring polarity, subjectivity, and tone (`SentimentAnalyzer`).
- **Files**: [`preprocessing/cleaner.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/cleaner.py), [`preprocessing/tokenizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/tokenizer.py), [`preprocessing/timestamp_normalizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/timestamp_normalizer.py), [`preprocessing/sentiment_analyzer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/sentiment_analyzer.py).

### 3. BERT Vector Embedding
- **Embedding Architecture**:
  - Uses `sentence-transformers` (`all-MiniLM-L6-v2`) based on BERT architecture to output 384-dimensional dense vector embeddings.
  - Encodes article titles, raw sentences, and structured event context objects.
  - Supports PyTorch CUDA automatic mixed-precision (`autocast("cuda")`) for fast batch GPU encoding.
- **Files**: [`embeddings/embedder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/embeddings/embedder.py).

### 4. SLM-Based Temporal Event Detection
- **Techniques & Models**:
  - **Named Entity Recognition (NER)**: spaCy `en_core_web_sm` model extracting `PERSON`, `ORG`, `GPE`, `LOC`, `DATE`, `EVENT` entities.
  - **Event Trigger Detection**: Regex-bound domain keyword matchers.
  - **Temporal Expression Extraction**: TimeML / TIMEX3 parser categorizing dates, times, and durations (`TimeMLExtractor`).
  - **Atomic SLM Summarization**: Uses `google/flan-t5-small` (Seq2Seq SLM) to summarize each extracted event tuple into a crisp single sentence.
- **Files**: [`extraction/ner.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/ner.py), [`extraction/event_detector.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/event_detector.py), [`extraction/timeml_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/timeml_extractor.py), [`extraction/temporal_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/temporal_extractor.py), [`extraction/relation_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/relation_extractor.py), [`extraction/flan_summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/flan_summarizer.py).

### 5. Temporal Event Graph Construction
- **Graph Schema**:
  - **Nodes**: `Event` (carrying dense embeddings, trigger, FLAN summary, source URL, ISO timestamp), `Location`, `Org`, `Person`.
  - **Edges**: `BEFORE` / `AFTER` (directed temporal time-window links), `SIMILAR` (cosine vector similarity ≥ threshold), `HAS_LOCATION`, `HAS_ORG`, `HAS_PERSON`.
  - **Storage**: Exported to JSON (`outputs/nx_temporal_event_graph.json`) for NetworkX and Neo4j Cypher graph database scripts.
- **Files**: [`temporal_graph/temporal_event_graph_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/temporal_event_graph_builder.py), [`temporal_graph/neo4j_exporter.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/neo4j_exporter.py), [`temporal_graph/run_graph_pipeline.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/run_graph_pipeline.py).

### 6. GNN-Based Temporal Reasoning
- **Model Architecture**:
  - PyTorch `TemporalLinkGNN` with GraphSAGE message passing layers.
  - Formulates temporal link prediction as a 3-class classification problem (`NO_REL`, `BEFORE`, `AFTER`).
  - Feature Vector: Concatenates MiniLM dense vector + normalized relative timestamp + hash bucket encodings of event triggers/types.
  - Mathematical Node Update:
    $$h_v^{(k+1)} = \sigma \left( W \cdot \left[ h_v^{(k)} \,||\, \text{AGG}(\{h_u^{(k)}, \forall u \in \mathcal{N}(v)\}) \right] \right)$$
- **Files**: [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py).

### 7. LLM-Based Contextual Understanding (GraphRAG)
- **RAG Engine & Prompting**:
  - **Retriever**: Hybrid vector seed lookup + BFS graph expansion along temporal/semantic relations (`TemporalGraphRetriever`). Parses temporal query intent (e.g. "What happened after X?").
  - **Deduplicator & Ranker**: Merges near-duplicate events based on trigger/semantic similarity and ranks by temporal proximity and graph connectivity (`EventDeduplicator`, `EventRanker`).
  - **Prompt Engineering**: Builds strict, evidence-grounded temporal prompts enforcing chronological order (`llm_rag/prompts.py`).
  - **LLM Integrations**: Local Ollama (`qwen3`, `llama3`) and Cloud Groq (`llama-3.3-70b-versatile`, `mixtral-8x7b`).
- **Files**: [`llm_rag/retriever.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/retriever.py), [`llm_rag/deduplicator.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/deduplicator.py), [`llm_rag/ranker.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/ranker.py), [`llm_rag/prompts.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/prompts.py), [`llm_rag/base_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/base_client.py), [`llm_rag/llm_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/llm_client.py), [`llm_rag/groq_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/groq_client.py), [`llm_rag/summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/summarizer.py).

### 8. Summarization Module
- **Division of Responsibilities**:
  - **SLM**: Low-latency event extraction, named entity resolution, sentence filtering, and single-event atomic summarization (`flan_summarizer.py`).
  - **LLM**: Global context understanding, abstractive multi-event summarization, and coherent natural language generation (`summarizer.py`).
- **Files**: [`extraction/flan_summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/flan_summarizer.py), [`llm_rag/summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/summarizer.py).

### 9. Output Generation & UI
- **User Interface Capabilities**:
  - Interactive Streamlit Web GUI.
  - Chat tab for conversational temporal QA.
  - Interactive 2D NetworkX/PyVis Graph explorer.
  - Chronological Event Evolution Timeline.
  - Retrieval explanation panel detailing deduplication steps, node ranks, and source citations.
  - Dataset management tab with real-time log streaming.
- **Files**: [`streamlit_app.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/streamlit_app.py), [`ui/chat.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/chat.py), [`ui/graph_view.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/graph_view.py), [`ui/timeline_view.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/timeline_view.py), [`ui/retrieval_panel.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/retrieval_panel.py), [`ui/dataset_uploader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/dataset_uploader.py), [`components/graph_renderer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/components/graph_renderer.py).

### 10. Evaluation Metrics
- **Supported Metrics**:
  - **Summarization**: ROUGE-1, ROUGE-2, ROUGE-L (`rouge-score`) and BERTScore Precision/Recall/F1 (`bert-score`).
  - **Event Extraction**: Bag-of-words token F1 and domain trigger recall F1.
  - **Graph/GNN**: Node/edge link prediction accuracy, precision, recall, and macro-F1.
  - **System Metrics**: Profiling of retrieval latency, generation latency, and overall throughput.
- **Files**: [`evaluation/metrics.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/evaluation/metrics.py), [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py).

---

## 🛠️ Required Python Libraries & Dependencies

| Category | Library | Primary Task / Usage in Briefly-LLM |
| :--- | :--- | :--- |
| **NLP & SLM** | `spacy` | Named Entity Recognition (`en_core_web_sm` model) |
| **NLP & SLM** | `transformers` | HuggingFace models for `google/flan-t5-small` |
| **NLP & SLM** | `nltk` | Sentence splitting (`nltk.sent_tokenize`) |
| **Embeddings** | `sentence-transformers` | Contextual vector embeddings (`all-MiniLM-L6-v2`) |
| **Embeddings & Deep Learning** | `torch` | PyTorch for GNN GraphSAGE model & CUDA acceleration |
| **Graph Construction** | `networkx` | In-memory Temporal Event MultiDiGraph builder |
| **Graph Database** | `neo4j` | Cypher query export for graph databases |
| **Graph Visualization** | `pyvis` | Interactive HTML/JS graph renderers |
| **Machine Learning** | `scikit-learn` | Cosine similarity matrices & metric computation |
| **Dataset Ingestion** | `trafilatura` | Web scraping article text from raw GDELT news URLs |
| **Dataset Ingestion** | `pandas` / `pyarrow` | Parquet / JSONL offline dataset processing |
| **Evaluation** | `rouge-score` | ROUGE-1, ROUGE-2, ROUGE-L score computation |
| **Evaluation** | `bert-score` | BERTScore semantic similarity metrics |
| **LLM Inference** | `ollama` | Local LLM inference engine |
| **LLM Inference** | `groq` | Cloud LLM inference API |
| **Web UI** | `streamlit` | Modern Web interface and real-time dashboard |

---

## 🚀 Quick Start & Execution

### 1. Environment Setup
```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download spaCy English model
python -m spacy download en_core_web_sm
```

### 2. Run the Offline Pipeline (Ingestion → SLM Extraction → Graph Building → GNN Training)
```bash
# Run full NLP extraction & generate outputs/events.jsonl (using local Parquet/JSONL dataset)
python run_full_pipeline.py --local_dataset dataset/cc_news.parquet --max_records 20

# Construct the NetworkX temporal event graph
python temporal_graph/run_graph_pipeline.py --export_neo4j

# Train the PyTorch Temporal GNN link predictor
python temporal_graph/gnn_temporal_link_predictor.py --epochs 100
```

### 3. Start the LLM Provider
```bash
# Ensure Ollama is running locally and pull the target model:
ollama serve
ollama pull qwen3:8b
```

### 4. Launch the Streamlit Web Application
```bash
streamlit run streamlit_app.py
```

---

## 📊 Running System Evaluation

You can run automated evaluation benchmarks (ROUGE, BERTScore, Token F1, Event Trigger F1) using `evaluation/metrics.py`:

```bash
python evaluation/metrics.py
```

Output sample:
```json
{
  "rouge": {
    "rouge1": {"precision": 0.65, "recall": 0.60, "f": 0.624},
    "rouge2": {"precision": 0.42, "recall": 0.38, "f": 0.398},
    "rougeL": {"precision": 0.60, "recall": 0.55, "f": 0.574}
  },
  "token_f1": {"precision": 0.72, "recall": 0.68, "f1": 0.70},
  "event_f1": {
    "precision": 1.0,
    "recall": 1.0,
    "f1": 1.0,
    "matched_triggers": ["earthquake", "tsunami"],
    "total_ref_triggers": 2
  }
}
```



# Run full pipeline uncapped on all 61,403 articles
python run_2month_pipeline.py
