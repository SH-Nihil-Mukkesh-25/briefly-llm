# Briefly-LLM: Comprehensive Module & Line Number Index

This document provides a complete file-by-file and line-by-line index of all Python modules, classes, and functions implemented across the Briefly-LLM repository, organized by functional category.

---

## 📑 Table of Contents
1. [Ingestion Module (`ingestion/`)](#1-ingestion-module-ingestion)
2. [Preprocessing Module (`preprocessing/`)](#2-preprocessing-module-preprocessing)
3. [Embeddings Module (`embeddings/`)](#3-embeddings-module-embeddings)
4. [SLM & NLP Extraction Module (`extraction/`)](#4-slm--nlp-extraction-module-extraction)
5. [Temporal Graph Module (`temporal_graph/`)](#5-temporal-graph-module-temporal_graph)
6. [LLM-RAG Engine Module (`llm_rag/`)](#6-llm-rag-engine-module-llm_rag)
7. [Evaluation Module (`evaluation/`)](#7-evaluation-module-evaluation)
8. [GUI & Frontend Components (`ui/` & `components/`)](#8-gui--frontend-components-ui--components)
9. [Top-Level Execution Scripts](#9-top-level-execution-scripts)

---

## 1. Ingestion Module (`ingestion/`)

| File Path | Line Range | Class / Function Name | Primary Description |
| :--- | :--- | :--- | :--- |
| [`ingestion/providers.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/providers.py) | **Line 35–48** | `class RawArticle(TypedDict)` | Contract definition for ingested news documents (`title`, `url`, `published`, `source`, `language`, `text`). |
| [`ingestion/providers.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/providers.py) | **Line 54–72** | `class BaseIngestionProvider(ABC)` | Abstract base class defining common `.name` property and `.ingest()` method interface. |
| [`ingestion/providers.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/providers.py) | **Line 77–125** | `class LocalDatasetProvider(BaseIngestionProvider)` | Reads articles from local Parquet/JSONL datasets without network requests. |
| [`ingestion/providers.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/providers.py) | **Line 131–191** | `class GDELTIngestionProvider(BaseIngestionProvider)` | Fetches live news articles from the GDELT v2 API and extracts body text via `trafilatura`. |
| [`ingestion/gdelt_downloader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/gdelt_downloader.py) | **Line 8–31** | `def _load_local_cache()` | Manages local disk caching for GDELT API request results. |
| [`ingestion/gdelt_downloader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/gdelt_downloader.py) | **Line 34–120** | `def fetch_gdelt_news(...)` | Makes HTTP requests to GDELT API and parses JSON metadata. |
| [`ingestion/article_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/article_extractor.py) | **Line 4–18** | `def extract_article(url)` | Downloads HTML from news URLs and extracts clean text using `trafilatura`. |
| [`ingestion/local_dataset_loader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/local_dataset_loader.py) | **Line 51–61** | `def _parse_date(date_str)` | Parses date strings into standard UTC datetime objects. |
| [`ingestion/local_dataset_loader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/local_dataset_loader.py) | **Line 63–81** | `def _row_to_article(row)` | Normalizes diverse dataset columns into the `RawArticle` schema. |
| [`ingestion/local_dataset_loader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/local_dataset_loader.py) | **Line 83–93** | `def _load_parquet(path)` | Reads `.parquet` dataset files using `pandas`/`pyarrow`. |
| [`ingestion/local_dataset_loader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/local_dataset_loader.py) | **Line 95–110** | `def _load_jsonl(path)` | Reads `.jsonl` dataset files line by line. |
| [`ingestion/local_dataset_loader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/local_dataset_loader.py) | **Line 112–210** | `def load_local_dataset(...)` | Orchestrates filtered reading, date range matching, and limit enforcement. |
| [`ingestion/geo_enricher.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ingestion/geo_enricher.py) | **Line 11–75** | `class GeoEnricher` | Performs geocoding on extracted location names via Nominatim OpenStreetMap API with cache. |

---

## 2. Preprocessing Module (`preprocessing/`)

| File Path | Line Range | Class / Function Name | Primary Description |
| :--- | :--- | :--- | :--- |
| [`preprocessing/cleaner.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/cleaner.py) | **Line 4–15** | `class TextCleaner` | `clean_text()` strips HTML tags, cleans boilerplate, and normalizes extra whitespace. |
| [`preprocessing/tokenizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/tokenizer.py) | **Line 7–16** | `class SentenceTokenizer` | `split_sentences()` splits clean article text into discrete sentence arrays using NLTK. |
| [`preprocessing/timestamp_normalizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/timestamp_normalizer.py) | **Line 11–45** | `class TimestampNormalizer` | `normalize()` parses GDELT `YYYYMMDDHHMMSS` and English date text into standard ISO 8601 UTC. |
| [`preprocessing/sentiment_analyzer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/preprocessing/sentiment_analyzer.py) | **Line 4–60** | `class SentimentAnalyzer` | `analyze_batch()` computes VADER and TextBlob sentiment scores (polarity, tone, compound score). |

---

## 3. Embeddings Module (`embeddings/`)

| File Path | Line Range | Class / Function Name | Primary Description |
| :--- | :--- | :--- | :--- |
| [`embeddings/embedder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/embeddings/embedder.py) | **Line 6–27** | `def _mean_pool(...)` | Performs attention-masked mean pooling over transformer hidden states. |
| [`embeddings/embedder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/embeddings/embedder.py) | **Line 30–150** | `class EventEmbedder` | Generates 384-dimensional dense contextual embeddings using HuggingFace sentence-transformers (`all-MiniLM-L6-v2`) with GPU CUDA acceleration (`encode()`, `encode_batch()`, `encode_event_contexts()`). |

---

## 4. SLM & NLP Extraction Module (`extraction/`)

| File Path | Line Range | Class / Function Name | Primary Description |
| :--- | :--- | :--- | :--- |
| [`extraction/ner.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/ner.py) | **Line 27–90** | `class NERExtractor` | `extract_entities()` extracts `PERSON`, `ORG`, `GPE`/`LOC`, and `DATE` entities using spaCy `en_core_web_sm`. |
| [`extraction/event_detector.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/event_detector.py) | **Line 4–53** | `class EventDetector` | `detect_events()` matches event trigger keywords for Natural Disasters, Conflicts, and Politics. |
| [`extraction/timeml_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/timeml_extractor.py) | **Line 27–140** | `class TimeMLExtractor` | `extract()` extracts TimeML / TIMEX3 temporal expressions (`DATE`, `TIME`, `DURATION`) with normalized values. |
| [`extraction/temporal_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/temporal_extractor.py) | **Line 12–25** | `class TemporalExtractor` | `extract_temporal_expressions()` parses regex date tokens. |
| [`extraction/relation_extractor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/relation_extractor.py) | **Line 4–40** | `class RelationExtractor` | `build_event_objects()` links event triggers, NER entities, and timestamps into structured event objects. |
| [`extraction/flan_summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/extraction/flan_summarizer.py) | **Line 5–90** | `class FlanSummarizer` | `summarize_event_batch()` uses `google/flan-t5-small` (Seq2Seq SLM) to generate single-sentence atomic event summaries. |

---

## 5. Temporal Graph Module (`temporal_graph/`)

| File Path | Line Range | Class / Function Name | Primary Description |
| :--- | :--- | :--- | :--- |
| [`temporal_graph/temporal_event_graph_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/temporal_event_graph_builder.py) | **Line 23–41** | `def _parse_iso_z(s)` | Parses ISO date strings with trailing `Z` handling. |
| [`temporal_graph/temporal_event_graph_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/temporal_event_graph_builder.py) | **Line 43–55** | `def _safe_cosine(u, v)` | Cosine similarity helper with dim safety check. |
| [`temporal_graph/temporal_event_graph_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/temporal_event_graph_builder.py) | **Line 58–65** | `class EventNodeRef` | Node ID formatter (`event:record_idx:event_idx`). |
| [`temporal_graph/temporal_event_graph_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/temporal_event_graph_builder.py) | **Line 67–254** | `def build_temporal_event_graph(...)` | Builds NetworkX MultiDiGraph with `Event`, `Location`, `Org`, `Person` nodes and `BEFORE`, `AFTER`, `SIMILAR`, `HAS_LOCATION` edges. |
| [`temporal_graph/temporal_event_graph_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/temporal_event_graph_builder.py) | **Line 257–273** | `def export_nx_to_json(G, path)` | Exports NetworkX MultiDiGraph to JSON format. |
| [`temporal_graph/temporal_event_graph_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/temporal_event_graph_builder.py) | **Line 276–314** | `def main()` | CLI entrypoint for standalone graph construction. |
| [`temporal_graph/neo4j_exporter.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/neo4j_exporter.py) | **Line 39–49** | `def _neo4j_safe_props(attrs)` | Sanitizes NetworkX attributes for Neo4j Cypher types. |
| [`temporal_graph/neo4j_exporter.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/neo4j_exporter.py) | **Line 52–162** | `class Neo4jGraphExporter` | Connects to Neo4j database, creates schema constraints, and imports nodes and directed edges. |
| [`temporal_graph/neo4j_exporter.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/neo4j_exporter.py) | **Line 165–205** | `def export_to_neo4j(...)` | Execution helper for Neo4j export. |
| [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py) | **Line 43–60** | `class GNNTrainingConfig` | Hyperparameter dataclass for GNN training run. |
| [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py) | **Line 92–131** | `def _build_node_features(...)` | Constructs GNN node feature matrix combining dense vector embeddings, timestamps, and trigger hash buckets. |
| [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py) | **Line 133–152** | `def _build_context_adjacency(...)` | Builds degree-normalized context adjacency tensor. |
| [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py) | **Line 209–216** | `class GraphSAGELayer(nn.Module)` | Single GraphSAGE aggregation and transformation layer. |
| [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py) | **Line 219–260** | `class TemporalLinkGNN(nn.Module)` | Multi-layer PyTorch GNN encoder & pair classifier predicting temporal relations (`NO_REL`, `BEFORE`, `AFTER`). |
| [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py) | **Line 262–289** | `def _classification_metrics(...)` | Computes Accuracy, Precision, Recall, and Macro-F1. |
| [`temporal_graph/gnn_temporal_link_predictor.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/gnn_temporal_link_predictor.py) | **Line 291–421** | `def train_temporal_link_predictor(...)` | Trains GNN model, evaluates performance, and saves model state (`outputs/gnn_temporal_link_predictor.pt`). |
| [`temporal_graph/run_graph_pipeline.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/temporal_graph/run_graph_pipeline.py) | **Line 35–110** | `def main()` | CLI runner for graph building and Neo4j export. |

---

## 6. LLM-RAG Engine Module (`llm_rag/`)

| File Path | Line Range | Class / Function Name | Primary Description |
| :--- | :--- | :--- | :--- |
| [`llm_rag/retriever.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/retriever.py) | **Line 102–108** | `class TemporalQuestion` | Dataclass storing parsed temporal direction (`before`/`after`) and anchor phrase. |
| [`llm_rag/retriever.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/retriever.py) | **Line 110–118** | `class AnchorMatch` | Dataclass storing matched seed node ID and similarity scores. |
| [`llm_rag/retriever.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/retriever.py) | **Line 136–808** | `class TemporalGraphRetriever` | Hybrid retriever executing vector seed selection and BFS graph expansion along temporal (`BEFORE`/`AFTER`) and semantic (`SIMILAR`) edges (`search()`, `get_event_nodes()`, `get_entity_nodes()`). |
| [`llm_rag/deduplicator.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/deduplicator.py) | **Line 64–71** | `class DeduplicationMerge` | Tracks merged canonical triggers and alias event IDs. |
| [`llm_rag/deduplicator.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/deduplicator.py) | **Line 73–83** | `class DeduplicationResult` | Container holding deduplicated event list and merge log. |
| [`llm_rag/deduplicator.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/deduplicator.py) | **Line 85–250** | `class EventDeduplicator` | `deduplicate()` merges near-duplicate events based on trigger string overlap and vector embedding cosine similarity. |
| [`llm_rag/ranker.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/ranker.py) | **Line 54–65** | `class RankedEvent` | Ranked event container holding total score and feature breakdown. |
| [`llm_rag/ranker.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/ranker.py) | **Line 67–135** | `class RetrievalExplanation` | Builds structured textual explanations of retrieval, deduplication, and ranking decisions (`format_text()`, `to_dict()`). |
| [`llm_rag/ranker.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/ranker.py) | **Line 137–320** | `class EventRanker` | Multi-signal ranker scoring events by temporal proximity, semantic score, and graph connectivity (`rank()`, `build_explanation()`). |
| [`llm_rag/prompts.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/prompts.py) | **Line 52–104** | `def _format_event_block(...)` | Formats single event into rich Markdown block for LLM prompt. |
| [`llm_rag/prompts.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/prompts.py) | **Line 155–200** | `def _format_temporal_relations(...)` | Formats BEFORE/AFTER temporal edge tuples. |
| [`llm_rag/prompts.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/prompts.py) | **Line 270–420** | `def build_temporal_prompt(...)` | Builds complete evidence-grounded prompt forcing the LLM to use chronologically ordered context. |
| [`llm_rag/prompts.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/prompts.py) | **Line 422–450** | `def extract_temporal_edges_from_subgraph(...)` | Filters graph edges for BEFORE/AFTER/SIMILAR relations. |
| [`llm_rag/base_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/base_client.py) | **Line 42–79** | `class GenerationResult` | Data container holding generated answer, model name, and generation latency. |
| [`llm_rag/base_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/base_client.py) | **Line 82–122** | `class BaseLLMClient(ABC)` | Abstract base class for all LLM providers (`generate()`, `generate_structured()`). |
| [`llm_rag/base_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/base_client.py) | **Line 146–175** | `def create_llm_client(...)` | Factory function instantiating `OllamaClient` or `GroqClient`. |
| [`llm_rag/llm_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/llm_client.py) | **Line 79–230** | `class OllamaClient(BaseLLMClient)` | Local Ollama LLM provider (`qwen3`, `llama3`, `mistral`). |
| [`llm_rag/groq_client.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/groq_client.py) | **Line 53–190** | `class GroqClient(BaseLLMClient)` | Cloud Groq API LLM provider (`llama-3.3-70b-versatile`, `mixtral-8x7b`). |
| [`llm_rag/summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/summarizer.py) | **Line 72–125** | `class SummaryResult` | Output container for GraphRAG responses, timing statistics, and retrieval explanations. |
| [`llm_rag/summarizer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/llm_rag/summarizer.py) | **Line 131–438** | `class TemporalSummarizer` | Main GraphRAG orchestrator wiring Retriever, Deduplicator, Ranker, Prompt Builder, and LLM Client (`summarize()`, `batch_summarize()`). |

---

## 7. Evaluation Module (`evaluation/`)

| File Path | Line Range | Class / Function Name | Primary Description |
| :--- | :--- | :--- | :--- |
| [`evaluation/metrics.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/evaluation/metrics.py) | **Line 75–87** | `def _tokenize(text)` | Splits text into lowercased alphanumeric tokens. |
| [`evaluation/metrics.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/evaluation/metrics.py) | **Line 90–136** | `def compute_token_precision_recall_f1(...)` | Computes bag-of-words Precision, Recall, and F1. |
| [`evaluation/metrics.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/evaluation/metrics.py) | **Line 139–202** | `def compute_event_extraction_f1(...)` | Domain-specific metric measuring ground-truth trigger word recall in generated summaries. |
| [`evaluation/metrics.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/evaluation/metrics.py) | **Line 208–527** | `class RAGEvaluator` | Complete evaluator suite calculating ROUGE-1/2/L (`compute_rouge`), BERTScore (`compute_bertscore`), Token F1, Event F1, and batch evaluation (`evaluate_batch()`). |

---

## 8. GUI & Frontend Components (`ui/` & `components/`)

| File Path | Line Range | Class / Function Name | Primary Description |
| :--- | :--- | :--- | :--- |
| [`streamlit_app.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/streamlit_app.py) | **Line 102–119** | `def _get_retriever(...)` | Streamlit session cache initializer for `TemporalGraphRetriever`. |
| [`streamlit_app.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/streamlit_app.py) | **Line 121–129** | `def _submit_query(query)` | Manages chat query submission and state updates. |
| [`streamlit_app.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/streamlit_app.py) | **Line 131–220** | `def _process_pending(settings)` | Background query processor invoking `TemporalSummarizer`. |
| [`ui/chat.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/chat.py) | **Line 23–52** | `def render_chat_history(...)` | Renders conversational chat history with user/assistant avatars. |
| [`ui/chat.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/chat.py) | **Line 55–110** | `def _render_assistant_extras(...)` | Renders expandable tabs for retrieved subgraphs, explanations, and generation stats. |
| [`ui/graph_view.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/graph_view.py) | **Line 22–75** | `def render_graph_tab(subgraph_data)` | Renders interactive PyVis 2D graph view with node statistics. |
| [`ui/timeline_view.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/timeline_view.py) | **Line 40–165** | `def render_timeline_tab(ranked_events)` | Displays interactive chronological event evolution timeline chart. |
| [`ui/retrieval_panel.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/retrieval_panel.py) | **Line 28–62** | `def render_events_tab(...)` | Displays raw retrieved event cards with entity chips. |
| [`ui/retrieval_panel.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/retrieval_panel.py) | **Line 120–225** | `def render_explanation_tab(...)` | Renders human-readable explanation of seed selection and deduplication. |
| [`ui/retrieval_panel.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/retrieval_panel.py) | **Line 229–280** | `def render_stats_tab(...)` | Displays latency breakdown (retrieval vs generation latency) and token stats. |
| [`ui/dataset_uploader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/dataset_uploader.py) | **Line 63–80** | `class UploadValidation` | Dataset file validation result container. |
| [`ui/dataset_uploader.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/ui/dataset_uploader.py) | **Line 148–275** | `def render_dataset_uploader()` | Manages Parquet/JSONL file upload, dataset verification, and background build logging. |
| [`components/graph_renderer.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/components/graph_renderer.py) | **Line 97–180** | `def build_graph_html(...)` | Builds interactive HTML string for PyVis network graph. |
| [`components/pipeline_adapter.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/components/pipeline_adapter.py) | **Line 54–112** | `class PipelineResult` | Serialized summary result container for Streamlit session. |
| [`components/pipeline_adapter.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/components/pipeline_adapter.py) | **Line 114–145** | `def serialize_subgraph(subgraph)` | Converts NetworkX MultiDiGraph to JSON-serializable dict. |
| [`components/pipeline_adapter.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/components/pipeline_adapter.py) | **Line 189–380** | `def run_pipeline(...)` | Execution bridge connecting GUI inputs to `TemporalSummarizer`. |
| [`components/pipeline_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/components/pipeline_builder.py) | **Line 133–192** | `def check_pipeline_status()` | Checks for presence of pipeline outputs (`outputs/events.jsonl`, `nx_temporal_event_graph.json`). |
| [`components/pipeline_builder.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/components/pipeline_builder.py) | **Line 209–347** | `def run_full_build(...)` | Launches offline extraction and graph builder subprocesses with progress updates. |
| [`components/session_export.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/components/session_export.py) | **Line 21–70** | `def export_session_json(...)` | Exports chat sessions and retrieved subgraphs to JSON. |

---

## 9. Top-Level Execution Scripts

| File Path | Line Range | Class / Function Name | Primary Description |
| :--- | :--- | :--- | :--- |
| [`run_full_pipeline.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/run_full_pipeline.py) | **Line 67–90** | `def _create_ingestion_provider(args)` | CLI provider factory selecting GDELT or Local Parquet ingestion. |
| [`run_full_pipeline.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/run_full_pipeline.py) | **Line 93–156** | `def _preprocess_articles(raw_articles)` | Cleans text, tokenizes sentences, and writes `data/raw/` and `data/processed/` JSONL files. |
| [`run_full_pipeline.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/run_full_pipeline.py) | **Line 159–290** | `def build_full_pipeline_records(...)` | Main offline extraction loop executing spaCy NER, VADER sentiment, event triggers, TimeML parsing, FLAN-T5 SLM atomic summarization, and MiniLM dense embeddings. |
| [`run_full_pipeline.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/run_full_pipeline.py) | **Line 292–386** | `def main()` | Top-level CLI entrypoint saving `outputs/events.jsonl` and `outputs/full_pipeline.jsonl`. |
| [`main.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/main.py) | **Line 30–120** | `def main()` | Lightweight wrapper launching the full pipeline and graph construction. |
| [`demo.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/demo.py) | **Line 71–116** | `def show_local_retrieval()` | Terminal demonstration of vector search and temporal graph expansion. |
| [`demo.py`](file:///d:/Research_Paper/nihil-main/briefly-llm/demo.py) | **Line 118–143** | `def run_gemini_query()` | Terminal demonstration of end-to-end RAG query answering. |
