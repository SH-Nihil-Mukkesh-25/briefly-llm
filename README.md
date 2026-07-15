# Briefly-LLM: Temporal GraphRAG Research Prototype

Briefly-LLM is a modular, research-oriented GraphRAG system focused on temporal knowledge graphs and explainable retrieval. It ingests news articles, extracts rich event context, builds a temporal graph of real-world events, and provides a polished Streamlit interface for interactive, evidence-grounded question answering using local LLMs.

The project is designed for research on hybrid LLM-based news summarisation, event intelligence, temporal reasoning, and graph-based analysis of news streams without relying on cloud APIs.

## Features

### Implemented Features
- **GraphRAG pipeline**: Complete end-to-end extraction to retrieval generation pipeline.
- **Temporal Knowledge Graph**: Connects events using BEFORE, AFTER, SIMILAR, and entity-sharing edges.
- **Rich Event Context**: Extracts locations, organizations, persons, dates, sentiment, and semantic embeddings.
- **Evidence-grounded prompting**: Forces the LLM to ground its answers using chronologically ordered context retrieved from the graph.
- **Event ranking & deduplication**: Ranks retrieved events by cosine similarity and deduplicates highly similar events before prompting.
- **Retrieval explanation**: Provides transparent insight into why specific events were chosen to answer the query.
- **Interactive Streamlit GUI**: A polished, ChatGPT-like interface designed for research demonstrations.
- **Chat interface**: Maintain ongoing conversation sessions with the GraphRAG system.
- **Graph visualization**: Interactive 2D mapping of retrieved subgraphs showing event connections.
- **Timeline visualization**: Chronological view of retrieved events.
- **Retrieved event explorer**: Inspect the raw structured data fed to the LLM.
- **Pipeline statistics**: Monitor query performance, embedding extraction times, and graph traversal depths.
- **Session export**: Export conversational context and retrieved graphs to JSON.
- **Dataset upload**: Fully functional local dataset ingestion (Parquet/JSONL) circumventing GDELT rate-limits.
- **Ollama support**: Fully local LLM inference out of the box (e.g. `qwen3`, `llama3`).

### Planned Features (Future Work)
- **Multi-provider LLM support (Groq)**: Switch between local Ollama and high-speed Groq inference at runtime.
- **Improved dataset management**: Enhanced dataset exploration within the Streamlit UI.
- **Better graph exploration**: 3D graph visualization and deeper interactive node expansion.
- **Research evaluation metrics**: Automated integration of ROUGE, BERTScore, and F1 inside the GUI.

## System Architecture

The pipeline is entirely decoupled into two main execution phases: the offline extraction and graph building phase, and the online Streamlit retrieval and generation phase.

```mermaid
flowchart TD
    %% Ingestion
    A1[GDELT API] --> B{Ingestion Provider}
    A2[Local Dataset<br>Parquet / JSONL] --> B
    
    %% Processing
    B --> C[Preprocessing<br>Cleaning, Sentences]
    C --> D[Extraction<br>NER, Events, Time]
    D --> E[Embeddings<br>MiniLM]
    
    %% Artefacts
    E -->|events.jsonl| F[Temporal Graph Builder]
    F -->|nx_temporal_event_graph.json| G[Streamlit UI & Retriever]
    
    %% RAG Pipeline
    G --> H[Graph Retriever<br>Vector Seed + BFS]
    H --> I[Deduplicator & Ranker]
    I --> J[Prompt Builder<br>Chronological Context]
    J --> K[Ollama / BaseLLMClient]
    K --> L[Answer & Explanations]
```

## Project Structure

```text
briefly-llm/
├── components/          # GUI backend: pipeline builders and adapters
├── dataset/             # Scripts for downloading datasets (e.g., CC-News)
├── embeddings/          # Sentence-transformers embedders
├── evaluation/          # Evaluation metrics (ROUGE, BERTScore, F1)
├── extraction/          # NLP extraction (spaCy, FLAN-T5, keyword rules)
├── ingestion/           # Ingestion providers (GDELT, Local)
├── llm_rag/             # RAG engine (Retriever, Prompt Builder, BaseLLMClient)
├── preprocessing/       # Text cleaning, NLTK tokenization
├── temporal_graph/      # NetworkX graph construction
├── ui/                  # Streamlit frontend components (tabs, chat, views)
├── run_full_pipeline.py # Main offline extraction runner
├── streamlit_app.py     # Main Streamlit GUI entrypoint
├── requirements.txt     # Python dependencies
└── .streamlit/          # Streamlit configuration
```

## Installation

1. Create and activate a Python virtual environment:
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
```

2. Install the required Python packages:
```bash
pip install -r requirements.txt
```

3. Download the necessary spaCy English language model:
```bash
python -m spacy download en_core_web_sm
```

## Requirements

- **Python 3.10+**
- **Ollama**: Must be installed and running locally. Download from [ollama.com](https://ollama.com).
- **Streamlit**: For the frontend interface.
- **Required Models**:
  - `qwen3` (or any other Ollama model)
  - `en_core_web_sm` (spaCy)

*(Optional)* For GPU acceleration on Windows/Linux, install PyTorch with CUDA support according to your hardware.

## Running the Project

### 1. Start the LLM Provider
Ensure your local Ollama server is running and the required model is pulled:
```bash
ollama serve
ollama pull qwen3
```

*(Note: You can configure the Ollama host and model via `.env` or in the GUI settings tab).*

### 2. Start the GraphRAG GUI
The primary way to use Briefly-LLM is through the modern Streamlit interface:
```bash
streamlit run streamlit_app.py
```

### 3. Build the Knowledge Graph
If you haven't built a graph yet, the Streamlit app will present a **Knowledge Graph Setup** screen.

**Dataset Upload Workflow (Recommended)**
1. Use the UI to upload a `.parquet` or `.jsonl` dataset (or download a sample using `python dataset/download_cc_news.py`).
2. Click **Build Knowledge Graph**. 
3. The UI will automatically orchestrate the extraction and graph building pipelines in the background and stream the logs directly to your browser.

**CLI Workflow (Alternative)**
If you prefer building the graph headless, you can run the extraction and graph pipelines manually:
```bash
# 1. Run extraction (GDELT or Local)
python run_full_pipeline.py --local_dataset dataset/cc_news.parquet

# 2. Build the temporal graph
python temporal_graph/run_graph_pipeline.py
```
After generating `outputs/nx_temporal_event_graph.json`, run `streamlit run streamlit_app.py` to start the interface.

## Screenshots

*(Placeholder for UI screenshots: Chat Interface, Graph Visualization, Timeline View)*
<!-- ![Chat Interface](docs/images/chat_interface.png) -->
<!-- ![Graph Explorer](docs/images/graph_explorer.png) -->
<!-- ![Timeline View](docs/images/timeline_view.png) -->
