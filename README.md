 # Briefly LLM - RAG Article Assistant 📖

A flexible Retrieval-Augmented Generation (RAG) pipeline and interactive Streamlit application designed for scraping, ingesting, and answering complex context queries across multiple internet articles using Google's Gemini models.

## 🏗 Modular Architecture

![Architecture Diagram](assets/Architecture.png)

The repository breaks the RAG indexing and retrieval system down into decoupled nodes, allowing you to swap out core components easily. 

1. **`ingestion.py` (The Scraper)**: Extracts pure article text. Initially uses standard `requests` for fast fetching but intentionally degrades to headless Chromium browsers (via `Playwright`) if a page fundamentally relies on JavaScript execution. Filters out ads, navbars, and headers using `readability-lxml`.
2. **`chunking.py` (The Tokenizer)**: Enforces sensible constraints to fit textual contexts into an LLM context-window safely. Utilizing `RecursiveCharacterTextSplitter`, you obtain token-bound ~800 string partitions overlapping each other cleanly by 150 token seams.
3. **`embeddings.py` (The Embedder)**: Marshals chunk payloads out via Langchain using resilient HTTP methods. Uses exponential retry wrappers from the `tenacity` library to beat networking issues and transient `429/500` API errors natively.
4. **`vector_store.py` (The DB)**: Binds textual context map associations parallelly alongside computationally optimal `faiss-cpu` localized indices. 
5. **`app.py` & `rag_pipeline.py` (The Application)**: The interactive Streamlit orchestrator logic bridging dynamic searches, UI state, and LLM generative extraction. 

## 🚀 Getting Started

### Prerequisites
- A local python environment (Python 3.9+)
- A [Google Gemini API Key](https://aistudio.google.com/)

### Installation 

1. Install project dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Download Playwright libraries for dynamically rendered UI scraping:
   ```bash
   playwright install chromium
   ```

3. Configure your API secrets. Populate your `.env` file at the root of the project to match the keys required:
   ```env
   GOOGLE_API_KEY="your_api_key_here"
   ```

### Execution

Launch the native Streamlit application wrapper by dialing:
```bash
streamlit run app.py
```
And navigate to your local loopback address provided in your terminal (usually `http://localhost:8501`).

## 💡 Key Features
- **Attribution & Transparency**: The LLM output prompts are explicitly grounded to answer *only* from the text fetched; Streamlit dynamically maps these inferences to the correct URL citations.
- **Fail-Safe Fallbacks**: React, Angular, and JS-injected payload walls block standard HTTP scraper hooks; occasionally booting Playwright ensures you rarely miss content ingestion.
- **Batched Processing**: `embeddings.py` seamlessly fragments list capacities into arrays preventing throughput API overload errors from Gemini embedding networks.
