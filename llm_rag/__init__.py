"""
llm_rag — Member 3: LLM Integration & Retrieval-Augmented Generation
=====================================================================

Submodules
----------
retriever      : Hybrid vector + graph retriever over the temporal event graph.
prompts        : Temporal-aware prompt templates with evidence-grounded rules.
llm_client     : Ollama API wrapper.
summarizer     : Orchestrates retriever → dedup → rank → prompt → LLM.
deduplicator   : Merges near-duplicate events using multi-signal similarity.
ranker         : Multi-signal event ranking with retrieval explainability.
"""
