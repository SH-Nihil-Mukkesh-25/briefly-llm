"""
llm_rag — Member 3: LLM Integration & Retrieval-Augmented Generation
=====================================================================

Submodules
----------
base_client    : Provider-agnostic LLM abstraction (BaseLLMClient, registry).
llm_client     : Ollama LLM provider (local inference).
groq_client    : Groq LLM provider (cloud inference via LPU).
retriever      : Hybrid vector + graph retriever over the temporal event graph.
prompts        : Temporal-aware prompt templates with evidence-grounded rules.
summarizer     : Orchestrates retriever → dedup → rank → prompt → LLM.
deduplicator   : Merges near-duplicate events using multi-signal similarity.
ranker         : Multi-signal event ranking with retrieval explainability.
"""

# Import provider modules so they self-register with the provider registry.
# This ensures create_llm_client() can instantiate any provider by name.
import llm_rag.llm_client      # noqa: F401  — registers "ollama"
import llm_rag.groq_client     # noqa: F401  — registers "groq"
