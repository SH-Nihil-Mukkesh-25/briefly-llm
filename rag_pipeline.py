"""
RAG Pipeline Orchestrator.

Combines retrieval with:
1) classic QA generation, and
2) temporal event extraction + ordering.
"""

import logging
from typing import Any, Dict, List, Tuple

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from temporal_extraction import TemporalEventExtractor
from temporal_ordering import TemporalOrderer
from vector_store import FAISSIndexManager

logger = logging.getLogger(__name__)

QA_TEMPLATE = """You are a helpful, expert research assistant.
Use the following context to answer the question at the end.
If the answer is not present in context, say so clearly.

Context:
{context}

Question: {question}
Helpful Answer:"""


class RAGPipeline:
    def __init__(self, vector_store: FAISSIndexManager, model_name: str = "gemini-2.5-flash"):
        self.vector_store = vector_store
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.2)
        self.prompt = PromptTemplate.from_template(QA_TEMPLATE)
        self.event_extractor = TemporalEventExtractor(model_name=model_name)
        self.temporal_orderer = TemporalOrderer()

    def generate_answer(self, query: str, top_k: int = 6) -> Tuple[str, List[str]]:
        """Classic Phase-1 RAG answer generation."""
        search_results = self.vector_store.search(query, top_k=top_k)
        if not search_results:
            return "I couldn't find relevant information in the ingested documents.", []

        contexts: List[str] = []
        sources = set()
        for result in search_results:
            contexts.append(result.get("text", ""))
            source_url = result.get("metadata", {}).get("source_url")
            if source_url:
                sources.add(source_url)

        formatted_prompt = self.prompt.format(context="\n\n---\n\n".join(contexts), question=query)
        logger.info("Invoking Gemini QA response generation.")
        response = self.llm.invoke(formatted_prompt)
        return response.content, sorted(list(sources))

    def generate_timeline(self, query: str, top_k: int = 10) -> Dict[str, Any]:
        """
        Phase 2 + Phase 3:
        Retrieve chunks -> extract structured events -> temporal ordering.
        """
        search_results = self.vector_store.search(query, top_k=top_k)
        if not search_results:
            return {
                "events": [],
                "sources": [],
                "message": "No relevant context found for timeline extraction.",
            }

        extracted_events = self.event_extractor.extract_events(query, search_results)
        if not extracted_events:
            return {
                "events": [],
                "sources": [],
                "message": "No structured events could be extracted from retrieved context.",
            }

        ordered_events = self.temporal_orderer.order_events(extracted_events)
        sources = sorted(
            {
                event.get("source_url", "")
                for event in ordered_events
                if event.get("source_url", "")
            }
        )

        return {
            "events": ordered_events,
            "sources": sources,
            "message": f"Extracted and ordered {len(ordered_events)} events.",
        }
