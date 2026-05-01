"""
RAG Pipeline Orchestrator.

Combines retrieval with:
1) classic QA generation, and
2) temporal event extraction + ordering.
"""

import logging
from typing import Any, Dict, List, Tuple
from typing import Optional

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from temporal_extraction import TemporalEventExtractor
from temporal_ordering import TemporalOrderer
from vector_store import FAISSIndexManager
from graph_db import GraphDB

logger = logging.getLogger(__name__)

QA_TEMPLATE = """You are a helpful, expert research assistant.
Use the following context to answer the question at the end.
If the answer is not present in context, say so clearly.

Context:
{context}

Question: {question}
Helpful Answer:"""


class RAGPipeline:
    def __init__(self, vector_store: FAISSIndexManager, graph_db: Optional[GraphDB] = None, model_name: str = "gemini-2.5-flash"):
        self.vector_store = vector_store
        self.graph_db = graph_db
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

    def generate_timeline(self, query: str, top_k: int = 15) -> Dict[str, Any]:
        """
        Phase 2 + Phase 3:
        Force extraction using expanded context if initial retrieval is weak.
        """
        # 1. Primary Retrieval
        search_results = self.vector_store.search(query, top_k=top_k)
        
        # 2. Global Fallback (if no results or weak matches)
        if not search_results or len(search_results) < 3:
            logger.info("Retrieved context is weak. Attempting broad search fallback.")
            # Search for anything related to the query with high capacity
            search_results = self.vector_store.search(query, top_k=50)

        if not search_results:
            return {
                "events": [], 
                "sources": [], 
                "message": "No context available in dataset to process timeline.",
                "status": "empty_context"
            }

        # 3. Extraction
        logger.info(f"Extracting events from {len(search_results)} chunks.")
        extracted_events = self.event_extractor.extract_events(query, search_results)
        
        if not extracted_events:
            return {
                "events": [], 
                "sources": [], 
                "message": "No structured events found in the context.",
                "status": "extraction_failed"
            }

        # 4. Ordering
        ordered_events = self.temporal_orderer.order_events(extracted_events)

        # 5. Persistence
        if self.graph_db and ordered_events:
            try:
                for event in ordered_events:
                    self.graph_db.insert_event(event)
                self.graph_db.build_temporal_edges(ordered_events)
                logger.info(f"Graph DB updated with {len(ordered_events)} events.")
            except Exception as e:
                logger.error(f"Knowledge Graph update failed: {e}")

        sources = sorted({e.get("source_url", "") for e in ordered_events if e.get("source_url")})

        return {
            "events": ordered_events,
            "sources": sources,
            "message": f"Successfully processed {len(ordered_events)} temporal events.",
            "status": "success"
        }
    def hybrid_query(self, query: str, top_k: int = 6) -> Dict[str, Any]:
        """
        Phase 5: Hybrid RAG + Knowledge Graph Reasoning.
        Always retrieves RAG context and attempts Graph extraction.
        """
        # 1. ALWAYS RETRIEVE RAG CONTEXT
        search_results = self.vector_store.search(query, top_k=top_k)
        context_str = "\n".join([res.get("text", "") for res in search_results])
        sources = sorted({
            res.get("metadata", {}).get("source_url") 
            for res in search_results 
            if res.get("metadata", {}).get("source_url")
        })

        # 2. ALWAYS ATTEMPT GRAPH EXTRACTION
        graph_results = self.generate_timeline(query)
        events = graph_results.get("events", [])

        # 3 & 4. HYBRID DECISION LOGIC & PROMPT BUILDING
        if events:
            timeline_str = "\n".join([
                f"- {e.get('timestamp')}: {e.get('actor')} {e.get('action')}"
                for e in events
            ])
            
            hybrid_prompt = f"""
You are a hybrid intelligence system.

Answer the query using BOTH:
1. Temporal timeline (graph)
2. Retrieved context (documents)

Query:
{query}

Timeline:
{timeline_str}

Context:
{context_str}

Instructions:
- Use timeline for ordering and causality
- Use context for details
- Do not hallucinate
- If timeline conflicts with context, prefer timeline for sequence
"""
            # 5. LLM CALL
            logger.info("Invoking Hybrid (Graph + RAG) reasoning.")
            response = self.llm.invoke(hybrid_prompt)
            final_answer = response.content
            mode = "hybrid"
        else:
            # 6. FALLBACK LOGIC
            logger.info("No events found, falling back to standard RAG.")
            final_answer, _ = self.generate_answer(query)
            mode = "rag"

        # 7. RETURN STRUCTURE
        return {
            "mode": mode,
            "events": events,
            "answer": final_answer,
            "sources": sources
        }
