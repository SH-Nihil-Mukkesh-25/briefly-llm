import logging
from typing import Any, Dict, List
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Configure logging
logger = logging.getLogger(__name__)

HYBRID_QA_TEMPLATE = """You are an expert research assistant with access to a Vector Database and a Temporal Knowledge Graph.

User Question: {question}

---
### 1. RETRIEVED CONTEXT (Documents)
{rag_context}

---
### 2. TEMPORAL TIMELINE (Knowledge Graph)
{graph_timeline}

---
### INSTRUCTIONS:
- Integrate both the detailed document context and the chronological event timeline.
- Ensure the answer follows a clear temporal flow.
- If a specific date is mentioned in the timeline, use it to anchor the document details.
- Provide a comprehensive, synthesized response.

Helpful Answer:"""

class HybridOrchestrator:
    """
    Synthesizes answers by combining RAG context and Graph events.
    """
    
    def __init__(self, model_name: str = "gemini-1.5-flash"):
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.2)
        self.prompt = PromptTemplate.from_template(HYBRID_QA_TEMPLATE)

    def _format_timeline(self, events: List[Dict[str, Any]]) -> str:
        """Formats graph events into a human-readable timeline string."""
        if not events:
            return "No temporal events found for this query."
            
        lines = []
        for i, event in enumerate(events, 1):
            timestamp = event.get("timestamp", "N/A")
            subject = event.get("subject", "Unknown")
            action = event.get("action", "Unknown")
            obj = event.get("object", "Unknown")
            location = event.get("location", "N/A")
            
            line = f"{i}. [{timestamp}] {subject} {action} {obj}"
            if location != "N/A":
                line += f" at {location}"
            lines.append(line)
            
        return "\n".join(lines)

    def generate_hybrid_answer(self, query: str, docs: List[str], events: List[Dict[str, Any]]) -> str:
        """
        Combines RAG and Graph results into a single LLM call.
        """
        # Format RAG context
        rag_context = "\n\n".join([f"Source {i+1}:\n{doc}" for i, doc in enumerate(docs)])
        
        # Format Graph timeline
        graph_timeline = self._format_timeline(events)
        
        # Generate prompt
        formatted_prompt = self.prompt.format(
            question=query,
            rag_context=rag_context,
            graph_timeline=graph_timeline
        )
        
        logger.info("Generating hybrid answer using LLM...")
        try:
            response = self.llm.invoke(formatted_prompt)
            return response.content
        except Exception as e:
            logger.error(f"Hybrid answer generation failed: {e}")
            return "An error occurred while synthesizing the hybrid answer."

if __name__ == "__main__":
    # Example usage
    orchestrator = HybridOrchestrator()
    
    sample_query = "What happened during the acquisition?"
    sample_docs = ["Microsoft officially announced the purchase of GitHub for $7.5 billion in stock."]
    sample_events = [
        {"timestamp": "2018-06-04", "subject": "Microsoft", "action": "announced acquisition of", "object": "GitHub"}
    ]
    
    # ans = orchestrator.generate_hybrid_answer(sample_query, sample_docs, sample_events)
    # print(ans)
