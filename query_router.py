import logging
from enum import Enum

# Configure logging
logger = logging.getLogger(__name__)

class QueryPath(Enum):
    GRAPH = "GRAPH"
    RAG = "RAG"

class QueryRouter:
    def classify_intent(self, query: str):
        q = query.lower().strip()

        # HARD RULE: Temporal queries → GRAPH
        if (
            "before" in q
            or "after" in q
            or "during" in q
            or "timeline" in q
            or "chronology" in q
            or "sequence" in q
        ):
            result = QueryPath.GRAPH
        else:
            # Default fallback
            result = QueryPath.RAG

        # Task 3: Add Debug Logging
        print("QUERY:", q)
        print("ROUTED TO:", "GRAPH" if result == QueryPath.GRAPH else "RAG")
        
        return result

if __name__ == "__main__":
    router = QueryRouter()
    
    # Test cases
    queries = [
        "What happened before the COVID outbreak?",
        "Tell me about the history of SpaceX.",
        "What is the summary of the document?",
    ]
    
    for query in queries:
        path = router.classify_intent(query)
        print(f"Result: {path.value}")
