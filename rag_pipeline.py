"""
RAG Pipeline Orchestrator.

Combines the vector store retrieval step with Gemini LLM answer generation 
using standard LangChain QA templates.
"""

import logging
from typing import List, Tuple

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from vector_store import FAISSIndexManager

logger = logging.getLogger(__name__)

# Basic foundational QA Prompt Template
QA_TEMPLATE = """You are a helpful, expert research assistant. 
Use the following context to intelligently answer the question at the end. 
If you simply cannot find the answer within the provided context, state that clearly instead of fabricating an answer.

Context:
{context}

Question: {question}
Helpful Answer:"""

class RAGPipeline:
    def __init__(self, vector_store: FAISSIndexManager, model_name: str = "gemini-2.5-flash"):
        """
        Initializes the pipeline with a pre-configured vector store connection and language model.
        """
        self.vector_store = vector_store
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.2)
        self.prompt = PromptTemplate.from_template(QA_TEMPLATE)
        
    def generate_answer(self, query: str, top_k: int = 6) -> Tuple[str, List[str]]:
        """
        Retrieves top relevant chunks from the FAISS index and resolves them into an answer 
        via the Gemini model.
        
        Returns:
            Tuple containing the (string answer, list of unique source URLs).
        """
        # Execute Semantic Search
        search_results = self.vector_store.search(query, top_k=top_k)
        
        if not search_results:
             return "I couldn't find any relevant information from the ingested documents to answer your question.", []
             
        # Build Context String and Track Attribution 
        contexts = []
        sources = set()
        
        for res in search_results:
             contexts.append(res["text"])
             
             # Safely collect source URL attribution if metadata was preserved
             meta = res.get("metadata", {})
             source_url = meta.get("source_url")
             if source_url:
                  sources.add(source_url)
                  
        context_corpus = "\n\n---\n\n".join(contexts)
        
        # Prepare Prompt and Invoke
        formatted_prompt = self.prompt.format(context=context_corpus, question=query)
        logger.info("Invoking Gemini model with formatted context context...")
        
        response = self.llm.invoke(formatted_prompt)
        
        return response.content, list(sources)
