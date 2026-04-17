"""
Embeddings Generation Module.

Transforms textual chunks into vector representations using Google Gemini models 
via LangChain, including proper retry mechanisms and batching implementation.
"""

from typing import List, Dict, Any
import logging
import time

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class EmbeddingGenerator:
    """
    Manages embedding generation with batch processing and transient network error retries.
    Requires GOOGLE_API_KEY to be set in environment variables.
    """
    
    def __init__(self, model_name: str = "models/gemini-embedding-001"):
        """
        Initializes the embedding model wrapper.
        'models/embedding-001' or 'models/text-embedding-004' are the usual Gemini embedding variants.
        """
        self.embeddings_model = GoogleGenerativeAIEmbeddings(model=model_name)

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=20),
        stop=stop_after_attempt(5),
        reraise=True
    )
    def _fetch_embeddings_with_retry(self, texts: List[str]) -> List[List[float]]:
        """
        Wraps api call in an exponential backoff decorator for sturdy execution.
        """
        return self.embeddings_model.embed_documents(texts)
        
    def embed_query(self, text: str) -> List[float]:
        """Provides a single embedding for search functions."""
        return self.embeddings_model.embed_query(text)

    def process_chunks(self, chunks: List[Dict[str, Any]], batch_size: int = 100) -> List[Dict[str, Any]]:
        """
        Efficiently converts a list of text chunk dictionaries into embedded dictionaries via batching.
        
        Args:
            chunks: A list of dicts with at least 'text' and 'source_url'.
            batch_size: Defines how many texts are embedded per API request to avoid throughput errors.
            
        Returns:
            List of dictionaries matching format: { "embedding": [...], "text": "...", "metadata": {...} }
        """
        embedded_results = []
        total_chunks = len(chunks)
        
        for i in range(0, total_chunks, batch_size):
            batch = chunks[i : i + batch_size]
            texts = [item["text"] for item in batch]
            
            logger.info(f"Generating embeddings for batch {i//batch_size + 1}... ({min(i + batch_size, total_chunks)}/{total_chunks})")
            
            try:
                vectors = self._fetch_embeddings_with_retry(texts)
                
                # Zip the generated vectors back to their source dictionaries and format metadata
                for original_chunk, vector in zip(batch, vectors):
                    structured_record = {
                        "embedding": vector,
                        "text": original_chunk["text"],
                        "metadata": {
                            "source_url": original_chunk.get("source_url", "")
                        }
                    }
                    embedded_results.append(structured_record)
            except Exception as e:
                 logger.error(f"Failed to embed batch due to: {e}. Skipping this batch.")
                 
        return embedded_results

if __name__ == "__main__":
    # Test execution dummy framework
    pass
