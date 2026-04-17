"""
Vector Store Module.

Manages storing text embeddings locally using Facebook AI Similarity Search (FAISS). 
Enables metadata storage, index serialization, and similarity search.
"""

import os
import pickle
import logging
from typing import List, Dict, Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class FAISSIndexManager:
    """
    Manages FAISS operations for building and saving semantic search indices locally.
    """
    
    def __init__(self, embedding_function: Optional[Callable[[str], List[float]]] = None, dimension: int = 768):
        """
        Args:
            embedding_function: A callback resolving a query string to a vector embedding. 
                                Typically provided via `embeddings.py`'s `embed_query`.
            dimension: The vector dimension returned by the embedding model (Gemini embedding-001 uses 768).
        """
        self.dimension = dimension
        self.embedding_function = embedding_function
        
        # We will just hold the vectors in a native NumPy array natively
        self.docstore: Dict[int, Dict[str, Any]] = {}
        self._current_id = 0
        self._index_vectors = None

    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        Adds pre-embedded documents into the Numpy store.
        """
        if not documents:
            logger.info("No documents to add.")
            return
            
        new_vectors = []
        added_count = 0
        
        for doc in documents:
            new_vectors.append(doc["embedding"])
            self.docstore[self._current_id] = {
                "text": doc["text"],
                "metadata": doc["metadata"]
            }
            self._current_id += 1
            added_count += 1
            
        new_vectors_np = np.array(new_vectors).astype('float32')
        if self._index_vectors is None:
             self._index_vectors = new_vectors_np
        else:
             self._index_vectors = np.vstack([self._index_vectors, new_vectors_np])
        
        logger.info(f"Successfully added {added_count} records.")

    def save_local(self, folder_path: str = "faiss_db"):
        """Saves current state to disk."""
        os.makedirs(folder_path, exist_ok=True)
        
        metadata_file = os.path.join(folder_path, "docstore.pkl")
        
        with open(metadata_file, "wb") as f:
            state = {
                "docstore": self.docstore,
                "current_id": self._current_id,
                "dimension": self.dimension,
                "vectors": self._index_vectors
            }
            pickle.dump(state, f)
            
        logger.info(f"Local index saved optimally to {folder_path}/")

    def load_local(self, folder_path: str = "faiss_db"):
        """Loads state from disk."""
        metadata_file = os.path.join(folder_path, "docstore.pkl")
        
        if not os.path.exists(metadata_file):
            raise FileNotFoundError(f"Missing data directory structure in {folder_path}/.")
        
        with open(metadata_file, "rb") as f:
            state = pickle.load(f)
            self.docstore = state["docstore"]
            self._current_id = state["current_id"]
            self.dimension = state["dimension"]
            self._index_vectors = state["vectors"]
            
        logger.info(f"Successfully loaded index with {len(self.docstore)} items from {folder_path}/.")

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Finds the top N text chunks that are semantically nearest to the query.
        
        Args:
           query: Raw string to interrogate the store with.
           top_k: Number of most relevant results to pull.
           
        Returns:
            List of dictionaries formatted: {"text": "...", "metadata": {...}, "score": float}
        """
        if not self.embedding_function:
            raise ValueError(
                "FAISSIndexManager requires `embedding_function` initialized to query raw strings. "
                "Pass the query through an embedder outside or assign the function in initialization."
            )
            
        if self._index_vectors is None or len(self._index_vectors) == 0:
            logger.warning("Search executed on empty vector index.")
            return []
            
        # Get dense query vector
        query_embedding = self.embedding_function(query)
        query_vector = np.array([query_embedding]).astype('float32')
        
        # Native exact L2 similarity math (NumPy broadcasting)
        # distances = ||a - b||^2 = sum((a - b)**2)
        diff = self._index_vectors - query_vector
        squared_distances = np.sum(diff**2, axis=1)
        
        # Get nearest K neighbors
        k = min(top_k, len(self._index_vectors))
        indices = np.argsort(squared_distances)[:k]
        distances = squared_distances[indices]
        
        results = []
        for dist, idx in zip(distances, indices):
             if idx in self.docstore:
                  record = self.docstore[idx]
                  results.append({
                      "text": record["text"],
                      "metadata": record["metadata"],
                      "score": float(dist)
                  })
                  
        return results

if __name__ == "__main__":
    pass
