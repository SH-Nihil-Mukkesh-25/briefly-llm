"""
Document Chunking Module.

Splits cleaned documents into smaller chunks for vector storage, adhering to
optimized token limits to balance context size for typical LLM queries.
"""

from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

def process_documents(documents: List[Dict[str, str]], chunk_size: int = 800, chunk_overlap: int = 150) -> List[Dict[str, Any]]:
    """
    Takes a list of cleaned documents and chunks them.
    
    Expected input format:
        [{"url": "...", "content": "..."}, ...]
        
    Outputs:
        [{"text": "...", "source_url": "..."}, ...]

    =============================================================================
    WHY CHUNK SIZE AND OVERLAP MATTER:
    
    1. Chunk Size (800 tokens):
       - LLMs have finite context windows. A chunk needs enough descriptive context
         to be semantically meaningful but must be small enough so multiple chunks
         can fit simultaneously into an LLM prompt when retrieved. 800 tokens is 
         roughly 1-2 pages of text, striking a golden balance.
         
    2. Overlap (150 tokens):
       - Sentences or semantic concepts often straddle the cut-off point of a basic 
         split. An overlap creates continuity across chunks. Without it, a query 
         might fail to find context because the context was severed sharply between 
         chunk A and chunk B. 150 tokens (roughly a short paragraph) glues them together.
    =============================================================================
    """
    
    # We use RecursiveCharacterTextSplitter. It tries the most semantic separators first
    # (like double newlines) and gradually moves down to single characters to try to keep
    # paragraphs and sentences completely intact instead of violently splitting inside words.
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    chunks = []
    
    for count, doc in enumerate(documents, start=1):
        content = doc.get("content", "")
        url = doc.get("url", "")
        
        if not content:
            logger.warning(f"Empty content for document URL: {url}")
            continue
            
        # Generates text chunks adhering to token boundaries natively
        splits = text_splitter.split_text(content)
        
        for split in splits:
            chunks.append({
                "text": split,
                "source_url": url
            })
            
        logger.info(f"Document {count} ({url}) split into {len(splits)} chunks.")
            
    return chunks

if __name__ == "__main__":
    # Test execution
    dummy_docs = [{"url": "https://example.com/RAG", "content": "This is a sentence. " * 200}]
    results = process_documents(dummy_docs)
    print(f"Total chunks created: {len(results)}")
    if results:
         print(f"Sample chunk mapping keys: {list(results[0].keys())}")
