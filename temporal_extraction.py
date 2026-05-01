"""
Phase 2: Temporal Event Extraction.

Extracts structured events from retrieved context chunks using Gemini.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List

from langchain_google_genai import ChatGoogleGenerativeAI

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """You are a precision-oriented information extraction system specializing in temporal data.

### TASK
Extract a structured list of discrete events from the provided context that directly relate to the user query.

### EXTRACTION RULES
1. **Source Fidelity**: Extract information ONLY from the provided context. Do NOT use outside knowledge or invent facts.
2. **Missing Data**: If a field is not explicitly stated in the context, use an empty string "".
3. **Temporal Handling**: 
   - Extract the timestamp exactly as it appears in the text.
   - If no timestamp or date is associated with an event, leave the "timestamp" field as an empty string "".
4. **STRICT OUTPUT**: Return ONLY valid JSON. Do not include explanation, markdown, or text outside JSON.

### JSON SCHEMA
{{
  "events": [
    {{
      "actor": "The primary entity performing the action",
      "action": "The specific event or occurrence",
      "timestamp": "The exact date/time string from context or empty string",
      "location": "The geographical or logical setting or empty string",
      "temporal_relation": "How this event relates to others (before/after/during)",
      "evidence": "A direct, short quote from the context supporting this event",
      "source_url": "The source_url provided in the context block"
    }}
  ]
}}

---
### USER QUERY
{query}

---
### CONTEXT
{context}
"""


class TemporalEventExtractor:
    """LLM-backed extraction for timeline events."""

    def __init__(self, model_name: str = "gemini-1.5-flash"):
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.0)

    def extract_events(self, query: str, search_results: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        if not search_results:
            return []

        context_blocks: List[str] = []
        for idx, result in enumerate(search_results, start=1):
            metadata = result.get("metadata", {})
            source_url = metadata.get("source_url", "unknown")
            chunk_text = result.get("text", "")
            context_blocks.append(
                f"[Chunk {idx}]\nsource_url: {source_url}\ncontent:\n{chunk_text}"
            )

        prompt = EXTRACTION_PROMPT.format(
            query=query, context="\n\n---\n\n".join(context_blocks)
        )

        try:
            response = self.llm.invoke(prompt)
            response_text = response.content if hasattr(response, "content") else str(response)
            
            # Task 3: Add Debug Logging
            print("RAW LLM RESPONSE:", response_text)

            # Task 3: Safe Parsing
            text = response_text.strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)

            try:
                payload = json.loads(text)
            except Exception:
                # Try regex fallback if simple loads fails
                match = re.search(r"\{[\s\S]*\}", text)
                if match:
                    try:
                        payload = json.loads(match.group(0))
                    except Exception:
                        return []
                else:
                    return []

            events = payload.get("events", [])
            if not isinstance(events, list):
                return []

            return [self._normalize_event(event) for event in events if isinstance(event, dict)]
        except Exception as exc:
            logger.error("Temporal extraction failed: %s", exc)
            return []

    @staticmethod
    def _normalize_event(event: Dict[str, Any]) -> Dict[str, str]:
        return {
            "actor": str(event.get("actor", "")).strip(),
            "action": str(event.get("action", "")).strip(),
            "timestamp": str(event.get("timestamp", "")).strip(),
            "location": str(event.get("location", "")).strip(),
            "temporal_relation": str(event.get("temporal_relation", "")).strip(),
            "evidence": str(event.get("evidence", "")).strip(),
            "source_url": str(event.get("source_url", "")).strip(),
        }
