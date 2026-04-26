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

EXTRACTION_PROMPT = """You are an expert information extraction system.
Extract concrete events from the context and return ONLY valid JSON (no markdown).

Each event must contain:
- actor: who did what (person, organization, or system)
- action: what happened
- timestamp: when it happened (exact timestamp/date/time text from context, if available)
- location: where it happened (if available)
- method: how it happened (if available)
- evidence: short supporting quote from context
- source_url: source URL from the context block

Rules:
1) Do not invent facts.
2) If timestamp is missing, use an empty string.
3) Keep evidence concise.
4) Return JSON object with shape:
{
  "events": [
    {
      "actor": "...",
      "action": "...",
      "timestamp": "...",
      "location": "...",
      "method": "...",
      "evidence": "...",
      "source_url": "..."
    }
  ]
}

User query:
{query}

Context:
{context}
"""


class TemporalEventExtractor:
    """LLM-backed extraction for timeline events."""

    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.0)

    @staticmethod
    def _extract_json_blob(raw_text: str) -> Dict[str, Any]:
        text = raw_text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)

        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{[\s\S]*\}", raw_text)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

        return {"events": []}

    @staticmethod
    def _normalize_event(event: Dict[str, Any]) -> Dict[str, str]:
        return {
            "actor": str(event.get("actor", "")).strip(),
            "action": str(event.get("action", "")).strip(),
            "timestamp": str(event.get("timestamp", "")).strip(),
            "location": str(event.get("location", "")).strip(),
            "method": str(event.get("method", "")).strip(),
            "evidence": str(event.get("evidence", "")).strip(),
            "source_url": str(event.get("source_url", "")).strip(),
        }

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
            payload = self._extract_json_blob(
                response.content if hasattr(response, "content") else str(response)
            )
            events = payload.get("events", [])
            if not isinstance(events, list):
                return []
            return [self._normalize_event(event) for event in events if isinstance(event, dict)]
        except Exception as exc:
            logger.error("Temporal extraction failed: %s", exc)
            return []
