"""
llm_rag/llm_client.py
=====================
Lightweight Gemini API wrapper for the Briefly-LLM GraphRAG pipeline.

This module is the **only** place in the project that depends on
``google-generativeai``.  All other Member 3 modules remain purely local
and framework-agnostic, so the LLM backend can be swapped without touching
the retriever, prompt builder, or evaluator.

Authentication
--------------
The Gemini API key must be available through one of the following methods
(checked in order):

1. The ``api_key`` argument passed directly to :class:`GeminiClient`.
2. The ``GEMINI_API_KEY`` environment variable.
3. The ``GOOGLE_API_KEY`` environment variable (fallback).

Supported Models
----------------
Any model accessible via the ``google-generativeai`` SDK, e.g.

* ``gemini-2.0-flash``   (default — fast and capable)
* ``gemini-2.0-pro``
* ``gemini-1.5-flash``
* ``gemini-1.5-pro``

New Dependency
--------------
``pip install google-generativeai``

Usage Example
-------------
>>> from llm_rag.llm_client import GeminiClient
>>> client = GeminiClient()                        # reads GEMINI_API_KEY from env
>>> response = client.generate("Summarise the timeline of the 2026 Japan earthquake.")
>>> print(response)
"""

from __future__ import annotations

import os
from typing import Optional

# Lazy import so the rest of the project stays importable even when
# google-generativeai is not installed.
try:
    import google.generativeai as genai
    _GENAI_AVAILABLE = True
except ImportError:
    _GENAI_AVAILABLE = False


# ---------------------------------------------------------------------------
# Default generation settings
# ---------------------------------------------------------------------------

_DEFAULT_MODEL = "gemini-2.0-flash"

_DEFAULT_GENERATION_CONFIG: dict = {
    "temperature": 0.3,       # Lower temperature → more factual, less creative
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 1024,
}

_DEFAULT_SAFETY_SETTINGS: list[dict] = [
    {"category": "HARM_CATEGORY_HARASSMENT",        "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH",       "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


class GeminiClient:
    """
    Thin wrapper around the ``google-generativeai`` SDK.

    Parameters
    ----------
    api_key : str | None
        Gemini API key.  If not provided, the client reads
        ``GEMINI_API_KEY`` then ``GOOGLE_API_KEY`` from the environment.
    model_name : str
        Gemini model identifier.  Defaults to ``"gemini-2.0-flash"``.
    temperature : float
        Sampling temperature (0.0 = deterministic, 1.0 = creative).
    max_output_tokens : int
        Maximum number of tokens the model may generate per call.

    Raises
    ------
    ImportError
        If ``google-generativeai`` is not installed.
    ValueError
        If no API key is found.

    Example
    -------
    >>> client = GeminiClient(model_name="gemini-2.0-flash", temperature=0.2)
    >>> text = client.generate("What caused the Japan tsunami?")
    >>> print(text)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = _DEFAULT_MODEL,
        temperature: float = 0.3,
        max_output_tokens: int = 1024,
    ) -> None:
        if not _GENAI_AVAILABLE:
            raise ImportError(
                "google-generativeai is not installed.  "
                "Run: pip install google-generativeai"
            )

        resolved_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "No Gemini API key found.  Set the GEMINI_API_KEY environment "
                "variable or pass api_key= to GeminiClient()."
            )

        genai.configure(api_key=resolved_key)

        gen_config = dict(_DEFAULT_GENERATION_CONFIG)
        gen_config["temperature"] = temperature
        gen_config["max_output_tokens"] = max_output_tokens

        self._model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=gen_config,
            safety_settings=_DEFAULT_SAFETY_SETTINGS,
        )
        self.model_name = model_name

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, prompt: str) -> str:
        """
        Send ``prompt`` to Gemini and return the generated text.

        Parameters
        ----------
        prompt : str
            The full prompt string (system preamble + context + question).

        Returns
        -------
        str
            The model's text response.

        Raises
        ------
        RuntimeError
            If the API call fails or the model returns an empty response.
        ValueError
            If ``prompt`` is empty.

        Example
        -------
        >>> client = GeminiClient()
        >>> answer = client.generate("List the events that followed the flood.")
        >>> print(answer)
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        try:
            response = self._model.generate_content(prompt)
        except Exception as exc:
            raise RuntimeError(
                f"Gemini API call failed: {exc}"
            ) from exc

        # Extract text from response candidates.
        text = self._extract_text(response)
        if not text:
            raise RuntimeError(
                "Gemini returned an empty response.  The prompt may have been "
                "blocked by safety filters or the model produced no candidates."
            )
        return text

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(response) -> str:
        """
        Safely extract plain text from a ``GenerateContentResponse``.

        Parameters
        ----------
        response
            Raw response object from ``model.generate_content()``.

        Returns
        -------
        str
            Extracted text, or empty string if nothing usable.
        """
        # Preferred: use the .text property if it exists.
        try:
            text = response.text
            if text:
                return text.strip()
        except (AttributeError, ValueError):
            pass

        # Fallback: iterate candidates manually.
        try:
            for candidate in response.candidates:
                for part in candidate.content.parts:
                    if hasattr(part, "text") and part.text:
                        return part.text.strip()
        except (AttributeError, TypeError):
            pass

        return ""

    def __repr__(self) -> str:
        return f"GeminiClient(model='{self.model_name}')"


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Requires GEMINI_API_KEY in environment.
    client = GeminiClient()
    print(f"Using model: {client.model_name}")
    answer = client.generate(
        "In two sentences, explain what a temporal knowledge graph is."
    )
    print(answer)
