"""
llm_rag/llm_client.py
=====================
Lightweight Ollama wrapper for the Briefly-LLM GraphRAG pipeline.

This module is the **only** place in the project that depends on a remote/local
LLM backend.  All other modules remain purely local and framework-agnostic, so
the LLM backend can be swapped without touching the retriever, prompt builder,
or evaluator.

Backend
-------
Calls a locally running `Ollama <https://ollama.com>`_ instance via its
OpenAI-compatible REST API (``/api/chat``).  No API key is required —
Ollama runs entirely on your machine.

Configuration
-------------
The following environment variables are checked (via ``.env`` or the shell):

* ``OLLAMA_HOST``   — Base URL of the Ollama server.
                      Defaults to ``http://localhost:11434``.
* ``OLLAMA_MODEL``  — Model tag to use.  Defaults to ``qwen3``.

Supported Models
----------------
Any model pulled via ``ollama pull <model>``, e.g.

* ``qwen3``            (default — fast and capable, 4-bit quantised)
* ``qwen3:8b``
* ``llama3``
* ``mistral``
* ``phi3``

New Dependency
--------------
``pip install ollama``

Usage Example
-------------
>>> from llm_rag.llm_client import OllamaClient
>>> client = OllamaClient()                      # reads OLLAMA_HOST / OLLAMA_MODEL from env
>>> response = client.generate("Summarise the timeline of the 2026 Japan earthquake.")
>>> print(response)
"""

from __future__ import annotations

import os
import time
from typing import Optional

from llm_rag.base_client import (
    BaseLLMClient,
    GenerationResult,
    register_provider,
)

# Lazy import so the rest of the project stays importable even when
# the ollama package is not installed.
try:
    import ollama as _ollama_sdk
    _OLLAMA_AVAILABLE = True
except ImportError:
    _OLLAMA_AVAILABLE = False


# ---------------------------------------------------------------------------
# Default generation settings
# ---------------------------------------------------------------------------

_DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
_DEFAULT_HOST  = os.environ.get("OLLAMA_HOST",  "http://localhost:11434")

_DEFAULT_TEMPERATURE: float = 0.3
_DEFAULT_MAX_TOKENS:  int   = 4096


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

import re as _re

def _strip_think_tags(text: str) -> str:
    """
    Remove qwen3 extended-thinking blocks (``<think>...</think>``) from
    the model output and return only the final answer.

    Older Ollama SDK versions may leak thinking content into
    ``message.content`` even when ``think=False`` is requested.
    """
    # Strip complete <think>...</think> blocks (potentially multi-line)
    cleaned = _re.sub(r"<think>.*?</think>", "", text, flags=_re.DOTALL)
    return cleaned.strip()


class OllamaClient(BaseLLMClient):
    """
    Thin wrapper around the ``ollama`` Python SDK.

    Parameters
    ----------
    model_name : str
        Ollama model tag.  Defaults to the ``OLLAMA_MODEL`` env variable
        (falls back to ``"qwen3"``).
    host : str
        Base URL of the Ollama server.  Defaults to the ``OLLAMA_HOST`` env
        variable (falls back to ``"http://localhost:11434"``).
    temperature : float
        Sampling temperature (0.0 = deterministic, 1.0 = creative).
    max_output_tokens : int
        Maximum number of tokens the model may generate per call.

    Raises
    ------
    ImportError
        If the ``ollama`` package is not installed.
    RuntimeError
        If the Ollama server is unreachable.

    Example
    -------
    >>> client = OllamaClient(model_name="qwen3", temperature=0.2)
    >>> text = client.generate("What caused the Japan tsunami?")
    >>> print(text)
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        host: str = _DEFAULT_HOST,
        temperature: float = _DEFAULT_TEMPERATURE,
        max_output_tokens: int = _DEFAULT_MAX_TOKENS,
        **kwargs,  # absorb unknown kwargs for factory compatibility
    ) -> None:
        if not _OLLAMA_AVAILABLE:
            raise ImportError(
                "The 'ollama' package is not installed.  "
                "Run: pip install ollama"
            )

        self._client = _ollama_sdk.Client(host=host)
        self.model_name = model_name
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, prompt: str) -> str:
        """
        Send ``prompt`` to the local Ollama model and return the generated text.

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
            If the Ollama call fails or the model returns an empty response.
        ValueError
            If ``prompt`` is empty.

        Example
        -------
        >>> client = OllamaClient()
        >>> answer = client.generate("List the events that followed the flood.")
        >>> print(answer)
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        try:
            response = self._client.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": self._temperature,
                    "num_predict": self._max_output_tokens,
                    "num_ctx": 8192,
                },
                # Disable qwen3 extended-thinking mode so content is never empty.
                # Older Ollama versions ignore unknown keys, so this is safe.
                think=False,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Ollama API call failed: {exc}\n"
                "Make sure Ollama is running (`ollama serve`) and the model "
                f"is pulled (`ollama pull {self.model_name}`)."
            ) from exc

        text = self._extract_text(response)
        if not text:
            raise RuntimeError(
                "Ollama returned an empty response.  "
                "The model may have produced no output."
            )
        return text

    # ------------------------------------------------------------------
    # BaseLLMClient — rich interface
    # ------------------------------------------------------------------

    def generate_with_metadata(self, prompt: str) -> GenerationResult:
        """Send *prompt* to Ollama and return a ``GenerationResult``.

        Wraps the existing ``generate()`` call and captures timing.
        Ollama does not expose token counts in its chat response, so
        those fields remain ``None``.
        """
        t_start = time.time()
        text = self.generate(prompt)
        latency = time.time() - t_start

        return GenerationResult(
            text=text,
            provider="ollama",
            model=self.model_name,
            latency_seconds=round(latency, 3),
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            finish_reason="stop",
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_display_name(self) -> str:
        return self.model_name

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(response) -> str:
        """
        Safely extract plain text from an Ollama chat response.

        Parameters
        ----------
        response
            Raw response object from ``client.chat()``.

        Returns
        -------
        str
            Extracted text, or empty string if nothing usable.
        """
        # ollama SDK returns a dict-like object; message.content holds the text.
        try:
            text = response.message.content
            if text:
                return _strip_think_tags(text)
        except AttributeError:
            pass

        # Fallback: treat response as a dict.
        try:
            text = response["message"]["content"]
            if text:
                return _strip_think_tags(text)
        except (KeyError, TypeError):
            pass

        return ""

    def __repr__(self) -> str:
        return f"OllamaClient(model='{self.model_name}')"


# ---------------------------------------------------------------------------
# Backwards-compatibility alias
# ---------------------------------------------------------------------------
# Any code that still imports ``GeminiClient`` will get ``OllamaClient``.
GeminiClient = OllamaClient


# ---------------------------------------------------------------------------
# Auto-register on import
# ---------------------------------------------------------------------------
register_provider("ollama", OllamaClient)


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Requires a running Ollama server: `ollama serve`
    client = OllamaClient()
    print(f"Using model: {client.model_name}")
    answer = client.generate(
        "In two sentences, explain what a temporal knowledge graph is."
    )
    print(answer)
