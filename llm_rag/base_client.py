"""
llm_rag/base_client.py
======================
Provider-agnostic LLM abstraction for the Briefly-LLM GraphRAG pipeline.

This module is the **single source of truth** for:
  1. ``BaseLLMClient``    — abstract base class that all providers implement
  2. ``GenerationResult`` — structured return type with full generation metadata
  3. Provider registry    — dict-based registration, no if/else chains
  4. ``SUPPORTED_MODELS`` — central model catalogue consumed by the UI
  5. ``create_llm_client`` — factory function used by both CLI and GUI

Architecture
------------
Every LLM provider (Ollama, Groq, future OpenAI/Gemini/Anthropic) implements
``BaseLLMClient`` and self-registers via ``register_provider()`` at import
time.  Both the CLI (``summarizer.py``) and the Streamlit GUI
(``pipeline_adapter.py``) instantiate clients exclusively through
``create_llm_client()``, guaranteeing identical behaviour across interfaces.

Adding a New Provider
---------------------
1. Create ``llm_rag/<provider>_client.py``
2. Implement ``BaseLLMClient``
3. Call ``register_provider("<name>", <cls>)``
4. Add model list to ``SUPPORTED_MODELS``
5. Import the module in ``llm_rag/__init__.py``
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Structured generation output
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    """Structured output from a single LLM generation call.

    Returned by ``BaseLLMClient.generate_with_metadata()``.  Contains
    everything needed for research evaluation and experiment reproducibility.

    Attributes
    ----------
    text : str
        The generated answer text.
    provider : str
        Provider identifier (``"ollama"``, ``"groq"``, …).
    model : str
        Model tag / name used for generation.
    latency_seconds : float
        Wall-clock seconds for the generation call.
    input_tokens : int | None
        Prompt token count (from the API response, when available).
    output_tokens : int | None
        Completion token count (from the API response, when available).
    total_tokens : int | None
        Sum of input + output tokens (from the API response, when available).
    finish_reason : str
        Why generation stopped: ``"stop"``, ``"length"``, ``"error"``, etc.
    """

    text: str = ""
    provider: str = ""
    model: str = ""
    latency_seconds: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    finish_reason: str = ""


# ---------------------------------------------------------------------------
# Abstract base client
# ---------------------------------------------------------------------------

class BaseLLMClient(ABC):
    """Abstract base class for all LLM provider clients.

    Every provider must implement:
      * ``generate(prompt)`` → ``str``  (simple, backward-compatible)
      * ``generate_with_metadata(prompt)`` → ``GenerationResult``  (rich)
      * ``provider_name``  property
      * ``model_display_name``  property
    """

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Send *prompt* to the LLM and return the generated text.

        This is the simple interface used by the existing CLI summariser.
        """

    @abstractmethod
    def generate_with_metadata(self, prompt: str) -> GenerationResult:
        """Send *prompt* to the LLM and return a ``GenerationResult``.

        This is the rich interface used by the Streamlit pipeline adapter
        for research-grade metadata capture.
        """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short lowercase provider identifier, e.g. ``"ollama"``, ``"groq"``."""

    @property
    @abstractmethod
    def model_display_name(self) -> str:
        """Human-readable model name for display, e.g. ``"qwen3"``, ``"llama-3.3-70b-versatile"``."""


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

_PROVIDER_REGISTRY: dict[str, type[BaseLLMClient]] = {}


def register_provider(name: str, cls: type[BaseLLMClient]) -> None:
    """Register an LLM provider class under *name*.

    Called at import time by each provider module (e.g. ``llm_client.py``,
    ``groq_client.py``).

    Parameters
    ----------
    name : str
        Lowercase provider key (``"ollama"``, ``"groq"``, …).
    cls : type[BaseLLMClient]
        The provider class to register.
    """
    _PROVIDER_REGISTRY[name] = cls


def get_available_providers() -> list[str]:
    """Return a sorted list of registered provider names."""
    return sorted(_PROVIDER_REGISTRY.keys())


def create_llm_client(provider: str, **kwargs: Any) -> BaseLLMClient:
    """Instantiate an LLM client for the given *provider*.

    Parameters
    ----------
    provider : str
        Provider name (must have been registered via ``register_provider``).
    **kwargs
        Provider-specific constructor arguments (``model_name``,
        ``api_key``, ``host``, ``temperature``, ``max_output_tokens``, …).

    Returns
    -------
    BaseLLMClient
        A ready-to-use client instance.

    Raises
    ------
    ValueError
        If *provider* is not registered.
    """
    cls = _PROVIDER_REGISTRY.get(provider)
    if cls is None:
        available = ", ".join(sorted(_PROVIDER_REGISTRY)) or "(none)"
        raise ValueError(
            f"Unknown LLM provider '{provider}'. "
            f"Available providers: {available}"
        )
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Central model catalogue
# ---------------------------------------------------------------------------

SUPPORTED_MODELS: dict[str, list[str]] = {
    "ollama": [
        "qwen3:8b",
        "qwen3",
        "llama3",
        "mistral",
        "phi3",
        "gemma2",
    ],
    "groq": [
        "llama-3.3-70b-versatile",
        "deepseek-r1-distill-llama-70b",
        "openai/gpt-oss-120b",
        "llama-3.1-8b-instant",
    ],
}
