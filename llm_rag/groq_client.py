"""
llm_rag/groq_client.py
======================
Groq LLM provider for the Briefly-LLM GraphRAG pipeline.

Uses the official ``groq`` Python SDK for chat completions against
Groq's cloud-hosted inference endpoints (LPU-powered, ultra-fast).

API Key Resolution
------------------
1. Constructor ``api_key`` argument (highest priority)
2. ``GROQ_API_KEY`` environment variable (fallback)

The Streamlit UI stores the key in ``st.session_state`` only — it is
**never** logged, printed, or written to disk.

Self-Registration
-----------------
Importing this module automatically registers ``"groq"`` in the provider
registry.  No manual wiring is needed.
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

# Lazy import so the project remains importable without the groq package.
try:
    import groq as _groq_sdk
    _GROQ_AVAILABLE = True
except ImportError:
    _groq_sdk = None  # type: ignore[assignment]
    _GROQ_AVAILABLE = False


# ---------------------------------------------------------------------------
# Default settings
# ---------------------------------------------------------------------------

_DEFAULT_MODEL = "llama-3.3-70b-versatile"
_DEFAULT_TEMPERATURE: float = 0.3
_DEFAULT_MAX_TOKENS: int = 4096


class GroqClient(BaseLLMClient):
    """Groq cloud LLM client.

    Parameters
    ----------
    model_name : str
        Groq model identifier.
    api_key : str | None
        Groq API key.  Falls back to the ``GROQ_API_KEY`` env var.
    temperature : float
        Sampling temperature.
    max_output_tokens : int
        Maximum completion tokens.

    Raises
    ------
    ImportError
        If the ``groq`` package is not installed.
    ValueError
        If no API key is available.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        api_key: Optional[str] = None,
        temperature: float = _DEFAULT_TEMPERATURE,
        max_output_tokens: int = _DEFAULT_MAX_TOKENS,
        **kwargs,  # absorb unknown kwargs for factory compatibility
    ) -> None:
        if not _GROQ_AVAILABLE:
            raise ImportError(
                "The 'groq' package is not installed.  "
                "Run: pip install groq"
            )

        resolved_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not resolved_key:
            raise ValueError(
                "Groq API key is required.  "
                "Set the GROQ_API_KEY environment variable or pass it "
                "via the sidebar."
            )

        self._client = _groq_sdk.Groq(api_key=resolved_key)
        self._model_name = model_name
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens

    # ------------------------------------------------------------------
    # BaseLLMClient — simple interface
    # ------------------------------------------------------------------

    def generate(self, prompt: str) -> str:
        """Send *prompt* to Groq and return the generated text."""
        result = self.generate_with_metadata(prompt)
        return result.text

    # ------------------------------------------------------------------
    # BaseLLMClient — rich interface
    # ------------------------------------------------------------------

    def generate_with_metadata(self, prompt: str) -> GenerationResult:
        """Send *prompt* to Groq and return a ``GenerationResult``."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        t_start = time.time()

        try:
            response = self._client.chat.completions.create(
                model=self._model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._temperature,
                max_tokens=self._max_output_tokens,
            )
        except _groq_sdk.AuthenticationError as exc:
            raise RuntimeError(
                "Groq API authentication failed — invalid API key.\n"
                "Check your GROQ_API_KEY or the value entered in the sidebar."
            ) from exc
        except _groq_sdk.RateLimitError as exc:
            raise RuntimeError(
                "Groq API rate limit exceeded.  "
                "Wait a moment and try again, or switch to a different model."
            ) from exc
        except _groq_sdk.APIConnectionError as exc:
            raise RuntimeError(
                "Cannot connect to Groq servers.  "
                "Check your internet connection."
            ) from exc
        except _groq_sdk.APITimeoutError as exc:
            raise RuntimeError(
                "Groq API request timed out.  "
                "The model may be under heavy load — try again shortly."
            ) from exc
        except _groq_sdk.APIStatusError as exc:
            raise RuntimeError(
                f"Groq API error (HTTP {exc.status_code}): {exc.message}"
            ) from exc

        latency = time.time() - t_start

        # Extract text
        text = ""
        finish_reason = ""
        if response.choices:
            choice = response.choices[0]
            text = (choice.message.content or "").strip()
            finish_reason = choice.finish_reason or ""

        if not text:
            raise RuntimeError(
                "Groq returned an empty response.  "
                "The model may have produced no output."
            )

        # Extract token usage
        input_tokens = None
        output_tokens = None
        total_tokens = None
        if response.usage:
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            total_tokens = response.usage.total_tokens

        return GenerationResult(
            text=text,
            provider="groq",
            model=self._model_name,
            latency_seconds=round(latency, 3),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def provider_name(self) -> str:
        return "groq"

    @property
    def model_display_name(self) -> str:
        return self._model_name

    @property
    def model_name(self) -> str:
        """Backward-compatible alias used by ``summarizer.py``."""
        return self._model_name

    def __repr__(self) -> str:
        return f"GroqClient(model='{self._model_name}')"


# ---------------------------------------------------------------------------
# Auto-register on import
# ---------------------------------------------------------------------------
register_provider("groq", GroqClient)
