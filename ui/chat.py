"""
ui/chat.py
==========
Chat interface using Streamlit's native ``st.chat_message`` component.

Design Decision
---------------
``st.chat_message()`` provides native scrolling, consistent dark-theme
styling, avatar support, and accessibility out of the box.  We avoid
hand-rolled CSS chat bubbles which are fragile across Streamlit versions.

Each assistant message optionally exposes:
  • A *Retrieved Context* expander showing the top events + source sentences
  • A *Prompt Sent to LLM* expander showing the full prompt (for debugging)
  • Timing and model metadata as a caption
"""

from __future__ import annotations

import streamlit as st


def render_chat_history(
    messages: list[dict],
    *,
    show_prompt: bool = False,
    show_explanation: bool = True,
) -> None:
    """Render the full chat history using Streamlit's chat components.

    Parameters
    ----------
    messages : list[dict]
        ``st.session_state.messages`` — each dict has keys
        ``role`` (``"user"`` | ``"assistant"``), ``content`` (str),
        and optionally ``metadata`` (dict) for assistant messages.
    show_prompt : bool
        Whether to show the "Prompt Sent to LLM" expander.
    show_explanation : bool
        Whether to show the "Retrieved Context" expander.
    """
    for msg in messages:
        avatar = "🧑‍🔬" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and "metadata" in msg:
                _render_assistant_extras(
                    msg["metadata"],
                    show_prompt=show_prompt,
                    show_explanation=show_explanation,
                )


def _render_assistant_extras(
    metadata: dict,
    *,
    show_prompt: bool,
    show_explanation: bool,
) -> None:
    """Render timing caption and expandable sections inside an assistant bubble."""

    # ── Timing caption ──
    ret_lat = metadata.get("retrieval_latency", 0)
    gen_lat = metadata.get("generation_latency", 0)
    total_lat = metadata.get("total_latency", 0)
    model = metadata.get("model_name", "")
    n_events = metadata.get("total_after_ranking", 0)

    parts: list[str] = []
    if total_lat > 0:
        parts.append(f"⏱️ {total_lat:.1f}s total")
    if ret_lat > 0 and gen_lat > 0:
        parts.append(f"(retrieval {ret_lat:.1f}s · generation {gen_lat:.1f}s)")
    if n_events:
        parts.append(f"· {n_events} events")
    if model:
        parts.append(f"· `{model}`")
    if parts:
        st.caption(" ".join(parts))

    # ── Retrieved Context expander ──
    ranked_events = metadata.get("ranked_events", [])
    if ranked_events and show_explanation:
        with st.expander(
            f"📋 Retrieved Context — {len(ranked_events)} events",
            expanded=False,
        ):
            for ev in ranked_events[:12]:
                trigger = ev.get("trigger", "Unknown")
                summary = ev.get("summary", "")
                time_iso = ev.get("time_iso", "")
                original = ev.get("original_sentence", "")
                is_anchor = ev.get("is_anchor", False)

                header = f"**{trigger}**"
                if is_anchor:
                    header += " ⚓"
                if time_iso:
                    header += f" · `{time_iso}`"
                st.markdown(header)

                if summary:
                    st.caption(summary[:250])
                if original:
                    st.markdown(
                        f'<span style="font-size:0.75rem;color:#8b949e;">'
                        f'"{original[:200]}"</span>',
                        unsafe_allow_html=True,
                    )
                st.markdown("---")

            remaining = len(ranked_events) - 12
            if remaining > 0:
                st.caption(f"… and {remaining} more event(s).")

    # ── Prompt expander ──
    prompt = metadata.get("prompt_used", "")
    if prompt and show_prompt:
        with st.expander("🔧 Prompt Sent to LLM", expanded=False):
            st.code(prompt, language="text")
