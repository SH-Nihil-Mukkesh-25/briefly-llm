"""
ui/retrieval_panel.py
=====================
Right-panel tabs for retrieved events, retrieval explanation, and pipeline
statistics.

Design Decision
---------------
Each tab is a standalone render function accepting the relevant slice of
metadata.  This keeps rendering logic isolated and testable.

  • **Events tab** — Ranked event cards with search/filter, score bars, and
    anchor badges.  Uses custom HTML for visual polish beyond ``st.write``.
  • **Explanation tab** — Anchor info, pipeline funnel
    (Retrieved → Deduplicated → Ranked), dedup merges, full ranking table.
  • **Stats tab** — Compact metric grid + latency breakdown + token estimate.
"""

from __future__ import annotations

import streamlit as st


# =====================================================================
# 📋 Events tab
# =====================================================================

def render_events_tab(ranked_event_details: list[dict] | None) -> None:
    """Render the retrieved events tab with ranked event cards."""
    if not ranked_event_details:
        st.info("📋 Submit a query to see retrieved events.")
        return

    # ── Search / filter ──
    search = st.text_input(
        "🔍 Filter events",
        placeholder="Type to filter by trigger, summary, or reason…",
        key="evt_search",
        label_visibility="collapsed",
    )

    filtered = ranked_event_details
    if search:
        q = search.lower()
        filtered = [
            ev
            for ev in ranked_event_details
            if q in ev.get("trigger", "").lower()
            or q in ev.get("summary", "").lower()
            or q in ev.get("reason", "").lower()
            or q in ev.get("event_type", "").lower()
        ]

    if not filtered:
        st.caption("No events match the filter.")
        return

    st.caption(f"Showing {len(filtered)} of {len(ranked_event_details)} events")

    for ev in filtered:
        _render_event_card(ev)


def _render_event_card(ev: dict) -> None:
    """Render a single event as a styled card."""
    rank = ev.get("rank", 0)
    trigger = ev.get("trigger", "Unknown")
    score = ev.get("score", 0)
    reason = ev.get("reason", "")
    time_iso = ev.get("time_iso", "")
    summary = ev.get("summary", "")
    is_anchor = ev.get("is_anchor", False)
    event_type = ev.get("event_type", "")
    score_pct = min(100, int(score * 100))

    anchor_html = (
        '<span class="anchor-badge">ANCHOR</span>' if is_anchor else ""
    )

    meta_parts = []
    if event_type:
        meta_parts.append(event_type)
    meta_parts.append(time_iso if time_iso else "No timestamp")
    if reason:
        meta_parts.append(reason)
    meta_str = " · ".join(meta_parts)

    summary_html = (
        f'<div class="event-card-summary">{summary[:200]}</div>'
        if summary
        else ""
    )

    st.markdown(
        f"""
        <div class="event-card">
            <div class="event-card-header">
                <div>
                    <span class="event-card-rank">{rank}</span>
                    <span class="event-card-trigger">{trigger}</span>
                    {anchor_html}
                </div>
                <span class="event-card-score">{score:.3f}</span>
            </div>
            <div class="event-card-meta">{meta_str}</div>
            {summary_html}
            <div class="score-bar-bg">
                <div class="score-bar-fill" style="width:{score_pct}%"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================================
# 🔍 Explanation tab
# =====================================================================

def render_explanation_tab(explanation: dict | None) -> None:
    """Render the retrieval explanation tab."""
    if not explanation:
        st.info("🔍 Submit a query to see the retrieval explanation.")
        return

    # ── Anchor info ──
    anchor = explanation.get("anchor_event", "")
    anchor_sim = explanation.get("anchor_similarity", 0)
    direction = explanation.get("temporal_direction", "")

    if anchor:
        dir_badge = f" · Direction: **{direction}**" if direction else ""
        st.markdown(
            f"""
            <div class="stat-card" style="margin-bottom:1rem;">
                <div style="font-size:0.7rem;color:#8b949e;text-transform:uppercase;">
                    Anchor Event
                </div>
                <div style="font-size:1rem;font-weight:600;color:#e6edf3;margin:0.2rem 0;">
                    {anchor}
                </div>
                <div style="font-size:0.8rem;color:#58a6ff;">
                    Similarity: {anchor_sim:.3f}{dir_badge}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Pipeline funnel ──
    total_ret = explanation.get("total_retrieved", 0)
    total_ded = explanation.get("total_after_dedup", 0)
    total_rnk = explanation.get("total_after_ranking", 0)

    st.markdown(
        f"""
        <div class="pipeline-funnel">
            <div class="funnel-step">
                <div class="count">{total_ret}</div>
                <div class="step-label">Retrieved</div>
            </div>
            <div class="funnel-arrow">→</div>
            <div class="funnel-step">
                <div class="count">{total_ded}</div>
                <div class="step-label">Deduplicated</div>
            </div>
            <div class="funnel-arrow">→</div>
            <div class="funnel-step">
                <div class="count">{total_rnk}</div>
                <div class="step-label">Ranked</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Dedup merges ──
    merges = explanation.get("dedup_merges", [])
    if merges:
        with st.expander(
            f"🔗 Deduplication Merges ({len(merges)})", expanded=False
        ):
            for merge in merges:
                canonical = merge.get("canonical", "?")
                aliases = merge.get("aliases", [])
                if aliases:
                    st.markdown(
                        f"**{canonical}** ← {', '.join(aliases)}"
                    )

    # ── Ranking details table ──
    ranked = explanation.get("ranked_events", [])
    if ranked:
        st.markdown("##### Ranking Details")

        rows = []
        for ev in ranked[:25]:
            anchor_mark = " ⚓" if ev.get("is_anchor") else ""
            rows.append(
                f"<tr>"
                f"<td>{ev.get('rank', '')}</td>"
                f"<td>{ev.get('trigger', '?')}{anchor_mark}</td>"
                f"<td>{ev.get('score', 0):.3f}</td>"
                f"<td>{ev.get('semantic', 0):.3f}</td>"
                f"<td>{ev.get('graph', 0):.3f}</td>"
                f"<td>{ev.get('reason', '')}</td>"
                f"</tr>"
            )

        st.markdown(
            '<table class="explanation-table">'
            "<thead><tr>"
            "<th>#</th><th>Event</th><th>Score</th>"
            "<th>Semantic</th><th>Graph</th><th>Reason</th>"
            "</tr></thead><tbody>"
            + "\n".join(rows)
            + "</tbody></table>",
            unsafe_allow_html=True,
        )

        if len(ranked) > 25:
            st.caption(f"Showing top 25 of {len(ranked)} ranked events.")


# =====================================================================
# 📊 Statistics tab
# =====================================================================

def render_stats_tab(metadata: dict | None) -> None:
    """Render pipeline statistics tab."""
    if not metadata:
        st.info("📊 Submit a query to see pipeline statistics.")
        return

    # ── Provider + Model badge ──
    provider = metadata.get("provider_name", "")
    model = metadata.get("model_name", "")
    if provider or model:
        badge_parts = []
        if provider:
            badge_parts.append(f"**Provider:** `{provider}`")
        if model:
            badge_parts.append(f"**Model:** `{model}`")
        st.markdown(" · ".join(badge_parts))

    # ── Stats grid ──
    stats = [
        ("Retrieved", metadata.get("total_retrieved", 0), "📥"),
        ("Deduplicated", metadata.get("total_after_dedup", 0), "🔗"),
        ("Ranked", metadata.get("total_after_ranking", 0), "🏆"),
        ("Graph Nodes", metadata.get("num_graph_nodes", 0), "⭕"),
        ("Graph Edges", metadata.get("num_graph_edges", 0), "🔀"),
    ]

    cards_html = '<div class="stats-grid">'
    for label, value, icon in stats:
        cards_html += (
            f'<div class="stat-card">'
            f'<div class="value">{value}</div>'
            f'<div class="label">{icon} {label}</div>'
            f"</div>"
        )
    cards_html += "</div>"
    st.markdown(cards_html, unsafe_allow_html=True)

    # ── Latency breakdown ──
    st.markdown("##### ⏱️ Latency Breakdown")

    ret_lat = metadata.get("retrieval_latency", 0)
    gen_lat = metadata.get("generation_latency", 0)
    total_lat = metadata.get("total_latency", 0)

    lat_cols = st.columns(3)
    with lat_cols[0]:
        st.metric("Retrieval", f"{ret_lat:.2f}s")
    with lat_cols[1]:
        st.metric("Generation", f"{gen_lat:.2f}s")
    with lat_cols[2]:
        st.metric("Total", f"{total_lat:.2f}s")

    # ── Token usage (actual from API, when available) ──
    in_tok = metadata.get("input_tokens")
    out_tok = metadata.get("output_tokens")
    total_tok = metadata.get("total_tokens")

    if in_tok is not None or out_tok is not None:
        st.markdown("##### 🔢 Token Usage")
        tok_cols = st.columns(3)
        with tok_cols[0]:
            st.metric("Input", f"{in_tok:,}" if in_tok is not None else "N/A")
        with tok_cols[1]:
            st.metric("Output", f"{out_tok:,}" if out_tok is not None else "N/A")
        with tok_cols[2]:
            st.metric("Total", f"{total_tok:,}" if total_tok is not None else "N/A")
    else:
        # Fallback: estimated prompt tokens for providers that don't report usage
        prompt = metadata.get("prompt_used", "")
        if prompt:
            word_count = len(prompt.split())
            token_est = int(word_count / 0.75)
            st.markdown(
                f"""
                <div class="stat-card" style="margin-top:0.5rem;">
                    <div class="value">~{token_est:,}</div>
                    <div class="label">📝 Est. Prompt Tokens</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Finish reason ──
    finish = metadata.get("finish_reason", "")
    if finish:
        st.caption(f"Finish reason: `{finish}`")

    # ── Error ──
    error = metadata.get("error", "")
    if error:
        st.error(f"Pipeline error: {error}")

