"""
ui/timeline_view.py
===================
Temporal timeline visualisation using Plotly.

Design Decision
---------------
A scatter-marker chart on a horizontal time axis complements the graph view
by showing temporal ordering at a glance.  Events are coloured by type and
sized by retrieval score.  Anchor events are highlighted with a star marker.

This helps researchers:
  • Quickly identify temporal clusters and gaps
  • See which time periods are most relevant to the query
  • Understand the temporal spread of retrieved evidence
"""

from __future__ import annotations

from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

# ── Colour mapping for common event types ──
_TYPE_COLORS: dict[str, str] = {
    "Natural Disaster": "#ef4444",
    "Conflict": "#f97316",
    "Politics": "#6366f1",
    "Economy": "#10b981",
    "Social": "#06b6d4",
    "Technology": "#8b5cf6",
    "Health": "#ec4899",
    "Crime": "#fb923c",
    "Science": "#14b8a6",
}
_DEFAULT_COLOR = "#58a6ff"


def render_timeline_tab(ranked_events: list[dict] | None) -> None:
    """Render the temporal timeline visualisation tab.

    Parameters
    ----------
    ranked_events : list[dict] | None
        ``PipelineResult.ranked_event_details`` — list of dicts containing
        ``time_iso``, ``trigger``, ``score``, ``event_type``, ``is_anchor``,
        ``summary``, etc.
    """
    if not ranked_events:
        st.info("📅 Submit a query to see the event timeline.")
        return

    timed: list[dict] = []
    untimed: list[dict] = []

    for ev in ranked_events:
        raw_time = ev.get("time_iso", "")
        if raw_time:
            dt = _safe_parse(str(raw_time))
            if dt is not None:
                timed.append({**ev, "_dt": dt})
                continue
        untimed.append(ev)

    if not timed:
        st.warning(
            "No events with valid timestamps were found.  "
            "Showing a ranked list instead."
        )
        _fallback_list(ranked_events)
        return

    timed.sort(key=lambda e: e["_dt"])

    # ── Group by event type for separate traces ──
    groups: dict[str, list[dict]] = {}
    for ev in timed:
        etype = ev.get("event_type", "Other") or "Other"
        groups.setdefault(etype, []).append(ev)

    fig = go.Figure()

    for etype, events in groups.items():
        color = _TYPE_COLORS.get(etype, _DEFAULT_COLOR)

        x_vals = [ev["_dt"] for ev in events]
        triggers = [ev.get("trigger", "?") for ev in events]
        scores = [ev.get("score", 0.5) for ev in events]
        anchors = [ev.get("is_anchor", False) for ev in events]

        hover_texts = [_build_hover(ev) for ev in events]
        sizes = [max(10, min(28, s * 28)) for s in scores]
        symbols = [
            "star" if a else "circle" for a in anchors
        ]

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=[etype] * len(x_vals),
                mode="markers+text",
                name=etype,
                text=triggers,
                textposition="top center",
                textfont=dict(size=9, color="#c9d1d9"),
                hovertext=hover_texts,
                hoverinfo="text",
                marker=dict(
                    size=sizes,
                    color=color,
                    opacity=0.85,
                    symbol=symbols,
                    line=dict(width=1, color="#0d1117"),
                ),
            )
        )

    fig.update_layout(
        plot_bgcolor="#0d1117",
        paper_bgcolor="#0d1117",
        font=dict(
            family="Inter, -apple-system, sans-serif",
            color="#c9d1d9",
            size=11,
        ),
        height=max(250, len(groups) * 85 + 100),
        margin=dict(l=10, r=10, t=30, b=30),
        xaxis=dict(
            title="",
            gridcolor="#21262d",
            linecolor="#30363d",
            tickfont=dict(size=10),
        ),
        yaxis=dict(
            title="",
            gridcolor="#21262d",
            linecolor="#30363d",
            tickfont=dict(size=10),
            categoryorder="array",
            categoryarray=list(groups.keys()),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10),
        ),
        showlegend=True,
        hovermode="closest",
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    if untimed:
        st.caption(
            f"ℹ️ {len(untimed)} event(s) without timestamps are not shown."
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_parse(value: str) -> datetime | None:
    """Parse an ISO timestamp string, returning *None* on failure."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def _build_hover(ev: dict) -> str:
    """Build a rich hover tooltip for an event marker."""
    parts = [f"<b>{ev.get('trigger', '?')}</b>"]
    dt: datetime | None = ev.get("_dt")
    if dt:
        parts.append(f"Time: {dt.strftime('%Y-%m-%d %H:%M')}")
    etype = ev.get("event_type", "")
    if etype:
        parts.append(f"Type: {etype}")
    summary = ev.get("summary", "")
    if summary:
        parts.append(f"Summary: {summary[:130]}")
    score = ev.get("score", 0)
    if score:
        parts.append(f"Score: {score:.3f}")
    if ev.get("is_anchor"):
        parts.append("<b>⚓ Anchor Event</b>")
    return "<br>".join(parts)


def _fallback_list(events: list[dict]) -> None:
    """Simple ordered list when no timestamps are available."""
    for i, ev in enumerate(events[:15], 1):
        trigger = ev.get("trigger", "Unknown")
        summary = ev.get("summary", "")
        score = ev.get("score", 0)
        st.markdown(f"**{i}. {trigger}** — score {score:.3f}")
        if summary:
            st.caption(summary[:200])
