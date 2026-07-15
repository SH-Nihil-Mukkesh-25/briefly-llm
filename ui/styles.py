"""
ui/styles.py
============
Custom CSS for the GraphRAG Research Assistant.

Design Decision
---------------
We minimise CSS overrides to avoid breaking Streamlit internals across versions.
Focus areas:
  1. Custom classes for our own HTML (event cards, stat cards, welcome screen)
  2. Subtle enhancement of native Streamlit elements (tabs, sidebar)
  3. Consistent typography via Google Fonts (Inter)

Streamlit's dark theme (set in .streamlit/config.toml) handles the base palette.
We add visual polish — gradients, glassmorphism, micro-animations — on top.
"""

from __future__ import annotations


def get_css() -> str:
    """Return the complete CSS stylesheet as a ``<style>`` block."""
    return """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global ── */
.stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* ── Application Header ── */
.app-header {
    text-align: center;
    padding: 0.8rem 0 0.4rem 0;
}
.app-header h1 {
    background: linear-gradient(135deg, #6366f1 0%, #818cf8 40%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 1.75rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}
.app-header p {
    color: #8b949e;
    font-size: 0.82rem;
    margin: 0.2rem 0 0 0;
}

/* ── Welcome Screen ── */
.welcome-container {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem 1rem;
    max-width: 720px;
    margin: 0 auto;
}
.welcome-title {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6366f1, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
}
.welcome-subtitle {
    color: #8b949e;
    font-size: 0.95rem;
    margin-bottom: 2rem;
    line-height: 1.65;
}
.welcome-features {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.9rem;
    margin-bottom: 2.2rem;
}
.welcome-feature {
    background: rgba(99, 102, 241, 0.07);
    border: 1px solid rgba(99, 102, 241, 0.15);
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.welcome-feature:hover {
    border-color: rgba(99, 102, 241, 0.35);
    transform: translateY(-2px);
}
.welcome-feature .icon { font-size: 1.5rem; margin-bottom: 0.4rem; }
.welcome-feature .label { font-size: 0.82rem; font-weight: 500; color: #c9d1d9; }
.welcome-examples-title {
    color: #c9d1d9;
    font-size: 0.88rem;
    font-weight: 600;
    margin-bottom: 0.8rem;
}

/* ── Event Cards ── */
.event-card {
    background: rgba(22, 27, 34, 0.8);
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.55rem;
    transition: border-color 0.15s ease, background 0.15s ease;
}
.event-card:hover {
    border-color: #58a6ff;
    background: rgba(22, 27, 34, 1);
}
.event-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.25rem;
}
.event-card-rank {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px; height: 22px;
    border-radius: 6px;
    background: #6366f1;
    color: #fff;
    font-size: 0.68rem;
    font-weight: 700;
    margin-right: 0.45rem;
    flex-shrink: 0;
}
.event-card-trigger { font-weight: 600; color: #e6edf3; font-size: 0.88rem; }
.event-card-score {
    font-size: 0.72rem; font-weight: 600; color: #58a6ff;
    background: rgba(88, 166, 255, 0.1);
    padding: 0.12rem 0.45rem;
    border-radius: 12px;
    flex-shrink: 0;
}
.event-card-meta { font-size: 0.72rem; color: #8b949e; margin-top: 0.2rem; }
.event-card-summary {
    font-size: 0.78rem; color: #c9d1d9;
    margin-top: 0.25rem; line-height: 1.45;
}

/* ── Score Bar ── */
.score-bar-bg { background: #21262d; border-radius: 4px; height: 4px; width: 100%; margin-top: 0.3rem; }
.score-bar-fill { height: 4px; border-radius: 4px; background: linear-gradient(90deg, #6366f1, #58a6ff); }

/* ── Anchor Badge ── */
.anchor-badge {
    display: inline-block;
    background: rgba(240, 136, 62, 0.15);
    color: #f0883e;
    font-size: 0.6rem;
    font-weight: 700;
    padding: 0.08rem 0.35rem;
    border-radius: 4px;
    margin-left: 0.4rem;
    letter-spacing: 0.5px;
}

/* ── Stats Cards ── */
.stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(95px, 1fr));
    gap: 0.45rem;
    margin: 0.5rem 0;
}
.stat-card {
    background: rgba(22, 27, 34, 0.8);
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 0.7rem;
    text-align: center;
}
.stat-card .value { font-size: 1.25rem; font-weight: 700; color: #e6edf3; }
.stat-card .label {
    font-size: 0.65rem; color: #8b949e;
    margin-top: 0.12rem;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}

/* ── Pipeline Funnel ── */
.pipeline-funnel {
    display: flex; align-items: center; justify-content: center;
    gap: 0.5rem; padding: 0.8rem 0;
    flex-wrap: wrap;
}
.funnel-step {
    text-align: center;
    background: rgba(22, 27, 34, 0.8);
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 0.55rem 0.9rem;
    min-width: 75px;
}
.funnel-step .count { font-size: 1.15rem; font-weight: 700; color: #58a6ff; }
.funnel-step .step-label { font-size: 0.6rem; color: #8b949e; text-transform: uppercase; }
.funnel-arrow { color: #484f58; font-size: 1.1rem; }

/* ── Explanation Table ── */
.explanation-table { width: 100%; border-collapse: collapse; font-size: 0.78rem; }
.explanation-table th {
    text-align: left; color: #8b949e; font-weight: 600;
    padding: 0.35rem 0.45rem;
    border-bottom: 1px solid #30363d;
    font-size: 0.68rem;
    text-transform: uppercase;
}
.explanation-table td {
    padding: 0.3rem 0.45rem;
    color: #c9d1d9;
    border-bottom: 1px solid rgba(48, 54, 61, 0.4);
}
.explanation-table tr:hover td { background: rgba(88, 166, 255, 0.04); }

/* ── Sidebar Enhancements ── */
.sidebar-section-title {
    font-size: 0.68rem; font-weight: 600; color: #8b949e;
    text-transform: uppercase; letter-spacing: 0.8px;
    margin: 1rem 0 0.4rem 0;
}

/* ── Graph Container ── */
.graph-container {
    border: 1px solid #30363d;
    border-radius: 10px;
    overflow: hidden;
    background: #0d1117;
}

/* ── Tab tweaks ── */
.stTabs [data-baseweb="tab-list"] { gap: 2px; }
.stTabs [data-baseweb="tab"] { font-size: 0.78rem; font-weight: 500; padding: 0.45rem 0.85rem; }

/* ── Chat font sizing ── */
[data-testid="stChatMessageContent"] { font-size: 0.9rem; }

/* ── Tighter spacing ── */
.block-container { padding-top: 1rem; padding-bottom: 1rem; }

/* ── Hide default Streamlit chrome ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
"""
