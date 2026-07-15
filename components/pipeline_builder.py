"""
components/pipeline_builder.py
==============================
Orchestrates the full GraphRAG pipeline from raw dataset → knowledge graph,
designed to be driven by the Streamlit UI.

This module provides:
  1. ``check_pipeline_status()`` — inspect which artefacts exist and which
     stages need to run.
  2. ``PipelineStage`` — enum describing each stage.
  3. ``IngestionMode`` — enum for ``LOCAL`` vs ``GDELT``.
  4. ``run_full_build()`` — generator that yields progress updates as it
     executes each required stage via subprocess.

All heavyweight work is delegated to the existing CLI scripts
(``run_full_pipeline.py``, ``temporal_graph/run_graph_pipeline.py``)
via subprocess, so the Streamlit process stays responsive and the
existing backend is 100 % reused.

Architecture
------------
::

    IngestionMode.LOCAL                   IngestionMode.GDELT
        │                                      │
        ▼                                      ▼
    LocalDatasetProvider              GDELTIngestionProvider
        │                                      │
        └──────────────┬───────────────────────┘
                       ▼
    run_full_pipeline.py  (--local_dataset  OR  --query)
        │
        ▼  Shared preprocessing → extraction → embedding
    outputs/events.jsonl
        │
        ▼  temporal_graph/run_graph_pipeline.py
    outputs/nx_temporal_event_graph.json
        │
        ▼  (Streamlit app)
    Ready for Question Answering
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Generator


# ---------------------------------------------------------------------------
# Artefact paths (mirror the CLI scripts)
# ---------------------------------------------------------------------------

PROCESSED_ARTICLES_PATH = "data/processed/processed_articles.jsonl"
EVENTS_OUTPUT_PATH = "outputs/events.jsonl"
FULL_PIPELINE_OUTPUT_PATH = "outputs/full_pipeline.jsonl"
GRAPH_OUTPUT_PATH = "outputs/nx_temporal_event_graph.json"


# ---------------------------------------------------------------------------
# Ingestion mode
# ---------------------------------------------------------------------------

class IngestionMode(str, Enum):
    """How articles enter the pipeline."""

    LOCAL = "local"      # uploaded / pre-existing dataset
    GDELT = "gdelt"      # fetch from GDELT v2 API


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

class PipelineStage(str, Enum):
    """Ordered stages of the full GraphRAG build pipeline."""

    DATASET = "dataset"
    EXTRACTION = "extraction"        # run_full_pipeline.py
    GRAPH_CONSTRUCTION = "graph"     # temporal_graph/run_graph_pipeline.py


# ---------------------------------------------------------------------------
# Status check
# ---------------------------------------------------------------------------

@dataclass
class StageStatus:
    """Status of a single pipeline stage."""

    stage: PipelineStage
    label: str
    artefact_path: str
    exists: bool
    description: str


@dataclass
class PipelineStatus:
    """Complete pipeline readiness report."""

    stages: list[StageStatus] = field(default_factory=list)
    ready: bool = False
    next_stage: PipelineStage | None = None
    dataset_path: str = ""


def _find_dataset() -> str:
    """Search for any uploadable / pre-existing dataset.

    Scans ``dataset/`` for any ``.parquet`` or ``.jsonl`` file,
    then falls back to ``data/raw/raw_articles.jsonl``.
    Returns the first path found, or empty string.
    """
    # 1. Check dataset/ dir for any supported file (handles user uploads
    #    with arbitrary filenames like "my_data.parquet")
    for pattern in ("dataset/*.parquet", "dataset/*.jsonl"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]

    # 2. Fallback: previously cached raw articles
    if os.path.exists("data/raw/raw_articles.jsonl"):
        return "data/raw/raw_articles.jsonl"

    return ""


def check_pipeline_status() -> PipelineStatus:
    """Inspect the filesystem and return a ``PipelineStatus``.

    This never loads heavy ML models — it just checks ``os.path.exists``.
    """
    dataset_path = _find_dataset()

    stages = [
        StageStatus(
            stage=PipelineStage.DATASET,
            label="Dataset",
            artefact_path=dataset_path or "dataset/*.parquet",
            exists=bool(dataset_path),
            description=(
                "A news dataset (Parquet, JSONL, or raw articles) is required "
                "as input to the extraction pipeline."
            ),
        ),
        StageStatus(
            stage=PipelineStage.EXTRACTION,
            label="Extraction & Embedding",
            artefact_path=EVENTS_OUTPUT_PATH,
            exists=os.path.exists(EVENTS_OUTPUT_PATH),
            description=(
                "Ingestion → Preprocessing → NER → Event Detection → "
                "Summarisation → Embedding generation → events.jsonl"
            ),
        ),
        StageStatus(
            stage=PipelineStage.GRAPH_CONSTRUCTION,
            label="Graph Construction",
            artefact_path=GRAPH_OUTPUT_PATH,
            exists=os.path.exists(GRAPH_OUTPUT_PATH),
            description=(
                "Build the temporal event graph (NetworkX) from events.jsonl. "
                "Creates entity nodes, event nodes, and temporal edges."
            ),
        ),
    ]

    # Find first missing stage
    next_stage = None
    for s in stages:
        if not s.exists:
            next_stage = s.stage
            break

    ready = all(s.exists for s in stages)

    return PipelineStatus(
        stages=stages,
        ready=ready,
        next_stage=next_stage,
        dataset_path=dataset_path,
    )


# ---------------------------------------------------------------------------
# Build progress updates
# ---------------------------------------------------------------------------

@dataclass
class BuildProgress:
    """Yielded by ``run_full_build()`` to report progress."""

    stage: PipelineStage
    stage_label: str
    status: str          # "running", "done", "error", "skipped"
    message: str = ""
    log_line: str = ""   # single line of subprocess output


# ---------------------------------------------------------------------------
# Full build orchestrator
# ---------------------------------------------------------------------------

def run_full_build(
    *,
    ingestion_mode: IngestionMode = IngestionMode.GDELT,
    dataset_path: str = "",
    max_records: int = 5,
    query: str = "earthquake sourcelang:English",
    force_rebuild: bool = False,
) -> Generator[BuildProgress, None, bool]:
    """Execute all missing pipeline stages in order.

    Yields ``BuildProgress`` objects so the Streamlit UI can update live.
    Returns ``True`` on overall success, ``False`` on failure.

    Parameters
    ----------
    ingestion_mode : IngestionMode
        Explicit ingestion mode.  ``LOCAL`` = use *dataset_path*, never
        contact GDELT.  ``GDELT`` = fetch from the GDELT API.
    dataset_path : str
        Path to a local Parquet/JSONL dataset.  Required when
        *ingestion_mode* is ``LOCAL``.
    max_records : int
        Maximum articles to process.
    query : str
        GDELT query (only used when *ingestion_mode* is ``GDELT``).
    force_rebuild : bool
        Re-run all stages even if artefacts already exist.
    """
    python = sys.executable

    # ── Stage 1: Extraction & Embedding ──────────────────────────────
    events_exist = os.path.exists(EVENTS_OUTPUT_PATH) and not force_rebuild

    if events_exist:
        yield BuildProgress(
            stage=PipelineStage.EXTRACTION,
            stage_label="Extraction & Embedding",
            status="skipped",
            message=f"events.jsonl already exists ({EVENTS_OUTPUT_PATH})",
        )
    else:
        mode_label = (
            f"Local Dataset → {dataset_path}"
            if ingestion_mode == IngestionMode.LOCAL
            else f"GDELT API → {query}"
        )
        yield BuildProgress(
            stage=PipelineStage.EXTRACTION,
            stage_label="Extraction & Embedding",
            status="running",
            message=f"Ingestion mode: {mode_label}",
        )

        cmd = [python, "run_full_pipeline.py", "--max_records", str(max_records)]

        if ingestion_mode == IngestionMode.LOCAL:
            if not dataset_path:
                yield BuildProgress(
                    stage=PipelineStage.EXTRACTION,
                    stage_label="Extraction & Embedding",
                    status="error",
                    message=(
                        "Ingestion mode is 'Local Dataset' but no dataset "
                        "path was provided.  Upload a dataset first."
                    ),
                )
                return False
            cmd.extend(["--local_dataset", dataset_path])
        else:
            # GDELT mode — pass the query, do NOT pass --local_dataset
            cmd.extend(["--query", query])

        success = yield from _run_subprocess(
            cmd, PipelineStage.EXTRACTION, "Extraction & Embedding"
        )

        if not success:
            return False

        yield BuildProgress(
            stage=PipelineStage.EXTRACTION,
            stage_label="Extraction & Embedding",
            status="done",
            message="events.jsonl generated successfully.",
        )

    # ── Stage 2: Graph Construction ──────────────────────────────────
    graph_exists = os.path.exists(GRAPH_OUTPUT_PATH) and not force_rebuild

    if graph_exists:
        yield BuildProgress(
            stage=PipelineStage.GRAPH_CONSTRUCTION,
            stage_label="Graph Construction",
            status="skipped",
            message=f"Graph already exists ({GRAPH_OUTPUT_PATH})",
        )
    else:
        # Pre-check: events.jsonl must exist before graph construction
        if not os.path.exists(EVENTS_OUTPUT_PATH):
            yield BuildProgress(
                stage=PipelineStage.GRAPH_CONSTRUCTION,
                stage_label="Graph Construction",
                status="error",
                message=(
                    "Cannot build graph: events.jsonl is missing. "
                    "The extraction stage may have failed."
                ),
            )
            return False

        yield BuildProgress(
            stage=PipelineStage.GRAPH_CONSTRUCTION,
            stage_label="Graph Construction",
            status="running",
            message="Building temporal event graph from events.jsonl…",
        )

        cmd = [python, "temporal_graph/run_graph_pipeline.py"]

        success = yield from _run_subprocess(
            cmd, PipelineStage.GRAPH_CONSTRUCTION, "Graph Construction"
        )

        if not success:
            return False

        yield BuildProgress(
            stage=PipelineStage.GRAPH_CONSTRUCTION,
            stage_label="Graph Construction",
            status="done",
            message="Temporal knowledge graph built successfully.",
        )

    return True


# ---------------------------------------------------------------------------
# Subprocess helper
# ---------------------------------------------------------------------------

def _run_subprocess(
    cmd: list[str],
    stage: PipelineStage,
    stage_label: str,
) -> Generator[BuildProgress, None, bool]:
    """Run *cmd* as a subprocess, yielding log lines.

    Returns ``True`` on success (exit code 0), ``False`` on failure.
    """
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )
    except Exception as exc:
        yield BuildProgress(
            stage=stage,
            stage_label=stage_label,
            status="error",
            message=f"Failed to start process: {exc}",
        )
        return False

    for line in process.stdout:  # type: ignore[union-attr]
        yield BuildProgress(
            stage=stage,
            stage_label=stage_label,
            status="running",
            log_line=line,
        )

    process.wait()

    if process.returncode != 0:
        yield BuildProgress(
            stage=stage,
            stage_label=stage_label,
            status="error",
            message=f"{stage_label} failed (exit code {process.returncode}).",
        )
        return False

    return True
