"""
ui/dataset_uploader.py
======================
Handles dataset file upload with pre-validation, chunked progress,
error categorisation, and clear upload-vs-processing distinction.

Why a separate module?
----------------------
The Streamlit ``st.file_uploader`` widget triggers a browser-level
"AxiosError: Network Error" when a file exceeds ``server.maxUploadSize``
because the browser rejects the HTTP request *before* any Python code
runs.  The only reliable fix is **client-side pre-validation**: we check
the file size immediately after the widget returns the ``UploadedFile``
object (which contains metadata even when the actual bytes haven't been
fully transferred), and abort with a friendly message before attempting
to read the payload.

Error taxonomy handled here
---------------------------
1. **File too large** — size > ``server.maxUploadSize`` (checked before read)
2. **Unsupported format** — extension not in allowed list (widget-enforced +
   secondary check)
3. **Empty file** — 0-byte upload
4. **Save failure** — OS/disk error while writing to ``dataset/``
5. **Backend exception** — any unexpected exception during save;
   logged to terminal, friendly message shown in UI

Upload vs. Processing failure
------------------------------
This module only handles the *upload* (receive + save to disk).
Processing failures (extraction, graph construction) are reported
separately by ``components/pipeline_builder.py`` so the user always
knows which of the two phases failed.
"""

from __future__ import annotations

import logging
import os
import traceback
from dataclasses import dataclass

import streamlit as st

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALLOWED_EXTENSIONS = {"parquet", "jsonl"}
DATASET_DIR = "dataset"

# Estimated processing rate: rough MB/s for extraction stage (conservative)
_PROCESSING_RATE_MB_PER_MIN = 10.0


# ---------------------------------------------------------------------------
# Validation result
# ---------------------------------------------------------------------------

@dataclass
class UploadValidation:
    """Result of pre-upload client-side validation."""

    ok: bool
    filename: str = ""
    size_bytes: int = 0
    extension: str = ""
    error: str = ""

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)

    @property
    def estimated_processing_minutes(self) -> float:
        """Very rough estimate: bigger file → more articles → more time."""
        return max(1.0, self.size_mb / _PROCESSING_RATE_MB_PER_MIN)


def _validate(uploaded, max_upload_mb: int) -> UploadValidation:
    """Run pre-flight checks on the UploadedFile object.

    These checks use only metadata (``name``, ``size``) so they work
    even before the bytes are read.
    """
    if uploaded is None:
        return UploadValidation(ok=False, error="No file selected.")

    name: str = uploaded.name or ""
    size_bytes: int = uploaded.size or 0
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""

    if ext not in ALLOWED_EXTENSIONS:
        return UploadValidation(
            ok=False,
            filename=name,
            size_bytes=size_bytes,
            extension=ext,
            error=(
                f"Unsupported file format: **{ext or '(no extension)'}**. "
                f"Please upload a `.parquet` or `.jsonl` file."
            ),
        )

    size_mb = size_bytes / (1024 * 1024)
    if size_mb > max_upload_mb:
        return UploadValidation(
            ok=False,
            filename=name,
            size_bytes=size_bytes,
            extension=ext,
            error=(
                f"Upload failed because the file **{name}** "
                f"({size_mb:.1f} MB) exceeds the configured "
                f"**{max_upload_mb} MB** upload limit. "
                "Reduce the file size or increase `server.maxUploadSize` "
                "in `.streamlit/config.toml`."
            ),
        )

    if size_bytes == 0:
        return UploadValidation(
            ok=False,
            filename=name,
            size_bytes=0,
            extension=ext,
            error=f"The uploaded file **{name}** is empty (0 bytes).",
        )

    return UploadValidation(
        ok=True,
        filename=name,
        size_bytes=size_bytes,
        extension=ext,
    )


def _format_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} B"


def render_dataset_uploader() -> str:
    """Render the dataset upload widget with full validation and progress.

    Returns
    -------
    str
        Absolute path to the saved dataset file, or empty string if no
        file has been successfully uploaded yet.
    """
    max_upload_mb: int = st.config.get_option("server.maxUploadSize")

    uploaded = st.file_uploader(
        "Upload a Parquet or JSONL dataset",
        type=list(ALLOWED_EXTENSIONS),
        help=(
            f"CC-News Parquet or any JSONL file with `title` and `text` "
            f"fields. **Limit {max_upload_mb} MB per file.**"
        ),
    )

    if uploaded is None:
        return ""

    # ── Pre-flight validation ──────────────────────────────────────────
    validation = _validate(uploaded, max_upload_mb)

    if not validation.ok:
        # Log full detail to terminal; show friendly message in UI
        logger.warning("Dataset upload rejected: %s", validation.error)
        st.error(validation.error, icon="🚫")
        return ""

    # ── Validation checklist ───────────────────────────────────────────
    est_min = validation.estimated_processing_minutes
    est_str = (
        f"~{est_min:.0f} min"
        if est_min < 60
        else f"~{est_min / 60:.1f} hr"
    )

    st.markdown(
        f"""
        <div style="
            background:#161b22;border:1px solid #30363d;border-radius:8px;
            padding:0.75rem 1rem;margin:0.5rem 0;font-size:0.85rem;
        ">
        ✅ &nbsp;<b>File type:</b> <code>.{validation.extension}</code>
        &nbsp;&nbsp;
        ✅ &nbsp;<b>File size:</b> {_format_size(validation.size_bytes)}
        &nbsp;&nbsp;
        🕐 &nbsp;<b>Est. processing:</b> {est_str}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Save with progress ─────────────────────────────────────────────
    # Only save if we haven't already saved this exact file this session
    saved_key = f"_uploaded_path_{uploaded.name}_{uploaded.size}"
    if saved_key in st.session_state:
        saved_path = st.session_state[saved_key]
        if os.path.exists(saved_path):
            st.success(
                f"✅ **Upload successful** — saved to `{saved_path}`",
                icon="📂",
            )
            return saved_path

    progress_bar = st.progress(0, text="Uploading…")

    try:
        os.makedirs(DATASET_DIR, exist_ok=True)
        save_path = os.path.join(DATASET_DIR, uploaded.name)

        # Read in chunks to show progress (Streamlit UploadedFile is BytesIO)
        total = uploaded.size
        chunk_size = max(1024 * 512, total // 20)  # ~5% increments, min 512 KB
        written = 0

        uploaded.seek(0)
        with open(save_path, "wb") as f:
            while True:
                chunk = uploaded.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
                pct = min(int(written / total * 100), 99)
                progress_bar.progress(pct, text=f"Uploading… {pct}%")

        progress_bar.progress(100, text="Upload complete!")

    except OSError as exc:
        progress_bar.empty()
        err_msg = f"Failed to save `{uploaded.name}` to disk."
        logger.error("%s\n%s", err_msg, traceback.format_exc())
        st.error(
            f"**Upload failed** — {err_msg}\n\n"
            "Check that the application has write permission to the "
            f"`{DATASET_DIR}/` directory.",
            icon="💾",
        )
        return ""

    except Exception as exc:  # noqa: BLE001
        progress_bar.empty()
        logger.error(
            "Unexpected error saving uploaded dataset:\n%s",
            traceback.format_exc(),
        )
        st.error(
            "**Upload failed** — The server encountered an unexpected error "
            "while saving the file. The full error has been logged to the "
            "terminal.",
            icon="⚠️",
        )
        return ""

    # ── Success ────────────────────────────────────────────────────────
    st.session_state[saved_key] = save_path
    st.success(
        f"✅ **Upload successful** — `{uploaded.name}` "
        f"({_format_size(validation.size_bytes)}) saved to `{save_path}`.\n\n"
        "You can now click **🚀 Build Knowledge Graph** to start processing.",
        icon="📂",
    )
    return save_path
