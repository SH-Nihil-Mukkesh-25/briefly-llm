"""
build_matres_dated_events.py
============================
Creates a dated event-relation dataset by joining MATRES temporal-relation
labels with Document Creation Time (DCT) dates from their original TimeML
source documents (TempEval3 corpus).

Usage
-----
    python build_matres_dated_events.py

No arguments required — all paths have sensible defaults.

Output
------
    matres_data/matres_dated_events.jsonl

Each line is a JSON object with fields:
    section, date, docid, verb1, verb2, eiid1, eiid2, relation
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration — all defaults, no hard-coded internal paths
# ---------------------------------------------------------------------------

WORK_DIR = Path(__file__).parent / "matres_data"

MATRES_REPO_URL = "https://github.com/CogComp/MATRES.git"
MATRES_REPO_DIR = WORK_DIR / "MATRES"

TEMPEVAL_REPO_URL = "https://github.com/qiangning/StructTempRel-EMNLP17.git"
TEMPEVAL_REPO_DIR = WORK_DIR / "StructTempRel-EMNLP17"

OUTPUT_FILE = WORK_DIR / "matres_dated_events.jsonl"

# MATRES section definitions: (label, relative path inside MATRES repo)
# Files live at the repo root — no subdirectory prefix needed.
MATRES_SECTIONS = [
    ("TimeBank",  "timebank.txt"),
    ("AQUAINT",   "aquaint.txt"),
    ("Platinum",  "platinum.txt"),
]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1 — Clone repositories (shallow, depth=1)
# ---------------------------------------------------------------------------

def _enable_longpaths_globally() -> None:
    """Enable Git long-path support system-wide (safe no-op on non-Windows)."""
    result = subprocess.run(
        ["git", "config", "--global", "core.longpaths", "true"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        log.info("git core.longpaths=true enabled globally.")
    else:
        log.warning("Could not set core.longpaths globally: %s", result.stderr.strip())


def _git_clone(url: str, dest: Path) -> None:
    """Shallow-clone *url* into *dest* with long-path support.  Raises on git failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    # -c core.longpaths=true handles Windows 260-char MAX_PATH limit.
    cmd = [
        "git", "clone",
        "-c", "core.longpaths=true",
        "--depth", "1",
        url, str(dest),
    ]
    log.info("Cloning %s → %s", url, dest)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"git clone failed for {url}:\n"
            f"  stdout: {result.stdout.strip()}\n"
            f"  stderr: {result.stderr.strip()}"
        )
    log.info("Clone complete: %s", dest)


def _is_repo_healthy(path: Path) -> bool:
    """
    Return True if *path* is a complete, checked-out git repo.
    A shallow clone that hit a checkout error leaves the worktree dirty;
    `git status --porcelain` output (beyond untracked files) flags this.
    We use a simpler heuristic: verify that `git rev-parse HEAD` succeeds
    inside the directory, which fails for a corrupted/empty checkout.
    """
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True, text=True,
    )
    return result.returncode == 0


def _remove_dir(path: Path) -> None:
    """Recursively remove *path* using Python stdlib (no rmtree on read-only files)."""
    import shutil
    import stat

    def _on_error(func, fpath, exc_info):
        # On Windows .git objects are read-only — chmod and retry.
        os.chmod(fpath, stat.S_IWRITE)
        func(fpath)

    shutil.rmtree(str(path), onerror=_on_error)
    log.info("Removed incomplete clone: %s", path)


def ensure_repos() -> None:
    """Clone both repos if not already present (or wipe + re-clone if checkout is broken)."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # Enable long-path support before any clone attempt.
    _enable_longpaths_globally()

    for label, repo_url, repo_dir in [
        ("MATRES",     MATRES_REPO_URL,    MATRES_REPO_DIR),
        ("TempEval3",  TEMPEVAL_REPO_URL,  TEMPEVAL_REPO_DIR),
    ]:
        if repo_dir.exists():
            if _is_repo_healthy(repo_dir):
                log.info("%s repo already present and healthy, skipping clone.", label)
            else:
                log.warning(
                    "%s repo exists but checkout is broken — wiping and re-cloning.", label
                )
                _remove_dir(repo_dir)
                _git_clone(repo_url, repo_dir)
        else:
            _git_clone(repo_url, repo_dir)


# ---------------------------------------------------------------------------
# Step 2 — Auto-discover TimeML files and build docid → filepath index
# ---------------------------------------------------------------------------

def build_docid_index(repo_root: Path) -> dict[str, Path]:
    """
    Recursively walk *repo_root*, collect every .tml and .xml file, and
    return a mapping from doc-id (filename without extension, lowercased)
    to its full Path.

    If two files share the same stem, the last one wins and a warning is
    emitted — this is uncommon in TempEval3 but not impossible.
    """
    index: dict[str, Path] = {}
    total = 0

    for dirpath, _dirs, filenames in os.walk(repo_root):
        for fname in filenames:
            suffix = Path(fname).suffix.lower()
            if suffix not in (".tml", ".xml"):
                continue
            stem = Path(fname).stem.lower()
            full = Path(dirpath) / fname
            if stem in index:
                log.warning(
                    "Duplicate doc-id stem '%s': overwriting\n  old=%s\n  new=%s",
                    stem, index[stem], full,
                )
            index[stem] = full
            total += 1

    log.info("Discovery complete: %d TimeML/XML files found under %s", total, repo_root)

    # Sanity-check: print 3–5 sample entries
    samples = list(index.items())[:5]
    log.info("Sample index entries (%d shown):", len(samples))
    for stem, path in samples:
        log.info("  %-35s → %s", stem, path)

    return index


# ---------------------------------------------------------------------------
# Step 3 — Extract DCT date from a TimeML file
# ---------------------------------------------------------------------------

# Regex fallback: matches value="..." anywhere on the same tag as
# functionInDocument="CREATION_TIME" (attribute order-independent)
_DCT_REGEX = re.compile(
    r'<TIMEX3\b[^>]*functionInDocument=["\']CREATION_TIME["\'][^>]*value=["\']([^"\']+)["\']'
    r'|<TIMEX3\b[^>]*value=["\']([^"\']+)["\'][^>]*functionInDocument=["\']CREATION_TIME["\']',
    re.IGNORECASE,
)


def _extract_dct_xml(path: Path) -> Optional[str]:
    """Primary: parse as XML, find TIMEX3 with functionInDocument=CREATION_TIME."""
    try:
        tree = ET.parse(str(path))
        root = tree.getroot()
        # TimeML files may have a namespace or none — search both ways
        for elem in root.iter():
            # strip namespace prefix if present
            tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
            if tag.upper() == "TIMEX3":
                fid = elem.get("functionInDocument", "")
                if fid.upper() == "CREATION_TIME":
                    value = elem.get("value")
                    if value:
                        return value
    except ET.ParseError:
        return None  # caller will try regex fallback
    return None


def _extract_dct_regex(path: Path) -> Optional[str]:
    """Fallback: raw text regex search for CREATION_TIME value attribute."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        log.warning("Cannot read %s: %s", path, exc)
        return None

    m = _DCT_REGEX.search(text)
    if m:
        # one of the two capture groups will be non-None
        return m.group(1) or m.group(2)
    return None


def extract_dct(path: Path) -> Optional[str]:
    """
    Extract Document Creation Time from a TimeML file.
    Tries XML parse first; falls back to regex on parse error.
    Returns None (not an exception) if both methods fail.
    """
    date = _extract_dct_xml(path)
    if date is not None:
        return date

    # XML failed — try regex
    date = _extract_dct_regex(path)
    if date is not None:
        log.debug("DCT extracted via regex fallback: %s", path.name)
        return date

    log.warning("Could not extract DCT from: %s", path)
    return None


# ---------------------------------------------------------------------------
# Step 4 — Parse MATRES relation files
# ---------------------------------------------------------------------------

def parse_matres_file(path: Path, section: str) -> list[dict]:
    """
    Parse a MATRES relation file (space/tab-separated, no header).
    Expected columns: docid, verb1, verb2, eiid1, eiid2, relation
    Returns a list of dicts, one per row.
    """
    rows: list[dict] = []
    if not path.exists():
        log.error("MATRES file not found: %s", path)
        return rows

    with path.open(encoding="utf-8", errors="replace") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            # Files use whitespace (tabs or multiple spaces) as delimiter
            parts = line.split()
            if len(parts) < 6:
                log.warning(
                    "[%s] Line %d has only %d columns (expected ≥6), skipping: %r",
                    section, lineno, len(parts), line,
                )
                continue
            rows.append({
                "section":  section,
                "docid":    parts[0],
                "verb1":    parts[1],
                "verb2":    parts[2],
                "eiid1":    parts[3],
                "eiid2":    parts[4],
                "relation": parts[5],
            })

    log.info("[%s] Parsed %d relation rows from %s", section, len(rows), path.name)
    return rows


# ---------------------------------------------------------------------------
# Step 5+6 — Join and write JSONL
# ---------------------------------------------------------------------------

def build_date_index(
    docid_to_path: dict[str, Path]
) -> dict[str, Optional[str]]:
    """
    For every file in the discovery index, extract its DCT date.
    Returns docid → date (or None).
    """
    date_index: dict[str, Optional[str]] = {}
    for docid, path in docid_to_path.items():
        date_index[docid] = extract_dct(path)
    log.info(
        "Date extraction done: %d/%d files have a DCT date.",
        sum(1 for v in date_index.values() if v),
        len(date_index),
    )
    return date_index


def write_jsonl(
    all_rows: list[dict],
    date_index: dict[str, Optional[str]],
    output_path: Path,
) -> None:
    """
    Join each MATRES row with its DCT date and write to JSONL.
    The docid in MATRES files may carry an extension like '.tml' — we strip
    it before lookup so the match is robust.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8") as out:
        for row in all_rows:
            raw_docid = row["docid"]
            # Normalise: strip extension + lowercase to match our index keys
            lookup_key = Path(raw_docid).stem.lower()
            date = date_index.get(lookup_key)  # None if not found at all

            record = {
                "section":  row["section"],
                "date":     date,
                "docid":    raw_docid,
                "verb1":    row["verb1"],
                "verb2":    row["verb2"],
                "eiid1":    row["eiid1"],
                "eiid2":    row["eiid2"],
                "relation": row["relation"],
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    log.info("Wrote %d records to %s", written, output_path)


# ---------------------------------------------------------------------------
# Step 7 — Summary with per-section stats and warnings
# ---------------------------------------------------------------------------

def print_summary(all_rows: list[dict], date_index: dict[str, Optional[str]]) -> None:
    """Print dataset coverage summary and warn on weak sections."""
    print("\n" + "=" * 60)
    print("  MATRES Dated-Events Dataset — Build Summary")
    print("=" * 60)

    sections = sorted({r["section"] for r in all_rows})
    grand_total = len(all_rows)
    grand_matched = 0

    section_stats: dict[str, dict] = {}
    for sec in sections:
        sec_rows = [r for r in all_rows if r["section"] == sec]
        total = len(sec_rows)
        matched = sum(
            1 for r in sec_rows
            if date_index.get(Path(r["docid"]).stem.lower()) is not None
        )
        null = total - matched
        pct_null = (null / total * 100) if total else 0.0
        section_stats[sec] = {
            "total": total,
            "matched": matched,
            "null": null,
            "pct_null": pct_null,
        }
        grand_matched += matched

    print(f"\n  Total records written : {grand_total:,}")
    print(f"  Records WITH date     : {grand_matched:,}")
    print(f"  Records WITHOUT date  : {grand_total - grand_matched:,}")
    print()
    print(f"  {'Section':<12}  {'Total':>7}  {'Dated':>7}  {'Null':>7}  {'% Null':>7}")
    print("  " + "-" * 50)
    for sec in sections:
        st = section_stats[sec]
        print(
            f"  {sec:<12}  {st['total']:>7,}  {st['matched']:>7,}"
            f"  {st['null']:>7,}  {st['pct_null']:>6.1f}%"
        )

    print()
    warned = False
    for sec in sections:
        st = section_stats[sec]
        if st["pct_null"] > 20.0:
            print(
                f"  [WARNING] Section '{sec}' has {st['pct_null']:.1f}% null dates "
                f"({st['null']}/{st['total']}) -- join coverage is weak for this section."
            )
            warned = True
    if not warned:
        print("  [OK] All sections have <=20% null dates.")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("Starting MATRES dated-events dataset build …")

    # 1. Clone repos
    ensure_repos()

    # 2. Discover TimeML files and build doc-id index
    docid_to_path = build_docid_index(TEMPEVAL_REPO_DIR)
    if not docid_to_path:
        log.error(
            "No .tml or .xml files found under %s — check the repo structure.",
            TEMPEVAL_REPO_DIR,
        )
        sys.exit(1)

    # 3. Extract DCT dates for all discovered files
    date_index = build_date_index(docid_to_path)

    # 4. Parse all three MATRES relation files
    all_rows: list[dict] = []
    for section_label, rel_path in MATRES_SECTIONS:
        matres_file = MATRES_REPO_DIR / rel_path
        rows = parse_matres_file(matres_file, section_label)
        all_rows.extend(rows)

    if not all_rows:
        log.error("No MATRES rows parsed — check repo paths and file formats.")
        sys.exit(1)

    log.info("Total MATRES relation rows: %d", len(all_rows))

    # 5+6. Join and write JSONL
    write_jsonl(all_rows, date_index, OUTPUT_FILE)

    # 7. Print summary
    print_summary(all_rows, date_index)

    log.info("Done. Output: %s", OUTPUT_FILE.resolve())


if __name__ == "__main__":
    main()
