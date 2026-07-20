import re
from preprocessing.timestamp_normalizer import TimestampNormalizer

# Reuse the spaCy model already loaded by extraction.ner to avoid loading
# en_core_web_sm twice (saves ~500 MB RAM and model-load time).
try:
    from extraction.ner import _nlp, _SPACY_AVAILABLE as SPACY_AVAILABLE
except ImportError:
    # Fallback: load independently if ner module is unavailable.
    try:
        import spacy
        spacy.prefer_gpu()
        _nlp = spacy.load("en_core_web_sm")
        SPACY_AVAILABLE = True
    except Exception:
        _nlp = None
        SPACY_AVAILABLE = False


# TimeML TIMEX3 type mapping for spaCy labels
_SPACY_TIMEX_TYPE = {
    "DATE": "DATE",
    "TIME": "TIME",
}


class TimeMLExtractor:
    """
    Extracts temporal expressions and annotates them in a TimeML / TIMEX3-style
    format, mirroring what HeidelTime produces.

    Output per expression:
        {
            "text":  "April 14, 2026",
            "type":  "DATE",             # TIMEX3 type: DATE | TIME | DURATION
            "value": "2026-04-14T00:00:00Z"  # ISO 8601 normalized value
        }
    """

    # Simple duration pattern (e.g. "15-20 seconds", "years-long")
    _DURATION_PATTERN = re.compile(
        r"\b\d+[-–]\d+\s*(?:second|minute|hour|day|week|month|year)s?\b"
        r"|\byears?[-–]long\b",
        re.IGNORECASE
    )

    # Regex fallback for DATE extraction when spaCy is unavailable.
    # Covers: ISO dates, GDELT timestamps, common written English dates,
    # month+year combos, bare 4-digit years, and relative expressions.
    _DATE_PATTERNS: list[tuple[re.Pattern, str]] = [
        # ISO 8601 / GDELT: 2026-04-14, 20260414T173000Z
        (re.compile(
            r"\b\d{4}[-/]\d{2}[-/]\d{2}(?:T\d{2}:\d{2}(?::\d{2})?Z?)?\b"
            r"|\b\d{8}T\d{6}Z\b",
            re.IGNORECASE
        ), "DATE"),
        # "April 14, 2026" / "14 April 2026" / "April 2026"
        (re.compile(
            r"\b(?:January|February|March|April|May|June|July|August|September"
            r"|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
            r"\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b"
            r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June"
            r"|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun"
            r"|Jul|Aug|Sep|Oct|Nov|Dec)\.?\s+\d{4}\b"
            r"|\b(?:January|February|March|April|May|June|July|August|September"
            r"|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
            r"\.?\s+\d{4}\b",
            re.IGNORECASE
        ), "DATE"),
        # Bare 4-digit year (low priority, applied only if nothing else matched)
        (re.compile(r"\b(?:19|20)\d{2}\b"), "DATE"),
        # Time expressions: "5:30 PM", "17:30", "5:30:00"
        (re.compile(
            r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?\b"
        ), "TIME"),
    ]

    @staticmethod
    def extract(text_or_doc) -> list:
        if hasattr(text_or_doc, "text"):
            doc = text_or_doc
            text = doc.text
        else:
            text = text_or_doc or ""
            doc = None

        results = []
        seen = set()

        # --- Duration expressions first ---
        if text:
            for m in TimeMLExtractor._DURATION_PATTERN.finditer(text):
                raw = m.group().strip()
                if raw.lower() in seen:
                    continue
                seen.add(raw.lower())
                results.append({
                    "text": raw,
                    "type": "DURATION",
                    "value": raw  # durations are kept as-is
                })

        # --- spaCy DATE / TIME entities (preferred when spaCy is available) ---
        spacy_found_date = False
        if SPACY_AVAILABLE:
            if doc is None and text and text.strip():
                doc = _nlp(text)
            if doc is not None:
                for ent in doc.ents:
                    if ent.label_ not in _SPACY_TIMEX_TYPE:
                        continue
                    raw = ent.text.strip()
                    if raw.lower() in seen:
                        continue
                    seen.add(raw.lower())
                    results.append({
                        "text": raw,
                        "type": _SPACY_TIMEX_TYPE[ent.label_],
                        "value": TimestampNormalizer.normalize(raw)
                    })
                    if _SPACY_TIMEX_TYPE[ent.label_] == "DATE":
                        spacy_found_date = True

        # --- Regex DATE / TIME fallback (used when spaCy unavailable or found nothing) ---
        if not SPACY_AVAILABLE or not spacy_found_date:
            if text:
                for pattern, timex_type in TimeMLExtractor._DATE_PATTERNS:
                    for m in pattern.finditer(text):
                        raw = m.group().strip()
                        if raw.lower() in seen:
                            continue
                        seen.add(raw.lower())
                        results.append({
                            "text": raw,
                            "type": timex_type,
                            "value": TimestampNormalizer.normalize(raw)
                        })

        return results

