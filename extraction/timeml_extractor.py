import re
from preprocessing.timestamp_normalizer import TimestampNormalizer

try:
    import spacy
    spacy.prefer_gpu()
    _nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except Exception:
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

        # --- spaCy DATE / TIME entities ---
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

        return results
