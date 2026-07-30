import re

try:
    import spacy
    from utils.device import get_device
    if get_device().type == "cuda":
        spacy.prefer_gpu()
    _nlp = spacy.load("en_core_web_sm", disable=["parser", "tagger", "attribute_ruler", "lemmatizer"])
    _SPACY_AVAILABLE = True
except Exception:
    _nlp = None
    _SPACY_AVAILABLE = False


# Common location keywords for heuristic fallback
_KNOWN_GPE = {
    "california", "canada", "usa", "uk", "japan", "china", "ottawa", "tokyo",
    "london", "washington", "new york", "paris", "berlin", "beijing", "ontario"
}

_ORG_SUFFIXES = re.compile(
    r"\b[A-Z][A-Za-z0-9&\s]{1,30}\b\s*(?:Inc\.?|Corp\.?|Corporation|LLC|Ltd\.?|Company|Co\.?|Group|Foundation|Agency|Department|Ministry)\b"
)
_PERSON_PATTERN = re.compile(
    r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b"
)


class NERExtractor:

    @staticmethod
    def extract_entities(text_or_doc):
        doc = None
        if hasattr(text_or_doc, "ents"):
            doc = text_or_doc
            text = doc.text if doc is not None else ""
        else:
            text = text_or_doc if isinstance(text_or_doc, str) else ""

        entities = []
        seen = set()

        if _SPACY_AVAILABLE and _nlp is not None:
            if doc is None and text and text.strip():
                try:
                    doc = _nlp(text)
                except Exception:
                    doc = None

            if doc is not None:
                for ent in doc.ents:
                    entities.append({
                        "text": ent.text,
                        "label": ent.label_
                    })
                    seen.add(ent.text.lower())

        # Fallback heuristic NER if spaCy unavailable or returned no entities
        if not entities and text:
            # 1. Organization search
            for match in _ORG_SUFFIXES.finditer(text):
                raw = match.group().strip()
                if raw.lower() not in seen:
                    seen.add(raw.lower())
                    entities.append({"text": raw, "label": "ORG"})

            # 2. Known GPE location search
            text_lower = text.lower()
            for gpe in _KNOWN_GPE:
                pattern = r"\b" + re.escape(gpe) + r"\b"
                for match in re.finditer(pattern, text_lower):
                    start, end = match.span()
                    raw = text[start:end]
                    if raw.lower() not in seen:
                        seen.add(raw.lower())
                        entities.append({"text": raw.title(), "label": "GPE"})

            # 3. Person name heuristic (two capitalized words)
            for match in _PERSON_PATTERN.finditer(text):
                raw = match.group().strip()
                if raw.lower() not in seen:
                    # Exclude common non-person title/sentence words
                    words = raw.split()
                    if words[0] not in {"The", "This", "That", "Check", "Hello", "When", "What", "Where"}:
                        seen.add(raw.lower())
                        entities.append({"text": raw, "label": "PERSON"})

        return entities