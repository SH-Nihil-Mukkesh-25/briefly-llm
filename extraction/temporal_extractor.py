import spacy

try:
    spacy.prefer_gpu()
    _nlp = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except Exception:
    _nlp = None
    _SPACY_AVAILABLE = False


class TemporalExtractor:

    @staticmethod
    def extract_dates(text_or_doc):
        if hasattr(text_or_doc, "text"):
            doc = text_or_doc
        else:
            if not _SPACY_AVAILABLE or _nlp is None:
                return []
            if not text_or_doc or not isinstance(text_or_doc, str) or not text_or_doc.strip():
                return []
            doc = _nlp(text_or_doc)

        dates = []
        for ent in doc.ents:
            if ent.label_ == "DATE":
                dates.append(ent.text)

        return dates