import spacy

try:
    _nlp = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except Exception:
    _nlp = None
    _SPACY_AVAILABLE = False


class TemporalExtractor:

    @staticmethod
    def extract_dates(text):

        if not _SPACY_AVAILABLE or _nlp is None:
            return []

        if not text or not text.strip():
            return []

        doc = _nlp(text)

        dates = []

        for ent in doc.ents:

            if ent.label_ == "DATE":
                dates.append(ent.text)

        return dates