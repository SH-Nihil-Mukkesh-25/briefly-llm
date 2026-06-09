import spacy

try:
    # Guarded load so the pipeline doesn't crash when the model isn't installed.
    _nlp = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except Exception:
    _nlp = None
    _SPACY_AVAILABLE = False


class NERExtractor:

    @staticmethod
    def extract_entities(text):

        if not _SPACY_AVAILABLE or _nlp is None:
            return []

        if not text or not text.strip():
            return []

        doc = _nlp(text)

        entities = []

        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_
            })

        return entities