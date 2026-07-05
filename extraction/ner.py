import spacy

try:
    # Guarded load so the pipeline doesn't crash when the model isn't installed.
    spacy.prefer_gpu()
    _nlp = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except Exception:
    _nlp = None
    _SPACY_AVAILABLE = False


class NERExtractor:

    @staticmethod
    def extract_entities(text_or_doc):
        if hasattr(text_or_doc, "ents"):
            doc = text_or_doc
        else:
            if not _SPACY_AVAILABLE or _nlp is None:
                return []
            if not text_or_doc or not isinstance(text_or_doc, str) or not text_or_doc.strip():
                return []
            doc = _nlp(text_or_doc)

        entities = []
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_
            })

        return entities