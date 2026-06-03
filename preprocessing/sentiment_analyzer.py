from transformers import pipeline


class SentimentAnalyzer:
    """
    Sentiment analysis using DistilBERT fine-tuned on SST-2.
    Returns label (POSITIVE / NEGATIVE) and confidence score.
    """

    _pipe = None

    @classmethod
    def _get_pipeline(cls):
        if cls._pipe is None:
            cls._pipe = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
                truncation=True,
                max_length=512
            )
        return cls._pipe

    @classmethod
    def analyze(cls, text: str) -> dict:
        if not text or not text.strip():
            return {"label": "NEUTRAL", "score": 0.0}

        pipe = cls._get_pipeline()

        result = pipe(text[:512])[0]

        return {
            "label": result["label"],
            "score": round(result["score"], 4)
        }
