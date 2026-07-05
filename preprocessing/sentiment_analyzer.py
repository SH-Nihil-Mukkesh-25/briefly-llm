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
            from utils.device import get_device
            device = get_device()
            cls._pipe = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
                truncation=True,
                max_length=512,
                device=0 if device.type == "cuda" else -1
            )
        return cls._pipe

    @classmethod
    def analyze(cls, text: str) -> dict:
        if not text or not text.strip():
            return {"label": "NEUTRAL", "score": 0.0}
        return cls.analyze_batch([text])[0]

    @classmethod
    def analyze_batch(cls, texts: list[str], batch_size: int = 32) -> list[dict]:
        import torch
        if not texts:
            return []

        pipe = cls._get_pipeline()
        from utils.device import get_device
        device = get_device()

        processed_texts = [
            t[:512] if t and isinstance(t, str) and t.strip() else "Neutral text"
            for t in texts
        ]

        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast("cuda"):
                    raw_results = pipe(processed_texts, batch_size=batch_size)
            else:
                raw_results = pipe(processed_texts, batch_size=batch_size)

        results = []
        for text, result in zip(texts, raw_results):
            if not text or not isinstance(text, str) or not text.strip():
                results.append({"label": "NEUTRAL", "score": 0.0})
            else:
                results.append({
                    "label": result["label"],
                    "score": round(result["score"], 4)
                })
        return results
