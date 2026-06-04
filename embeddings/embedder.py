import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer


def _mean_pool(model_output, attention_mask):
    """Mean pooling over token embeddings."""
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = (
        attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    )
    return (
        torch.sum(token_embeddings * input_mask_expanded, dim=1)
        / torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    )


# Model registry
_SENTENCE_TRANSFORMER_MODELS = {
    "minilm": "all-MiniLM-L6-v2",
}

_HF_MODELS = {
    "distilbert": "distilbert-base-uncased",
    "tinybert": "huawei-noah/TinyBERT_General_4L_312D",
    "mobilebert": "google/mobilebert-uncased",
}


class EventEmbedder:
    """
    Unified embedding backend supporting:
      - minilm      : all-MiniLM-L6-v2 (default, 384-dim)
      - distilbert  : distilbert-base-uncased (768-dim)
      - tinybert    : TinyBERT_General_4L_312D (312-dim)
      - mobilebert  : google/mobilebert-uncased (512-dim)

    Usage:
        embedder = EventEmbedder()                         # default MiniLM
        embedder = EventEmbedder(model_name="distilbert")  # DistilBERT
    """

    def __init__(self, model_name: str = "minilm"):
        self.model_name = model_name.lower()

        if self.model_name in _SENTENCE_TRANSFORMER_MODELS:
            self._backend = "sbert"
            self._model = SentenceTransformer(
                _SENTENCE_TRANSFORMER_MODELS[self.model_name]
            )

        elif self.model_name in _HF_MODELS:
            self._backend = "hf"
            hf_id = _HF_MODELS[self.model_name]
            self._tokenizer = AutoTokenizer.from_pretrained(hf_id)
            self._hf_model = AutoModel.from_pretrained(hf_id)
            self._hf_model.eval()

        else:
            raise ValueError(
                f"Unknown model '{model_name}'. "
                f"Choose from: {list(_SENTENCE_TRANSFORMER_MODELS) + list(_HF_MODELS)}"
            )

    def encode(self, text: str) -> list:
        """Encode a single text string to a float vector."""
        if self._backend == "sbert":
            return self._model.encode(text).tolist()

        # HuggingFace mean-pool backend
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        with torch.no_grad():
            outputs = self._hf_model(**inputs)

        embedding = _mean_pool(outputs, inputs["attention_mask"])
        return embedding.squeeze(0).tolist()

    def encode_event_context(self, event_object: dict) -> list:
        """
        Encode the full context of an event object — combining trigger,
        locations, and dates into a single sentence for richer representation.
        """
        trigger = event_object.get("trigger", "")
        locations = ", ".join(event_object.get("locations", [])[:3])
        dates = event_object.get("dates", [""])[0] if event_object.get("dates") else ""

        context = f"{trigger} in {locations} on {dates}".strip()
        return self.encode(context)