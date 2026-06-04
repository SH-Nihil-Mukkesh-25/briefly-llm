import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class FlanSummarizer:
    """
    Generates a one-sentence natural-language summary for each event object
    using FLAN-T5 Small — a small instruction-following language model.
    """

    _tokenizer = None
    _model = None
    _MODEL_ID = "google/flan-t5-small"

    @classmethod
    def _get_pipeline(cls):
        if cls._model is None:
            cls._tokenizer = AutoTokenizer.from_pretrained(cls._MODEL_ID)
            cls._model = AutoModelForSeq2SeqLM.from_pretrained(cls._MODEL_ID)
            cls._model.eval()
        return cls._tokenizer, cls._model

    @classmethod
    def summarize_event(cls, event_object: dict) -> str:
        """
        Accepts a single event object dict and returns a one-sentence summary.

        Example input:
            {
                "trigger": "earthquake",
                "locations": ["Ottawa", "Canada"],
                "dates": ["April 14, 2026"],
                "organizations": ["Earthquakes Canada"]
            }
        """
        trigger = event_object.get("trigger", "event")
        locations = event_object.get("locations", [])
        dates = event_object.get("dates", [])
        organizations = event_object.get("organizations", [])

        loc_str = ", ".join(locations[:3]) if locations else "an unknown location"
        date_str = dates[0] if dates else "an unknown date"
        org_str = (
            f" reported by {organizations[0]}" if organizations else ""
        )

        prompt = (
            f"Summarize this event in one sentence: "
            f"A {trigger} occurred in {loc_str} on {date_str}{org_str}."
        )

        tokenizer, model = cls._get_pipeline()

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256
        )

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=80,
                num_beams=2,
                early_stopping=True
            )

        result = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return result.strip()
