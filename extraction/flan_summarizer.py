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
            from utils.device import get_device
            device = get_device()
            cls._tokenizer = AutoTokenizer.from_pretrained(cls._MODEL_ID)
            cls._model = AutoModelForSeq2SeqLM.from_pretrained(cls._MODEL_ID).to(device)
            cls._model.eval()
        return cls._tokenizer, cls._model

    @classmethod
    def summarize_event(cls, event_object: dict) -> str:
        return cls.summarize_event_batch([event_object])[0]

    @classmethod
    def summarize_event_batch(cls, event_objects: list[dict], batch_size: int = 64) -> list[str]:
        if not event_objects:
            return []

        tokenizer, model = cls._get_pipeline()
        from utils.device import get_device
        device = get_device()

        prompts = []
        for event_object in event_objects:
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
            prompts.append(prompt)

        summaries = []
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            inputs = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.inference_mode():
                if device.type == "cuda":
                    with torch.autocast("cuda"):
                        output_ids = model.generate(
                            **inputs,
                            max_new_tokens=80,
                            num_beams=2,
                            early_stopping=True
                        )
                else:
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=80,
                        num_beams=2,
                        early_stopping=True
                    )

            decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
            summaries.extend([s.strip() for s in decoded])

        return summaries
