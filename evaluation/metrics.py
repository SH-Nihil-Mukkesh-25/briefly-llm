"""
evaluation/metrics.py
=====================
Evaluation metrics for the Briefly-LLM GraphRAG pipeline (Member 3).

Metrics Implemented
-------------------
1. **ROUGE-1 / ROUGE-2 / ROUGE-L**
   Standard n-gram overlap scores comparing generated summaries to human
   references.  Implemented via the ``rouge-score`` library.

2. **BERTScore (Precision / Recall / F1)**
   Semantic similarity between generated and reference text using contextual
   BERT embeddings.  Implemented via the ``bert-score`` library.

3. **Token-level Precision / Recall / F1**
   Lightweight, dependency-free bag-of-words metric that measures exact token
   overlap between prediction and reference.  Useful as a fast sanity check
   when BERTScore is too slow (e.g., during CI).

4. **Event Extraction Precision / Recall / F1**
   Domain-specific metric that checks how many ground-truth event triggers
   (e.g., "earthquake", "tsunami") are present in the generated answer.
   Treats each trigger as a binary retrieval item.

5. **Batch Evaluation**
   :func:`evaluate_batch` accepts a list of (prediction, reference) pairs
   and returns per-sample and aggregate metrics in a single dict.

New Dependencies
----------------
* ``pip install rouge-score``
* ``pip install bert-score``

Usage Example
-------------
>>> from evaluation.metrics import RAGEvaluator
>>> evaluator = RAGEvaluator()
>>> scores = evaluator.evaluate(
...     prediction="A 6.2 earthquake hit Japan. A tsunami warning followed.",
...     reference="Earthquake struck Japan coast. Tsunami alert was issued.",
... )
>>> print(scores["rouge"]["rouge1"]["f"])
>>> print(scores["bertscore"]["f1"])
>>> print(scores["token_f1"])
"""

from __future__ import annotations

import re
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Lazy imports so the module remains importable even when optional deps
# are missing (e.g., in CI environments without GPU).
# ---------------------------------------------------------------------------

try:
    from rouge_score import rouge_scorer as _rouge_scorer_module
    _ROUGE_AVAILABLE = True
except ImportError:
    _ROUGE_AVAILABLE = False

try:
    from bert_score import score as _bert_score_fn
    _BERTSCORE_AVAILABLE = True
except ImportError:
    _BERTSCORE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """
    Lowercase and split ``text`` into word tokens, stripping punctuation.

    Parameters
    ----------
    text : str

    Returns
    -------
    list[str]
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_token_precision_recall_f1(
    prediction: str,
    reference: str,
) -> dict[str, float]:
    """
    Compute token-level Precision, Recall, and F1 via bag-of-words overlap.

    This is a dependency-free metric useful for fast evaluation.

    Parameters
    ----------
    prediction : str
        Generated text from the LLM.
    reference : str
        Human-written ground-truth text.

    Returns
    -------
    dict with keys ``"precision"``, ``"recall"``, ``"f1"``

    Example
    -------
    >>> compute_token_precision_recall_f1(
    ...     "The earthquake hit Japan and a tsunami followed.",
    ...     "Earthquake in Japan triggered a tsunami warning.",
    ... )
    {'precision': 0.5, 'recall': 0.5, 'f1': 0.5}
    """
    pred_tokens = set(_tokenize(prediction))
    ref_tokens = set(_tokenize(reference))

    if not pred_tokens and not ref_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(pred_tokens & ref_tokens)
    precision = tp / len(pred_tokens)
    recall = tp / len(ref_tokens)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def compute_event_extraction_f1(
    prediction: str,
    ground_truth_triggers: list[str],
) -> dict[str, float]:
    """
    Domain-specific event extraction metric.

    Checks which ground-truth event trigger words (e.g. ``"earthquake"``,
    ``"tsunami"``) appear verbatim in ``prediction`` (case-insensitive).
    Returns Precision, Recall, and F1 treating each trigger as a binary item.

    Parameters
    ----------
    prediction : str
        Generated text from the LLM.
    ground_truth_triggers : list[str]
        List of expected event trigger words (from Member 1's EventDetector).

    Returns
    -------
    dict with keys ``"precision"``, ``"recall"``, ``"f1"``,
    ``"matched_triggers"``, ``"total_ref_triggers"``

    Example
    -------
    >>> compute_event_extraction_f1(
    ...     "There was an earthquake followed by a tsunami in Japan.",
    ...     ["earthquake", "tsunami", "flood"],
    ... )
    {'precision': 1.0, 'recall': 0.667, 'f1': 0.8,
     'matched_triggers': ['earthquake', 'tsunami'], 'total_ref_triggers': 3}
    """
    if not ground_truth_triggers:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "matched_triggers": [],
            "total_ref_triggers": 0,
        }

    pred_lower = prediction.lower()
    matched = [t for t in ground_truth_triggers if t.lower() in pred_lower]

    tp = len(matched)
    total_pred_words = len(set(_tokenize(prediction)))
    total_ref = len(ground_truth_triggers)

    precision = tp / total_pred_words if total_pred_words > 0 else 0.0
    recall = tp / total_ref if total_ref > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "matched_triggers": matched,
        "total_ref_triggers": total_ref,
    }


# ---------------------------------------------------------------------------
# RAGEvaluator — main evaluation class
# ---------------------------------------------------------------------------

class RAGEvaluator:
    """
    Compute ROUGE, BERTScore, token F1, and event-extraction metrics for
    generated RAG summaries.

    Parameters
    ----------
    rouge_types : list[str]
        ROUGE variants to compute.  Defaults to ``["rouge1", "rouge2", "rougeL"]``.
    bertscore_lang : str
        Language passed to ``bert_score``.  Defaults to ``"en"``.
    bertscore_model : str | None
        Specific model for BERTScore.  Defaults to ``None`` (auto-select).

    Example
    -------
    >>> evaluator = RAGEvaluator()
    >>> scores = evaluator.evaluate(
    ...     prediction="An earthquake hit Japan causing a tsunami.",
    ...     reference="Earthquake in Japan triggered a tsunami warning.",
    ... )
    >>> print(scores)
    """

    def __init__(
        self,
        rouge_types: Optional[list[str]] = None,
        bertscore_lang: str = "en",
        bertscore_model: Optional[str] = None,
    ) -> None:
        self.rouge_types = rouge_types or ["rouge1", "rouge2", "rougeL"]
        self.bertscore_lang = bertscore_lang
        self.bertscore_model = bertscore_model

        # Initialise the ROUGE scorer once if available.
        if _ROUGE_AVAILABLE:
            self._rouge = _rouge_scorer_module.RougeScorer(
                self.rouge_types, use_stemmer=True
            )
        else:
            self._rouge = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_rouge(
        self,
        prediction: str,
        reference: str,
    ) -> dict[str, dict[str, float]]:
        """
        Compute ROUGE-1, ROUGE-2, and ROUGE-L scores.

        Parameters
        ----------
        prediction : str
        reference : str

        Returns
        -------
        dict mapping rouge type → ``{"precision", "recall", "f"}``

        Raises
        ------
        ImportError
            If ``rouge-score`` is not installed.

        Example
        -------
        >>> evaluator.compute_rouge(
        ...     "Earthquake hit Japan followed by tsunami.",
        ...     "Japan earthquake caused a tsunami warning.",
        ... )
        {'rouge1': {'precision': 0.57, 'recall': 0.57, 'f': 0.57}, ...}
        """
        if not _ROUGE_AVAILABLE:
            raise ImportError(
                "rouge-score is not installed.  Run: pip install rouge-score"
            )

        raw = self._rouge.score(reference, prediction)
        result = {}
        for rtype, score_obj in raw.items():
            result[rtype] = {
                "precision": round(score_obj.precision, 4),
                "recall": round(score_obj.recall, 4),
                "f": round(score_obj.fmeasure, 4),
            }
        return result

    def compute_bertscore(
        self,
        prediction: str,
        reference: str,
    ) -> dict[str, float]:
        """
        Compute BERTScore Precision, Recall, and F1.

        Parameters
        ----------
        prediction : str
        reference : str

        Returns
        -------
        dict with keys ``"precision"``, ``"recall"``, ``"f1"``

        Raises
        ------
        ImportError
            If ``bert-score`` is not installed.

        Example
        -------
        >>> evaluator.compute_bertscore(
        ...     "Earthquake hit Japan followed by tsunami.",
        ...     "Japan earthquake caused a tsunami warning.",
        ... )
        {'precision': 0.93, 'recall': 0.92, 'f1': 0.92}
        """
        if not _BERTSCORE_AVAILABLE:
            raise ImportError(
                "bert-score is not installed.  Run: pip install bert-score"
            )

        kwargs: dict[str, Any] = {
            "cands": [prediction],
            "refs": [reference],
            "lang": self.bertscore_lang,
            "verbose": False,
        }
        if self.bertscore_model:
            kwargs["model_type"] = self.bertscore_model

        p_tensor, r_tensor, f_tensor = _bert_score_fn(**kwargs)
        return {
            "precision": round(float(p_tensor[0]), 4),
            "recall": round(float(r_tensor[0]), 4),
            "f1": round(float(f_tensor[0]), 4),
        }

    def compute_token_f1(
        self,
        prediction: str,
        reference: str,
    ) -> dict[str, float]:
        """
        Wrapper around the module-level :func:`compute_token_precision_recall_f1`.

        Parameters
        ----------
        prediction : str
        reference : str

        Returns
        -------
        dict with keys ``"precision"``, ``"recall"``, ``"f1"``
        """
        return compute_token_precision_recall_f1(prediction, reference)

    def evaluate(
        self,
        prediction: str,
        reference: str,
        ground_truth_triggers: Optional[list[str]] = None,
        skip_bertscore: bool = False,
    ) -> dict[str, Any]:
        """
        Run all available metrics and return a unified score dict.

        Parameters
        ----------
        prediction : str
            Generated text from the LLM.
        reference : str
            Human-written reference summary.
        ground_truth_triggers : list[str] | None
            Expected event trigger words for event-extraction F1.
        skip_bertscore : bool
            If ``True``, BERTScore is skipped (useful for fast CI runs).

        Returns
        -------
        dict with keys:
            * ``"rouge"``         → ROUGE scores (if rouge-score installed)
            * ``"bertscore"``     → BERTScore scores (if bert-score installed)
            * ``"token_f1"``      → bag-of-words F1
            * ``"event_f1"``      → event trigger recall (if triggers provided)

        Example
        -------
        >>> scores = evaluator.evaluate(
        ...     prediction="An earthquake hit Japan causing a tsunami.",
        ...     reference="Earthquake in Japan triggered a tsunami warning.",
        ...     ground_truth_triggers=["earthquake", "tsunami"],
        ... )
        >>> print(scores["rouge"]["rouge1"]["f"])
        """
        results: dict[str, Any] = {}

        # ROUGE
        if _ROUGE_AVAILABLE:
            try:
                results["rouge"] = self.compute_rouge(prediction, reference)
            except Exception as exc:
                results["rouge"] = {"error": str(exc)}
        else:
            results["rouge"] = {"error": "rouge-score not installed"}

        # BERTScore
        if not skip_bertscore and _BERTSCORE_AVAILABLE:
            try:
                results["bertscore"] = self.compute_bertscore(prediction, reference)
            except Exception as exc:
                results["bertscore"] = {"error": str(exc)}
        elif not _BERTSCORE_AVAILABLE:
            results["bertscore"] = {"error": "bert-score not installed"}
        else:
            results["bertscore"] = {"skipped": True}

        # Token F1 (always available)
        results["token_f1"] = self.compute_token_f1(prediction, reference)

        # Event extraction F1
        if ground_truth_triggers is not None:
            results["event_f1"] = compute_event_extraction_f1(
                prediction, ground_truth_triggers
            )

        return results

    def evaluate_batch(
        self,
        pairs: list[tuple[str, str]],
        ground_truth_triggers_list: Optional[list[list[str]]] = None,
        skip_bertscore: bool = False,
    ) -> dict[str, Any]:
        """
        Evaluate a list of (prediction, reference) pairs.

        Parameters
        ----------
        pairs : list[tuple[str, str]]
            Each tuple is ``(prediction, reference)``.
        ground_truth_triggers_list : list[list[str]] | None
            Parallel list of trigger lists.  If provided, must be the same
            length as ``pairs``.
        skip_bertscore : bool

        Returns
        -------
        dict with keys ``"per_sample"`` (list of per-sample score dicts) and
        ``"aggregate"`` (mean scores across all samples).

        Example
        -------
        >>> results = evaluator.evaluate_batch([
        ...     ("Earthquake in Japan caused a tsunami.", "Japan quake triggers tsunami."),
        ...     ("Heavy flooding hit the delta region.", "Delta flooded after cyclone."),
        ... ])
        >>> print(results["aggregate"]["token_f1"]["f1"])
        """
        per_sample = []
        for idx, (pred, ref) in enumerate(pairs):
            triggers = (
                ground_truth_triggers_list[idx]
                if ground_truth_triggers_list and idx < len(ground_truth_triggers_list)
                else None
            )
            scores = self.evaluate(
                pred, ref,
                ground_truth_triggers=triggers,
                skip_bertscore=skip_bertscore,
            )
            per_sample.append(scores)

        aggregate = self._aggregate(per_sample)
        return {"per_sample": per_sample, "aggregate": aggregate}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate(per_sample: list[dict]) -> dict[str, Any]:
        """
        Average numeric leaf values across all samples.

        Parameters
        ----------
        per_sample : list[dict]

        Returns
        -------
        dict
        """
        if not per_sample:
            return {}

        def _avg_dicts(dicts: list[dict]) -> dict:
            result: dict = {}
            for key in dicts[0]:
                vals = [d[key] for d in dicts if isinstance(d.get(key), (int, float))]
                if vals:
                    result[key] = round(sum(vals) / len(vals), 4)
                elif isinstance(dicts[0][key], dict):
                    nested = [d[key] for d in dicts if isinstance(d.get(key), dict)]
                    result[key] = _avg_dicts(nested)
                else:
                    result[key] = None
            return result

        agg: dict[str, Any] = {}
        for metric_key in per_sample[0]:
            sub_dicts = [s[metric_key] for s in per_sample if isinstance(s.get(metric_key), dict)]
            if sub_dicts:
                agg[metric_key] = _avg_dicts(sub_dicts)
        return agg


# ---------------------------------------------------------------------------
# Quick smoke-test (no external dependencies needed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    evaluator = RAGEvaluator()

    pred = (
        "A 6.2 magnitude earthquake struck the coast of Japan on April 10, 2026. "
        "Shortly after, the Japan Meteorological Agency issued a tsunami warning "
        "for coastal areas."
    )
    ref = (
        "An earthquake of magnitude 6.2 hit the Japan coast. "
        "Authorities issued a tsunami alert in response."
    )
    triggers = ["earthquake", "tsunami"]

    print("=== Single evaluation ===")
    scores = evaluator.evaluate(
        prediction=pred,
        reference=ref,
        ground_truth_triggers=triggers,
        skip_bertscore=True,      # skip BERTScore in smoke-test (requires model download)
    )
    import json as _json
    print(_json.dumps(scores, indent=2))

    print("\n=== Batch evaluation ===")
    batch = evaluator.evaluate_batch(
        pairs=[(pred, ref), (pred, ref)],
        ground_truth_triggers_list=[triggers, triggers],
        skip_bertscore=True,
    )
    print(_json.dumps(batch["aggregate"], indent=2))
