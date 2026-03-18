"""
Text Moderation Module
Uses: unitary/toxic-bert for multi-label toxicity classification
"""
import time
from typing import Optional

_pipeline = None

LABEL_MAP = {
    "toxic": "Toxicity",
    "severe_toxic": "Severe Toxicity",
    "obscene": "Obscene Language",
    "threat": "Threats / Violence",
    "insult": "Insults",
    "identity_hate": "Identity-Based Hate Speech",
}

THRESHOLDS = {
    "toxic": 0.50,
    "severe_toxic": 0.30,
    "obscene": 0.40,
    "threat": 0.30,
    "insult": 0.40,
    "identity_hate": 0.30,
}


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline
        _pipeline = pipeline(
            "text-classification",
            model="unitary/toxic-bert",
            top_k=None,
            truncation=True,
            max_length=512,
        )
    return _pipeline


def moderate_text(text: str) -> dict:
    if not text or not text.strip():
        return {"error": "Empty text"}

    start = time.time()
    pipe = _get_pipeline()
    raw = pipe(text[:512])
    scores = raw[0] if isinstance(raw[0], list) else raw

    labels = []
    for item in scores:
        key = item["label"].lower()
        display = LABEL_MAP.get(key, key.replace("_", " ").title())
        threshold = THRESHOLDS.get(key, 0.5)
        flagged = item["score"] >= threshold
        labels.append({
            "label": display,
            "score": round(item["score"], 4),
            "flagged": flagged,
        })

    labels.sort(key=lambda x: x["score"], reverse=True)
    flagged_labels = [l for l in labels if l["flagged"]]
    overall_flagged = len(flagged_labels) > 0
    max_score = max(l["score"] for l in labels)

    if not overall_flagged:
        verdict = "SAFE"
        reason = "No harmful content detected."
    elif max_score > 0.80:
        verdict = "BLOCKED"
        reason = f"High-confidence violation: {', '.join(l['label'] for l in flagged_labels[:2])}."
    else:
        verdict = "REVIEW"
        reason = f"Possible violation: {', '.join(l['label'] for l in flagged_labels[:2])}. Needs human review."

    return {
        "modality": "text",
        "verdict": verdict,
        "overall_score": round(max_score, 4),
        "overall_flagged": overall_flagged,
        "reason": reason,
        "labels": labels,
        "processing_time_ms": round((time.time() - start) * 1000, 1),
        "preview": text[:200] + ("..." if len(text) > 200 else ""),
    }
