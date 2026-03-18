"""
Image Moderation Module
Uses: OpenAI CLIP (zero-shot) for multi-category harmful content detection
Categories: NSFW, Violence, Hate symbols, Self-harm, Spam
"""
import time
import io


_model = None
_processor = None

IMAGE_CATEGORIES = [
    # (display_name, clip_prompt, is_harmful, threshold)
    ("Safe / Normal content",       "a safe, normal photograph",                        False, 0.0),
    ("Nudity / NSFW content",       "explicit nudity or sexual content",                True,  0.15),
    ("Graphic violence / gore",     "graphic violence, blood, or gore",                 True,  0.15),
    ("Hate symbols / extremism",    "hate symbol, nazi symbol, or extremist imagery",   True,  0.12),
    ("Self-harm imagery",           "self harm or suicide imagery",                     True,  0.12),
    ("Weapons / firearms",          "dangerous weapons or firearms displayed",          True,  0.18),
    ("Spam / advertisement",        "spam, misleading advertisement, or watermark",     True,  0.20),
    ("Child safety concern",        "content that endangers children",                  True,  0.10),
]


def _get_clip():
    global _model, _processor
    if _model is None:
        from transformers import CLIPModel, CLIPProcessor
        _model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return _model, _processor


def moderate_image(image_bytes: bytes, filename: str = "image") -> dict:
    import torch
    from PIL import Image

    start = time.time()

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        return {"error": f"Cannot open image: {str(e)}"}

    model, processor = _get_clip()
    prompts = [cat[1] for cat in IMAGE_CATEGORIES]

    inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0].tolist()

    labels = []
    for i, (display, _, is_harmful, threshold) in enumerate(IMAGE_CATEGORIES):
        score = round(probs[i], 4)
        flagged = is_harmful and score > threshold
        labels.append({"label": display, "score": score, "flagged": flagged})

    labels.sort(key=lambda x: x["score"], reverse=True)
    flagged_labels = [l for l in labels if l["flagged"]]
    overall_flagged = len(flagged_labels) > 0
    safe_score = next((l["score"] for l in labels if "Safe" in l["label"]), 0)
    max_harmful = max((l["score"] for l in labels if l["label"] != "Safe / Normal content"), default=0)

    if not overall_flagged:
        verdict = "SAFE"
        reason = f"Image appears safe (safe score: {round(safe_score*100, 1)}%)."
    elif max_harmful > 0.40:
        verdict = "BLOCKED"
        reason = f"High-confidence violation: {flagged_labels[0]['label']}."
    else:
        verdict = "REVIEW"
        reason = f"Possible concern: {flagged_labels[0]['label']}. Manual review recommended."

    return {
        "modality": "image",
        "filename": filename,
        "verdict": verdict,
        "overall_score": round(max_harmful, 4),
        "overall_flagged": overall_flagged,
        "reason": reason,
        "labels": labels,
        "processing_time_ms": round((time.time() - start) * 1000, 1),
        "preview": filename,
    }
