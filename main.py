"""
Shield — AI Content Moderation System
Main FastAPI entry point
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import time

from backend.text_model import moderate_text
from backend.image_model import moderate_image
from backend.audio_model import moderate_audio
from backend.video_pipeline import moderate_video
from utils.file_handler import detect_modality, validate_size

app = FastAPI(
    title="Shield — AI Content Moderation API",
    description="Multi-modal content moderation: Text, Image, Audio, Video",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory session log ──────────────────────────────────────────────────────
moderation_log = []
session_stats = {"total": 0, "safe": 0, "review": 0, "blocked": 0,
                 "text": 0, "image": 0, "audio": 0, "video": 0}


def record(result: dict):
    moderation_log.insert(0, {**result, "logged_at": time.time()})
    if len(moderation_log) > 500:
        moderation_log.pop()
    session_stats["total"] += 1
    v = result.get("verdict", "SAFE").upper()
    if v == "SAFE":    session_stats["safe"] += 1
    elif v == "REVIEW": session_stats["review"] += 1
    elif v == "BLOCKED": session_stats["blocked"] += 1
    m = result.get("modality", "text")
    session_stats[m] = session_stats.get(m, 0) + 1


# ── Text endpoint ──────────────────────────────────────────────────────────────
class TextRequest(BaseModel):
    text: str


@app.post("/moderate/text")
async def api_moderate_text(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(400, "Text cannot be empty")
    result = moderate_text(req.text)
    record(result)
    return result


# ── Image endpoint ─────────────────────────────────────────────────────────────
@app.post("/moderate/image")
async def api_moderate_image(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(400, "Image too large (max 10MB)")
    result = moderate_image(data, filename=file.filename or "image")
    record(result)
    return result


# ── Audio endpoint ─────────────────────────────────────────────────────────────
@app.post("/moderate/audio")
async def api_moderate_audio(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(400, "Audio too large (max 50MB)")
    result = moderate_audio(data, filename=file.filename or "audio", content_type=file.content_type or "audio/mpeg")
    record(result)
    return result


# ── Video endpoint ─────────────────────────────────────────────────────────────
@app.post("/moderate/video")
async def api_moderate_video(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 200 * 1024 * 1024:
        raise HTTPException(400, "Video too large (max 200MB)")
    result = moderate_video(data, filename=file.filename or "video.mp4")
    record(result)
    return result


# ── Auto-detect endpoint (upload anything) ─────────────────────────────────────
@app.post("/moderate/auto")
async def api_moderate_auto(file: UploadFile = File(...)):
    data = await file.read()
    modality = detect_modality(file.content_type or "", file.filename or "")
    if modality == "unknown":
        raise HTTPException(400, "Unsupported file type. Use: image, audio, video, or text file.")
    if not validate_size(data, modality):
        raise HTTPException(400, f"File too large for {modality}")
    if modality == "image":
        result = moderate_image(data, filename=file.filename)
    elif modality == "audio":
        result = moderate_audio(data, filename=file.filename, content_type=file.content_type)
    elif modality == "video":
        result = moderate_video(data, filename=file.filename)
    else:
        text = data.decode("utf-8", errors="replace")
        result = moderate_text(text)
    record(result)
    return result


# ── Stats & Log ────────────────────────────────────────────────────────────────
@app.get("/stats")
async def get_stats():
    return session_stats


@app.get("/log")
async def get_log(limit: int = 50):
    return moderation_log[:limit]


@app.delete("/log")
async def clear_log():
    moderation_log.clear()
    for k in session_stats:
        session_stats[k] = 0
    return {"cleared": True}


@app.get("/health")
async def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/")
async def root():
    return {
        "name": "Shield — AI Content Moderation",
        "endpoints": {
            "POST /moderate/text": "Moderate text",
            "POST /moderate/image": "Moderate image",
            "POST /moderate/audio": "Moderate audio (Whisper STT + toxicity)",
            "POST /moderate/video": "Moderate video (frames + audio pipeline)",
            "POST /moderate/auto": "Auto-detect modality and moderate",
            "GET /stats": "Session statistics",
            "GET /log": "Moderation log",
        }
    }
