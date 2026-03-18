"""
Audio Moderation Module
Pipeline: Audio file → Whisper (speech-to-text) → toxic-bert (text moderation)
Supports: MP3, WAV, M4A, OGG, FLAC
"""
import time
import tempfile
import os


_whisper_model = None


def _get_whisper():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        _whisper_model = whisper.load_model("base")
    return _whisper_model


def moderate_audio(audio_bytes: bytes, filename: str = "audio", content_type: str = "audio/mpeg") -> dict:
    from backend.text_model import moderate_text

    start = time.time()

    # Determine file extension
    ext_map = {
        "audio/mpeg": ".mp3",
        "audio/mp3": ".mp3",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/mp4": ".m4a",
        "audio/m4a": ".m4a",
        "audio/ogg": ".ogg",
        "audio/flac": ".flac",
        "video/mp4": ".mp4",
    }
    ext = ext_map.get(content_type, ".mp3")

    # Save to temp file for Whisper
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        whisper_model = _get_whisper()
        result = whisper_model.transcribe(tmp_path, fp16=False)
        transcript = result.get("text", "").strip()
        language = result.get("language", "unknown")
    except Exception as e:
        return {"error": f"Transcription failed: {str(e)}"}
    finally:
        os.unlink(tmp_path)

    transcription_time = round((time.time() - start) * 1000, 1)

    if not transcript:
        return {
            "modality": "audio",
            "filename": filename,
            "verdict": "SAFE",
            "overall_score": 0.0,
            "overall_flagged": False,
            "reason": "No speech detected in audio.",
            "transcript": "",
            "language": language,
            "labels": [],
            "processing_time_ms": transcription_time,
            "preview": filename,
        }

    # Run text moderation on transcript
    text_result = moderate_text(transcript)

    total_time = round((time.time() - start) * 1000, 1)

    return {
        "modality": "audio",
        "filename": filename,
        "verdict": text_result["verdict"],
        "overall_score": text_result["overall_score"],
        "overall_flagged": text_result["overall_flagged"],
        "reason": f"Audio transcript moderated. {text_result['reason']}",
        "transcript": transcript,
        "language": language,
        "labels": text_result["labels"],
        "processing_time_ms": total_time,
        "transcription_ms": transcription_time,
        "preview": transcript[:100] + ("..." if len(transcript) > 100 else ""),
    }
