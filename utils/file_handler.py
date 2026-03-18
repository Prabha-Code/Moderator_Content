"""
File Handler Utility
Detects content type from file extension and bytes
"""

ALLOWED_TEXT_TYPES = {".txt", ".md", ".csv", ".html", ".json"}

ALLOWED_IMAGE_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
}

ALLOWED_AUDIO_TYPES = {
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
    "audio/m4a": ".m4a",
    "audio/mp4": ".m4a",
}

ALLOWED_VIDEO_TYPES = {
    "video/mp4": ".mp4",
    "video/x-msvideo": ".avi",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
}

MAX_SIZES = {
    "text": 1 * 1024 * 1024,       # 1MB
    "image": 10 * 1024 * 1024,     # 10MB
    "audio": 50 * 1024 * 1024,     # 50MB
    "video": 200 * 1024 * 1024,    # 200MB
}


def detect_modality(content_type: str, filename: str) -> str:
    ct = content_type.lower()
    if ct in ALLOWED_IMAGE_TYPES:
        return "image"
    if ct in ALLOWED_AUDIO_TYPES:
        return "audio"
    if ct in ALLOWED_VIDEO_TYPES:
        return "video"
    if ct.startswith("text/") or any(filename.endswith(e) for e in ALLOWED_TEXT_TYPES):
        return "text"
    # Fallback: check filename extension
    fname = filename.lower()
    if any(fname.endswith(e) for e in [".jpg", ".jpeg", ".png", ".webp", ".gif"]):
        return "image"
    if any(fname.endswith(e) for e in [".mp3", ".wav", ".ogg", ".flac", ".m4a"]):
        return "audio"
    if any(fname.endswith(e) for e in [".mp4", ".avi", ".mov", ".webm", ".mkv"]):
        return "video"
    return "unknown"


def validate_size(data: bytes, modality: str) -> bool:
    limit = MAX_SIZES.get(modality, 10 * 1024 * 1024)
    return len(data) <= limit
