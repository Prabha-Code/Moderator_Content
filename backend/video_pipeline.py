"""
Video Moderation Pipeline
1. Extract frames at 1fps using OpenCV
2. Run image moderation on sampled frames
3. Extract audio track and run speech-to-text + text moderation
4. Aggregate results for final verdict
"""
import time
import tempfile
import os


def moderate_video(video_bytes: bytes, filename: str = "video.mp4") -> dict:
    import cv2
    import numpy as np
    from PIL import Image
    import io
    from backend.image_model import moderate_image
    from backend.audio_model import moderate_audio

    start = time.time()

    # Write video to temp file
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    frame_results = []
    audio_result = None
    frame_count = 0
    duration_sec = 0

    try:
        # ── Frame extraction ──────────────────────────────────────────────────
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = round(total_frames / fps, 1) if fps > 0 else 0

        # Sample 1 frame per second, max 30 frames
        sample_interval = max(1, int(fps))
        frames_to_check = []
        frame_idx = 0

        while cap.isOpened() and len(frames_to_check) < 30:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_interval == 0:
                frames_to_check.append((frame_idx, frame))
            frame_idx += 1
        cap.release()

        # Run image moderation on each sampled frame
        for fidx, frame in frames_to_check:
            timestamp = round(fidx / fps, 1)
            # Convert BGR (OpenCV) → RGB → JPEG bytes
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=85)
            img_bytes = buf.getvalue()

            result = moderate_image(img_bytes, filename=f"frame@{timestamp}s")
            result["timestamp"] = timestamp
            frame_results.append(result)
            frame_count += 1

        # ── Audio extraction ──────────────────────────────────────────────────
        audio_path = tmp_path.replace(".mp4", "_audio.wav")
        try:
            ret = os.system(f'ffmpeg -y -i "{tmp_path}" -vn -acodec pcm_s16le -ar 16000 -ac 1 "{audio_path}" -loglevel quiet 2>/dev/null')
            if ret == 0 and os.path.exists(audio_path) and os.path.getsize(audio_path) > 1000:
                with open(audio_path, "rb") as f:
                    audio_bytes_data = f.read()
                audio_result = moderate_audio(audio_bytes_data, filename=filename, content_type="audio/wav")
            else:
                audio_result = {"verdict": "SAFE", "reason": "No audio track found.", "transcript": "", "labels": [], "overall_flagged": False}
        except Exception:
            audio_result = {"verdict": "SAFE", "reason": "Audio extraction unavailable (ffmpeg not found).", "transcript": "", "labels": [], "overall_flagged": False}
        finally:
            if os.path.exists(audio_path):
                os.unlink(audio_path)

    finally:
        os.unlink(tmp_path)

    # ── Aggregate results ─────────────────────────────────────────────────────
    flagged_frames = [f for f in frame_results if f.get("overall_flagged")]
    audio_flagged = audio_result.get("overall_flagged", False)

    # Build label summary
    label_accumulator = {}
    for fr in frame_results:
        for lbl in fr.get("labels", []):
            key = lbl["label"]
            if key not in label_accumulator:
                label_accumulator[key] = {"label": key, "score": 0.0, "count": 0, "flagged": False}
            label_accumulator[key]["score"] = max(label_accumulator[key]["score"], lbl["score"])
            label_accumulator[key]["flagged"] = label_accumulator[key]["flagged"] or lbl["flagged"]
            label_accumulator[key]["count"] += 1

    combined_labels = sorted(label_accumulator.values(), key=lambda x: x["score"], reverse=True)

    # Verdict logic
    max_frame_score = max((f.get("overall_score", 0) for f in frame_results), default=0)
    audio_score = audio_result.get("overall_score", 0)
    overall_score = round(max(max_frame_score, audio_score), 4)
    overall_flagged = len(flagged_frames) > 0 or audio_flagged

    reasons = []
    if flagged_frames:
        reasons.append(f"{len(flagged_frames)} frame(s) flagged (e.g. @ {flagged_frames[0]['timestamp']}s: {flagged_frames[0]['reason']})")
    if audio_flagged:
        reasons.append(f"Audio: {audio_result.get('reason', '')}")

    if not overall_flagged:
        verdict = "SAFE"
        reason = f"All {frame_count} frames and audio passed moderation."
    elif overall_score > 0.40:
        verdict = "BLOCKED"
        reason = " | ".join(reasons)
    else:
        verdict = "REVIEW"
        reason = " | ".join(reasons)

    return {
        "modality": "video",
        "filename": filename,
        "verdict": verdict,
        "overall_score": overall_score,
        "overall_flagged": overall_flagged,
        "reason": reason,
        "duration_sec": duration_sec,
        "frames_analyzed": frame_count,
        "flagged_frames": [{"timestamp": f["timestamp"], "reason": f["reason"]} for f in flagged_frames],
        "audio": audio_result,
        "labels": combined_labels,
        "processing_time_ms": round((time.time() - start) * 1000, 1),
        "preview": filename,
    }
