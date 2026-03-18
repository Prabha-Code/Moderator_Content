# 🛡 Shield — AI Content Moderation System
### Full-Stack Multi-Modal Content Moderation Prototype

---

## 🗂 Project Structure

```
shield/
├── backend/
│   ├── __init__.py
│   ├── text_model.py       ← toxic-bert (HuggingFace)
│   ├── image_model.py      ← CLIP zero-shot (OpenAI)
│   ├── audio_model.py      ← Whisper STT + toxic-bert
│   └── video_pipeline.py  ← OpenCV frames + audio pipeline
├── utils/
│   ├── __init__.py
│   └── file_handler.py    ← Auto-detect modality
├── frontend/
│   └── index.html         ← Full dashboard UI
├── main.py                ← FastAPI app
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### Step 1 — Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate         # Windows
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```
> ⚠️ First run downloads ~2-3GB of model weights (Whisper base + CLIP + toxic-bert).
> They are cached locally after the first download.

### Step 3 — Install ffmpeg (for audio/video)
```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# Mac
brew install ffmpeg

# Windows — download from https://ffmpeg.org/download.html
# and add to PATH
```

### Step 4 — Start backend
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Step 5 — Open frontend
Open `frontend/index.html` in your browser.
The dashboard auto-connects to `http://localhost:8000`.

---

## 🧠 AI Models Used

| Modality | Model | Task |
|----------|-------|------|
| Text | `unitary/toxic-bert` | Multi-label toxicity (6 categories) |
| Image | `openai/clip-vit-base-patch32` | Zero-shot harmful content detection |
| Audio | `openai/whisper` (base) | Speech-to-text transcription |
| Audio | `unitary/toxic-bert` | Transcript moderation |
| Video | `cv2` (OpenCV) | Frame extraction at 1fps |
| Video | CLIP + Whisper + toxic-bert | Full pipeline |

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/moderate/text` | Text moderation |
| POST | `/moderate/image` | Image moderation |
| POST | `/moderate/audio` | Audio: STT + moderation |
| POST | `/moderate/video` | Video: frames + audio |
| POST | `/moderate/auto` | Auto-detect and moderate |
| GET | `/stats` | Session statistics |
| GET | `/log` | Moderation log |
| DELETE | `/log` | Clear log |
| GET | `/health` | Health check |
| GET | `/docs` | Swagger UI |

---

## ⚖️ Verdict System

| Verdict | Score | Action |
|---------|-------|--------|
| ✅ SAFE | < threshold | Auto-approve |
| ⚠️ REVIEW | borderline | Route to human queue |
| 🚫 BLOCKED | > 0.80 | Auto-block |

---

## 🏗 Architecture

```
User Upload
    ↓
Auto-detect modality
    ↓
┌───────────────────────────────────────┐
│  TEXT   →  toxic-bert  →  Labels      │
│  IMAGE  →  CLIP        →  Categories  │
│  AUDIO  →  Whisper STT → toxic-bert  │
│  VIDEO  →  OpenCV frames + Audio pipe │
└───────────────────────────────────────┘
    ↓
Verdict (SAFE / REVIEW / BLOCKED)
    ↓
Confidence Score + Explanation
    ↓
Dashboard + Log
```

---

## 🏆 Enterprise Features (for judges)

- **On-premise**: All AI runs locally — no cloud API calls, no data leaks
- **Explainability**: Every verdict includes category scores + human-readable reason
- **Three-tier verdicts**: Maps to real moderation workflows
- **Session analytics**: Real-time dashboard with modality breakdown
- **Auto-detection**: Upload anything — modality is auto-identified
- **Audit log**: Full record of all moderation decisions
- **Scalable**: `uvicorn main:app --workers 4` for multi-core production

---

## 🧪 Quick Test (curl)

```bash
# Text
curl -X POST http://localhost:8000/moderate/text \
  -H "Content-Type: application/json" \
  -d '{"text": "I hate you so much you worthless idiot"}'

# Image
curl -X POST http://localhost:8000/moderate/image \
  -F "file=@/path/to/image.jpg"

# Audio
curl -X POST http://localhost:8000/moderate/audio \
  -F "file=@/path/to/audio.mp3"

# Video
curl -X POST http://localhost:8000/moderate/video \
  -F "file=@/path/to/video.mp4"

# Auto-detect
curl -X POST http://localhost:8000/moderate/auto \
  -F "file=@/path/to/anything"
```
