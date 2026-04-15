"""NeuroVis Audio — FastAPI Backend
Async job queue: POST /api/analyze → poll /api/status/{id} → GET /api/result/{id}
"""
import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .pipeline import AudioBrainAnalyzer

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="NeuroVis Audio API",
    description="Analyse audio with TRIBE v2 to reveal brain activation patterns",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the frontend from /
FRONTEND = Path(__file__).parent.parent / "neurovis"
if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_index():
    index = FRONTEND / "index.html"
    return HTMLResponse(index.read_text(encoding="utf-8"))


# ── Shared state ──────────────────────────────────────────────────────────────
analyzer = AudioBrainAnalyzer(cache_folder="./cache")
jobs: dict[str, dict[str, Any]] = {}
executor = ThreadPoolExecutor(max_workers=2)

UPLOADS = Path("./uploads")
UPLOADS.mkdir(exist_ok=True)


# ── Startup: try to load model in background ──────────────────────────────────
@app.on_event("startup")
async def _startup():
    loop = asyncio.get_event_loop()
    loop.run_in_executor(executor, _load_model_safe)


def _load_model_safe():
    try:
        analyzer.load_model()
    except Exception as exc:
        logger.warning(f"TRIBE v2 not loaded (demo mode active): {exc}")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_ready": analyzer.is_ready,
        "mode": "tribe_v2" if analyzer.is_ready else "demo",
    }


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...)):
    """Receive audio, save it, kick off background analysis, return job_id."""
    job_id = str(uuid.uuid4())

    suffix = Path(audio.filename or "audio.wav").suffix.lower() or ".wav"
    audio_path = UPLOADS / f"{job_id}{suffix}"
    audio_path.write_bytes(await audio.read())

    # Convert unsupported formats like .webm from the browser to .wav
    if suffix not in [".wav", ".mp3", ".ogg", ".flac"]:
        import subprocess
        wav_path = UPLOADS / f"{job_id}.wav"
        try:
            subprocess.run([
                "ffmpeg", "-y", "-i", str(audio_path), "-ar", "16000", str(wav_path)
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            audio_path.unlink()  # remove original webm
            audio_path = wav_path
        except Exception as e:
            logger.warning(f"Failed to convert {suffix} to .wav using ffmpeg: {e}")

    jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": "Audio received, waiting to start …",
        "result": None,
    }

    loop = asyncio.get_event_loop()
    loop.run_in_executor(executor, _run, job_id, str(audio_path))

    return {"job_id": job_id, "status": "queued"}


def _run(job_id: str, audio_path: str):
    """Background worker — runs in thread pool so FastAPI stays responsive."""
    try:
        jobs[job_id].update(status="processing", message="Analysing brain response …")

        def _prog(pct, msg):
            jobs[job_id].update(progress=pct, message=msg)

        result = analyzer.analyze(audio_path, progress_cb=_prog)

        jobs[job_id].update(
            status="completed", progress=100,
            message="Analysis complete ✓", result=result,
        )
    except Exception as exc:
        logger.exception(f"Analysis failed for job {job_id}")
        jobs[job_id].update(status="failed", message=str(exc))


@app.get("/api/status/{job_id}")
async def status(job_id: str):
    _require(job_id)
    j = jobs[job_id]
    return {"job_id": job_id, "status": j["status"],
            "progress": j["progress"], "message": j["message"]}


@app.get("/api/result/{job_id}")
async def result(job_id: str):
    _require(job_id)
    j = jobs[job_id]
    if j["status"] != "completed":
        raise HTTPException(status_code=202, detail="Analysis not complete yet")
    return j["result"]


def _require(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
