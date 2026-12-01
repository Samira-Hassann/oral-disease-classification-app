import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from app.model_loader import CLASS_NAMES, IMG_SIZE, load_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("oral-api")

STATIC_DIR = Path(__file__).parent / "static"
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/webp"}
LOW_CONFIDENCE_THRESHOLD = 0.60

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model()
    # warm-up: أول predict بيبقى بطيء
    state["model"](np.zeros((1, *IMG_SIZE, 3), dtype="float32"), training=False)
    logger.info("API ready.")
    yield
    state.clear()


app = FastAPI(
    title="Oral Disease Classification API",
    description="Classifies oral images into 6 classes using EfficientNetB3. "
    "For educational purposes only - not a medical diagnosis.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def preprocess(image_bytes: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")
    # يحوّل RGBA/Grayscale لـ RGB (في الداتا فيه 32 صورة RGBA)
    img = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    # EfficientNet في Keras فيه preprocessing جواه، فبنديله قيم 0-255 مباشرة.
    arr = np.asarray(img, dtype="float32")
    return np.expand_dims(arr, axis=0)


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api")
def api_info():
    return {"message": "Oral Disease Classification API", "docs": "/docs", "classes": CLASS_NAMES}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.content_type}")
    data = await file.read()
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB).")

    x = preprocess(data)
    start = time.perf_counter()
    probs = np.asarray(state["model"](x, training=False), dtype="float32")[0]
    latency_ms = (time.perf_counter() - start) * 1000

    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    return {
        "predicted_class": CLASS_NAMES[idx],
        "confidence": round(confidence, 4),
        "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, probs)},
        "inference_time_ms": round(latency_ms, 2),
        "disclaimer": "Educational use only. Not a medical diagnosis.",
    }
