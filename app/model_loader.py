import logging
import os
from pathlib import Path

import gdown
import tensorflow as tf

logger = logging.getLogger("oral-api")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/EfficientNetB3_best.keras"))
DEFAULT_DRIVE_ID = "1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5"
MODEL_DRIVE_ID = os.getenv("MODEL_DRIVE_ID") or DEFAULT_DRIVE_ID

CLASS_NAMES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Mouth Ulcer",
    "Tooth Discoloration",
    "hypodontia",
]
IMG_SIZE = (224, 224)


def download_model() -> None:
    """Download the model from Google Drive if it is not available locally."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        logger.info("Model found at %s", MODEL_PATH)
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading model from Google Drive...")
    out = gdown.download(id=MODEL_DRIVE_ID, output=str(MODEL_PATH), quiet=False)
    if out is None or not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
        raise RuntimeError(
            "Model download failed. Make sure the Drive file is shared as "
            "'Anyone with the link' (Viewer)."
        )


def load_model() -> tf.keras.Model:
    download_model()
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    logger.info("Model loaded. Input shape: %s", model.input_shape)
    return model
