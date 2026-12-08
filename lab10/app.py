"""FastAPI inference service for the Lab 8 Fashion-MNIST ONNX model."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException, Request
import numpy as np
import onnxruntime as ort

from lab10.preprocess import preprocess_image, softmax

# Default paths relative to lab10/
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.onnx"
DEFAULT_LOG_PATH = BASE_DIR / "logs" / "requests.jsonl"

# Shared state so the model is loaded once at startup
state: dict = {"session": None, "input_name": None, "output_name": None}


def get_log_path() -> Path:
    """Return request log path (overridable via env var for tests)."""
    return Path(os.environ.get("LAB10_LOG_PATH", str(DEFAULT_LOG_PATH)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ONNX model once when the server starts."""
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    state["session"] = session
    state["input_name"] = session.get_inputs()[0].name
    state["output_name"] = session.get_outputs()[0].name
    yield
    state["session"] = None


app = FastAPI(title="Fashion-MNIST Inference Service", lifespan=lifespan)


@app.get("/health")
def health():
    """Simple health check endpoint."""
    return {"status": "ok", "model_loaded": state["session"] is not None}


@app.post("/predict")
async def predict(request: Request):
    """Validate input, run inference, log the request, and return 10 class probabilities."""
    if state["session"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    # Parse JSON body safely and return HTTP 400 on malformed JSON
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.") from exc

    if not isinstance(body, dict) or "image" not in body:
        raise HTTPException(status_code=400, detail="Payload must be a JSON object with an 'image' field.")

    # Validate shape and pixel range [0.0, 1.0]
    try:
        tensor = preprocess_image(body["image"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Run ONNX inference and measure latency
    start = time.perf_counter()
    logits = state["session"].run([state["output_name"]], {state["input_name"]: tensor})[0][0]
    latency_ms = (time.perf_counter() - start) * 1000.0

    probs = softmax(logits)
    prediction = int(np.argmax(probs))
    confidence = float(probs[prediction])

    # Compute input hash and mean pixel brightness for monitoring/drift detection
    raw_arr = np.asarray(body["image"], dtype=np.float32)
    input_hash = hashlib.sha256(raw_arr.tobytes()).hexdigest()[:16]
    input_mean = float(raw_arr.mean())

    # Append request record to logs/requests.jsonl
    log_record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "input_hash": input_hash,
        "input_mean": round(input_mean, 6),
        "prediction": prediction,
        "confidence": round(confidence, 6),
        "latency_ms": round(latency_ms, 4),
    }
    log_path = get_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_record) + "\n")

    return {
        "probabilities": [float(p) for p in probs],
        "predicted_class": prediction,
        "confidence": confidence,
    }
