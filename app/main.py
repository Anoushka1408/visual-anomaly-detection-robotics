"""Serve image and clip inference with heatmaps and behaviour recommendations."""

import json
import hashlib
import math
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.quality import quality_flags, quality_metrics
from app.decisions import COMMANDS, StreamDecision, apply_quality_guard, score_state
from app.video import VideoError, analyse_video
from app.detectors import MockDetector, PatchcoreDetector, ModelCatalog
from app.rendering import anomalous_region, render_frame

HERE = Path(__file__).resolve().parent
MOCK = os.environ.get("MOCK") == "1"
MAX_BYTES = 15 * 1024 * 1024
MAX_CLIP_BYTES = 50 * 1024 * 1024
MAX_CLIP_FRAMES = 120

DEFAULT_CFG = {
    "caution": 56.0,
    "halt": 80.0,
    "ckpt": "",
    "quality": {
        "sharpness_min": 20.0,
        "brightness_min": 30.0,
        "brightness_max": 220.0,
        "dark_fraction_max": 0.05,
    },
}
cfg_path = Path(os.environ.get("PATCHCORE_CONFIG", HERE / "config.json"))
if cfg_path.exists():
    CONFIG = json.loads(cfg_path.read_text())
elif MOCK:
    CONFIG = DEFAULT_CFG
else:
    raise SystemExit(
        "app/config.json not found. Restore the supplied configuration "
        "(or set MOCK=1 to test with a fake model)."
    )


def validate_profile(config, checkpoint=None):
    """Validate thresholds and bind them to the checkpoint used for calibration."""
    size = config.get("image_size", 256)
    if size not in (256, 512):
        raise ValueError("Profile image_size must be 256 or 512")
    caution, halt = float(config["caution"]), float(config["halt"])
    if not (math.isfinite(caution) and math.isfinite(halt) and 0 < caution < halt):
        raise ValueError("Profile thresholds must be finite and 0 < caution < halt")
    expected = config.get("checkpoint_sha256")
    if checkpoint is not None and expected:
        with Path(checkpoint).open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != expected:
            raise ValueError("Checkpoint differs from the calibrated model profile")
    return size


validate_profile(CONFIG)


detector = None
lock = threading.Lock()
catalog = ModelCatalog(CONFIG.get("live_models", []), HERE.parent, MOCK)


@asynccontextmanager
async def lifespan(app):
    global detector
    checkpoint = os.environ.get("PATCHCORE_CKPT") or CONFIG["ckpt"]
    if checkpoint and not Path(checkpoint).is_absolute():
        checkpoint = HERE.parent / checkpoint
    image_size = validate_profile(CONFIG, None if MOCK else checkpoint)
    detector = (
        MockDetector(CONFIG["caution"])
        if MOCK
        else PatchcoreDetector(
            checkpoint, HERE / "_work", image_size=image_size, pre_trained=False
        )
    )
    if not MOCK:  # warm-up: loads the checkpoint now, so the first upload is not slow
        print("Loading model checkpoint...")
        detector.run(np.full((512, 512, 3), 128, np.uint8))
        print("Model ready.")
    yield


app = FastAPI(title="Robot perception: visual anomaly detection", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health():
    return {
        "mock": MOCK,
        "detector": detector.name if detector else None,
        "caution": CONFIG["caution"],
        "halt": CONFIG["halt"],
        "examples": CONFIG.get("examples", []),
        "profile": {
            "name": CONFIG.get("name", "Historical PatchCore prototype"),
            "image_size": CONFIG.get("image_size", 256),
            "checkpoint_verified": bool(
                not MOCK and detector and CONFIG.get("checkpoint_sha256")
            ),
            "note": CONFIG.get("note", "Custom exploratory policy")
            + " "
            + CONFIG.get("quality_note", ""),
        },
        "heatmap_scale": CONFIG["halt"] * 1.25,
        "clip_limits": {"max_bytes": MAX_CLIP_BYTES, "max_frames": MAX_CLIP_FRAMES},
    }


def analyse_frame(img, stream=None):
    """Score a BGR frame, then apply temporal decisions and the quality warning.

    A stream belongs to one clip. Returned states use full-precision scores;
    rounding is only for display. Model inference is serialized across requests.
    """
    started = time.perf_counter()
    with lock:  # the model is not thread-safe
        score, amap = detector.run(img)
    latency = (time.perf_counter() - started) * 1000

    vmax = CONFIG["halt"] * 1.25
    frame_png, heatmap_png, amap = render_frame(img, amap, vmax)

    state = score_state(score, CONFIG["caution"], CONFIG["halt"])
    temporal_score, fsm_state = stream.update(score) if stream else (score, state)
    temporal_state = score_state(temporal_score, CONFIG["caution"], CONFIG["halt"])
    quality = quality_metrics(img)
    flags = quality_flags(quality, CONFIG["quality"])
    health = "suspect" if flags else "ok"
    final, reason = apply_quality_guard(fsm_state, flags)

    return {
        "score": round(score, 3),
        "state": state,
        "temporal_score": round(temporal_score, 3),
        "temporal_state": temporal_state,
        "fsm_state": fsm_state,
        "final_state": final,
        "reason": reason,
        "command": COMMANDS[final],
        "thresholds": {"caution": CONFIG["caution"], "halt": CONFIG["halt"]},
        "heatmap_scale": vmax,
        "heatmap_png": heatmap_png,
        "crop_png": frame_png,
        "region": anomalous_region(amap) if state != "NORMAL" else None,
        "quality": {
            **{k: round(v, 3) for k, v in quality.items()},
            "flags": flags,
            "camera_health": health,
        },
        "latency_ms": round(latency, 1),
        "detector": detector.name,
    }


@app.get("/models")
def models():
    return {"models": catalog.public_profiles(), "mock": MOCK}


def analyse_selected(img, model_id):
    """Use a pinned model and its own threshold; never fall back to the robot model."""
    started = time.perf_counter()
    try:
        with lock:
            profile, selected = catalog.get(model_id)
            score, amap = selected.run(img)
    except KeyError:
        raise HTTPException(422, "Unknown model profile") from None
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(503, str(error)) from error
    threshold = profile["threshold"]
    if not math.isfinite(score) or not np.isfinite(amap).all():
        raise HTTPException(503, "Model returned invalid scores")
    state = "HALT" if score >= threshold else "NORMAL"
    display = img
    if profile["crop_size"]:
        size, crop = profile["image_size"], profile["crop_size"]
        display = cv2.resize(img, (size, size))
        offset = (size - crop) // 2
        display = display[offset : offset + crop, offset : offset + crop]
    frame_png, heatmap_png, display_map = render_frame(display, amap, threshold * 1.25)
    return {
        "score": round(score, 6),
        "state": state,
        "temporal_score": round(score, 6),
        "temporal_state": state,
        "fsm_state": state,
        "final_state": state,
        "decision_label": "ANOMALY" if state == "HALT" else "NORMAL",
        "decision_kind": "image_comparison",
        "model_id": model_id,
        "model_name": profile["name"],
        "dataset": profile["dataset"],
        "reason": profile["note"],
        "command": "Inspect the highlighted region"
        if state == "HALT"
        else "No anomaly flagged at this model's threshold",
        "thresholds": {"caution": threshold, "halt": threshold},
        "heatmap_scale": threshold * 1.25,
        "heatmap_png": heatmap_png,
        "crop_png": frame_png,
        "region": anomalous_region(display_map) if state == "HALT" else None,
        "quality": {
            **quality_metrics(img),
            "flags": [],
            "camera_health": "not calibrated for this profile",
        },
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "detector": selected.name,
        "mock": MOCK,
        "checkpoint_verified": not MOCK,
    }


@app.post("/predict")
def predict(file: UploadFile = File(...), model_id: Annotated[str, Form()] = ""):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 15 MB")
    if not data:
        raise HTTPException(400, "Image file is empty")
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        raise HTTPException(400, "Could not read that file as an image")
    return analyse_selected(img, model_id) if model_id else analyse_frame(img)


@app.post("/predict/clip")
def predict_clip(
    file: UploadFile = File(...),
    model_id: Annotated[str, Form()] = "",
    method: Annotated[Literal["raw", "mean", "median", "ema"], Form()] = "raw",
    window: Annotated[int, Form(ge=1, le=60)] = 5,
    alpha: Annotated[float, Form(gt=0, le=1)] = 0.3,
    caution_frames: Annotated[int, Form(ge=1, le=30)] = 1,
    halt_frames: Annotated[int, Form(ge=1, le=30)] = 1,
    release_frames: Annotated[int, Form(ge=1, le=30)] = 1,
    frame_step: Annotated[int, Form(ge=1, le=30)] = 3,
    max_frames: Annotated[int, Form(ge=1, le=MAX_CLIP_FRAMES)] = 60,
):
    if model_id:
        raise HTTPException(
            422, "Clip decisions are supported only by the default robot profile"
        )
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(415, "Choose an MP4, AVI, MOV, MKV or WebM video")
    policy = dict(
        method=method,
        window=window,
        alpha=alpha,
        caution_frames=caution_frames,
        halt_frames=halt_frames,
        release_frames=release_frames,
    )
    stream = StreamDecision(CONFIG["caution"], CONFIG["halt"], **policy)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / ("clip" + suffix)
        size = 0
        with path.open("wb") as target:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_CLIP_BYTES:
                    raise HTTPException(413, "Video larger than 50 MB")
                target.write(chunk)
        if size == 0:
            raise HTTPException(400, "Video file is empty")
        try:
            result = analyse_video(
                path, lambda image: analyse_frame(image, stream), frame_step, max_frames
            )
        except (VideoError, cv2.error) as error:
            raise HTTPException(400, str(error)) from error
    return {
        **result,
        "policy": policy,
        "detector": detector.name,
        "policy_note": "Demo settings; independent deployment calibration is pending.",
        "state_counts": {
            state: sum(f["final_state"] == state for f in result["frames"])
            for state in ("NORMAL", "CAUTION", "HALT")
        },
    }
