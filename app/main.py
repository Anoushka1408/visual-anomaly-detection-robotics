"""
Robot perception API: upload a camera frame, get the PatchCore anomaly score, a heatmap,
the Normal / Caution / Halt state and a camera-health check.

Run from the project root:
    uvicorn app.main:app --port 8000            (real model; needs app/config.json)
    $env:MOCK="1"; uvicorn app.main:app --port 8000   (PowerShell; fake model, to test the plumbing)
Then open http://127.0.0.1:8000
"""
import base64
import io
import json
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
from PIL import Image

from app.quality import quality_flags, quality_metrics
from app.decisions import COMMANDS, StreamDecision, apply_quality_guard, score_state
from app.video import VideoError, analyse_video

HERE = Path(__file__).resolve().parent
MOCK = os.environ.get("MOCK") == "1"
MAX_BYTES = 15 * 1024 * 1024
MAX_CLIP_BYTES = 50 * 1024 * 1024
MAX_CLIP_FRAMES = 120

DEFAULT_CFG = {
    "caution": 56.0, "halt": 80.0, "ckpt": "",
    "quality": {"sharpness_min": 20.0, "brightness_min": 30.0,
                "brightness_max": 220.0, "dark_fraction_max": 0.05},
}
cfg_path = HERE / "config.json"
if cfg_path.exists():
    CONFIG = json.loads(cfg_path.read_text())
elif MOCK:
    CONFIG = DEFAULT_CFG
else:
    raise SystemExit("app/config.json not found. Run scripts/make_thresholds.py first "
                     "(or set MOCK=1 to test with a fake model).")


class MockDetector:
    """Fake model for testing the API and dashboard. Scores are NOT meaningful."""
    name = "mock"

    def run(self, img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        small = cv2.resize(gray, (224, 224))
        local = np.abs(small - cv2.GaussianBlur(small, (0, 0), 12))
        amap = cv2.GaussianBlur(local, (0, 0), 6)
        score = CONFIG["caution"] * (0.5 + 1.6 * min(1.0, float(small.std()) / 80.0))
        amap = amap / (amap.max() + 1e-6) * score
        return float(score), amap


class PatchcoreDetector:
    name = "patchcore"

    def __init__(self):
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
        self.model = Patchcore(pre_trained=True, post_processor=False,
                               evaluator=False, visualizer=False,
                               pre_processor=Patchcore.configure_pre_processor(image_size=(256, 256)))
        self.engine = Engine(default_root_dir=str(HERE / "_work"))
        self.ckpt = os.environ.get("PATCHCORE_CKPT") or CONFIG["ckpt"]
        self.first = True

    def run(self, img_bgr):
        from anomalib.data import PredictDataset
        from torch.utils.data import DataLoader
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frame.png"
            cv2.imwrite(str(path), img_bgr)
            ds = PredictDataset(path=path)
            dl = DataLoader(ds, batch_size=1, num_workers=0, collate_fn=ds.collate_fn)
            preds = self.engine.predict(model=self.model, dataloaders=dl,
                                        ckpt_path=self.ckpt if self.first else None)
        self.first = False
        b = preds[0]
        score = float(b.pred_score.reshape(-1)[0])
        if b.anomaly_map is None:
            raise RuntimeError("model returned no anomaly map")
        amap = np.asarray(b.anomaly_map.detach().cpu()).squeeze().astype(np.float32)
        return score, amap


detector = None
lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    global detector
    detector = MockDetector() if MOCK else PatchcoreDetector()
    if not MOCK:  # warm-up: loads the checkpoint now, so the first upload is not slow
        print("Loading model checkpoint...")
        detector.run(np.full((512, 512, 3), 128, np.uint8))
        print("Model ready.")
    yield


app = FastAPI(title="Robot perception: visual anomaly detection", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def png_b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def anomalous_region(amap):
    """Bounding box of the strongest connected hot region (fractions of the displayed full frame).
    A heuristic: Hazards&Robots has no pixel masks, so this is not validated."""
    if amap.max() <= 0:
        return None
    mask = (amap >= 0.7 * amap.max()).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    H, W = amap.shape
    return {"x0": x / W, "y0": y / H, "x1": (x + w) / W, "y1": (y + h) / H}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health():
    return {"mock": MOCK, "detector": detector.name if detector else None,
            "caution": CONFIG["caution"], "halt": CONFIG["halt"],
            "heatmap_scale": CONFIG["halt"] * 1.25,
            "clip_limits": {"max_bytes": MAX_CLIP_BYTES, "max_frames": MAX_CLIP_FRAMES}}


def analyse_frame(img, stream=None):
    """Shared rendering and camera-health guard for images and clip frames."""
    t0 = time.perf_counter()
    with lock:  # the model is not thread-safe
        score, amap = detector.run(img)
    latency = (time.perf_counter() - t0) * 1000

    if amap.shape != (224, 224):
        amap = cv2.resize(amap, (224, 224))
    vmax = CONFIG["halt"] * 1.25
    heat = (np.clip(amap / vmax, 0, 1) * 255).astype(np.uint8)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # The serving model resizes the full frame to 256 square without a crop.
    # Display both the frame and map at 224 square with the same full-frame geometry.
    # Keep the crop_png response key for API compatibility.
    crop = np.array(Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR))

    state = score_state(score, CONFIG["caution"], CONFIG["halt"])
    temporal_score, fsm_state = stream.update(score) if stream else (score, state)
    temporal_state = score_state(temporal_score, CONFIG["caution"], CONFIG["halt"])
    m = quality_metrics(img)
    flags = quality_flags(m, CONFIG["quality"])
    health = "suspect" if flags else "ok"
    final, reason = apply_quality_guard(fsm_state, flags)

    return {
        "score": round(score, 3), "state": state,
        "temporal_score": round(temporal_score, 3), "temporal_state": temporal_state,
        "fsm_state": fsm_state, "final_state": final, "reason": reason,
        "command": COMMANDS[final],
        "thresholds": {"caution": CONFIG["caution"], "halt": CONFIG["halt"]},
        "heatmap_scale": vmax,
        "heatmap_png": png_b64(heat), "crop_png": png_b64(crop),
        "region": anomalous_region(amap) if state != "NORMAL" else None,
        "quality": {**{k: round(v, 3) for k, v in m.items()}, "flags": flags,
                    "camera_health": health},
        "latency_ms": round(latency, 1), "detector": detector.name,
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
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
    return analyse_frame(img)


@app.post("/predict/clip")
def predict_clip(
    file: UploadFile = File(...),
    method: Annotated[Literal["raw", "mean", "median", "ema"], Form()] = "raw",
    window: Annotated[int, Form(ge=1, le=60)] = 5,
    alpha: Annotated[float, Form(gt=0, le=1)] = 0.3,
    caution_frames: Annotated[int, Form(ge=1, le=30)] = 1,
    halt_frames: Annotated[int, Form(ge=1, le=30)] = 1,
    release_frames: Annotated[int, Form(ge=1, le=30)] = 1,
    frame_step: Annotated[int, Form(ge=1, le=30)] = 3,
    max_frames: Annotated[int, Form(ge=1, le=MAX_CLIP_FRAMES)] = 60,
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(415, "Choose an MP4, AVI, MOV, MKV or WebM video")
    policy = dict(method=method, window=window, alpha=alpha, caution_frames=caution_frames,
                  halt_frames=halt_frames, release_frames=release_frames)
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
            result = analyse_video(path, lambda image: analyse_frame(image, stream),
                                   frame_step, max_frames)
        except (VideoError, cv2.error) as error:
            raise HTTPException(400, str(error)) from error
    return {
        **result, "policy": policy, "detector": detector.name,
        "policy_note": "Demo settings; independent deployment calibration is pending.",
        "state_counts": {state: sum(f["final_state"] == state for f in result["frames"])
                         for state in ("NORMAL", "CAUTION", "HALT")},
    }
