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

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from app.quality import quality_flags, quality_metrics

HERE = Path(__file__).resolve().parent
MOCK = os.environ.get("MOCK") == "1"
MAX_BYTES = 15 * 1024 * 1024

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
                               evaluator=False, visualizer=False)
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


def png_b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def score_state(score):
    if score >= CONFIG["halt"]:
        return "HALT"
    if score >= CONFIG["caution"]:
        return "CAUTION"
    return "NORMAL"


COMMANDS = {"NORMAL": "Continue", "CAUTION": "Slow down and log the anomaly position",
            "HALT": "Stop and send the anomalous region to the control system"}


def anomalous_region(amap):
    """Bounding box of the strongest connected hot region (fractions of the 224x224 crop).
    A heuristic: Hazards&Robots has no pixel masks, so this is not validated."""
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
            "heatmap_scale": CONFIG["halt"] * 1.25}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 15 MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not read that file as an image")

    t0 = time.time()
    with lock:  # the model is not thread-safe
        score, amap = detector.run(img)
    latency = (time.time() - t0) * 1000

    if amap.shape != (224, 224):
        amap = cv2.resize(amap, (224, 224))
    vmax = CONFIG["halt"] * 1.25
    heat = (np.clip(amap / vmax, 0, 1) * 255).astype(np.uint8)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    crop = np.array(Image.fromarray(rgb).resize((256, 256), Image.BILINEAR)
                    .crop((16, 16, 240, 240)))  # what the model sees: resize 256, centre-crop 224

    state = score_state(score)
    m = quality_metrics(img)
    flags = quality_flags(m, CONFIG["quality"])
    health = "suspect" if flags else "ok"
    final, reason = state, ""
    if flags and state == "NORMAL":
        final = "CAUTION"
        reason = "Camera image looks degraded (" + ", ".join(flags) + "); detector may be unreliable"
    elif flags:
        reason = "Camera image also looks degraded (" + ", ".join(flags) + ")"

    return {
        "score": round(score, 3), "state": state, "final_state": final, "reason": reason,
        "command": COMMANDS[final],
        "thresholds": {"caution": CONFIG["caution"], "halt": CONFIG["halt"]},
        "heatmap_scale": vmax,
        "heatmap_png": png_b64(heat), "crop_png": png_b64(crop),
        "region": anomalous_region(amap) if state != "NORMAL" else None,
        "quality": {**{k: round(v, 3) for k, v in m.items()}, "flags": flags,
                    "camera_health": health},
        "latency_ms": round(latency, 1), "detector": detector.name,
    }
