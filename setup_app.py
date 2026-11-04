"""
One-time installer: creates the dashboard app files inside your project.
Run from the project root:   python setup_app.py
It never overwrites app/config.json.
"""
from pathlib import Path

FILES = {}

FILES['app/quality.py'] = r'''"""
Model-free camera-health check for the robot perception API.

PatchCore's anomaly score cannot tell a degraded camera from a real hazard (both
push the score up), so we check the image itself: is it sharp enough, bright
enough, and free of large black regions? Thresholds are calibrated on CLEAN
validation images by scripts/make_thresholds.py and stored in app/config.json.
"""
import cv2
import numpy as np


def quality_metrics(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return {
        "sharpness": float(cv2.Laplacian(small, cv2.CV_64F).var()),
        "brightness": float(small.mean()),
        "dark_fraction": float((small < 10).mean()),
    }


def quality_flags(m, q):
    flags = []
    if m["sharpness"] < q["sharpness_min"]:
        flags.append("blurred")
    if m["brightness"] < q["brightness_min"]:
        flags.append("too dark")
    if m["brightness"] > q["brightness_max"]:
        flags.append("too bright")
    if m["dark_fraction"] > q["dark_fraction_max"]:
        flags.append("blocked or dark region")
    return flags
'''

FILES['app/main.py'] = r'''"""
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
        self.ckpt = CONFIG["ckpt"]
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
'''

FILES['app/static/index.html'] = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robot perception: visual anomaly detection</title>
<style>
  :root { --bg:#f4f5f7; --card:#fff; --text:#1d2330; --muted:#667085; --line:#e3e6eb;
          --green:#1b8a3a; --amber:#d98a00; --red:#c62828; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14171d; --card:#1e232c; --text:#e8eaee; --muted:#9aa3b2; --line:#303744; }
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--line); background:var(--card); }
  header h1 { margin:0; font-size:20px; }
  header p { margin:4px 0 0; color:var(--muted); font-size:13px; }
  main { display:grid; grid-template-columns: minmax(300px, 480px) 1fr; gap:20px;
         padding:20px 24px; max-width:1100px; margin:0 auto; }
  @media (max-width: 820px) { main { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; }
  .card h2 { margin:0 0 10px; font-size:13px; letter-spacing:.04em; text-transform:uppercase;
             color:var(--muted); font-weight:600; }
  canvas.heat { width:100%; height:auto; border-radius:8px; background:#000; display:block; }
  .empty { aspect-ratio:1/1; display:flex; align-items:center; justify-content:center;
           border:2px dashed var(--line); border-radius:8px; color:var(--muted);
           text-align:center; padding:20px; font-size:14px; }
  .row { display:flex; gap:12px; align-items:center; margin-top:12px; flex-wrap:wrap; font-size:13px; }
  .stack { display:flex; flex-direction:column; gap:20px; }
  .badge { border-radius:10px; padding:14px 16px; color:#fff; }
  .badge .big { font-size:30px; font-weight:700; letter-spacing:.03em; }
  .badge .cmd { font-size:14px; opacity:.95; margin-top:2px; }
  .badge .why { font-size:12px; opacity:.9; margin-top:8px; }
  .NORMAL { background:var(--green); } .CAUTION { background:var(--amber); } .HALT { background:var(--red); }
  .idle { background:var(--muted); }
  .gauge { position:relative; height:16px; background:var(--line); border-radius:8px; margin:26px 0 8px; }
  .gauge .fill { position:absolute; left:0; top:0; bottom:0; border-radius:8px; }
  .gauge .mark { position:absolute; top:-6px; bottom:-6px; width:2px; background:var(--text); }
  .gauge .lab { position:absolute; top:-22px; font-size:11px; color:var(--muted); transform:translateX(-50%); white-space:nowrap; }
  .kv { display:grid; grid-template-columns: auto 1fr; gap:4px 14px; font-size:13px; }
  .kv span:nth-child(odd) { color:var(--muted); }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:12px; color:#fff; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:5px 6px; border-bottom:1px solid var(--line); }
  th { color:var(--muted); font-weight:600; }
  .err { color:var(--red); font-size:13px; margin-top:10px; }
  .note { color:var(--muted); font-size:12px; margin-top:10px; }
  input[type=range] { width:140px; }
</style>
</head>
<body>
<div id="root"></div>
<script src="https://cdn.jsdelivr.net/npm/react@18.3.1/umd/react.production.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/react-dom@18.3.1/umd/react-dom.production.min.js"></script>
<script>
const h = React.createElement;
const { useState, useRef, useEffect } = React;

// anomaly value 0..1 -> blue / cyan / green / yellow / red
function colormap(t) {
  const stops = [[0,[20,20,120]],[0.35,[0,160,200]],[0.55,[60,200,80]],[0.75,[250,220,40]],[1,[230,40,30]]];
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, c0] = stops[i-1], [t1, c1] = stops[i], f = (t - t0) / (t1 - t0);
      return [0,1,2].map(k => Math.round(c0[k] + f * (c1[k] - c0[k])));
    }
  }
  return stops[stops.length-1][1];
}

function loadImage(b64) {
  return new Promise((resolve) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.src = "data:image/png;base64," + b64;
  });
}

function HeatCanvas(props) {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !props.result) return;
    const ctx = cv.getContext && cv.getContext("2d");
    if (!ctx) return;
    let cancelled = false;
    Promise.all([loadImage(props.result.crop_png), loadImage(props.result.heatmap_png)]).then(([crop, heat]) => {
      if (cancelled) return;
      const S = 448;
      cv.width = S; cv.height = S;
      ctx.drawImage(crop, 0, 0, S, S);
      const off = document.createElement("canvas");
      off.width = 224; off.height = 224;
      const octx = off.getContext("2d");
      octx.drawImage(heat, 0, 0);
      const px = octx.getImageData(0, 0, 224, 224);
      for (let i = 0; i < px.data.length; i += 4) {
        const c = colormap(px.data[i] / 255);
        px.data[i] = c[0]; px.data[i+1] = c[1]; px.data[i+2] = c[2]; px.data[i+3] = 255;
      }
      octx.putImageData(px, 0, 0);
      ctx.globalAlpha = props.opacity;
      ctx.drawImage(off, 0, 0, S, S);
      ctx.globalAlpha = 1;
      const r = props.result.region;
      if (props.showBox && r) {
        ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 3;
        ctx.strokeRect(r.x0 * S, r.y0 * S, (r.x1 - r.x0) * S, (r.y1 - r.y0) * S);
      }
    });
    return () => { cancelled = true; };
  }, [props.result, props.opacity, props.showBox]);
  return h("canvas", { ref: ref, className: "heat", width: 448, height: 448 });
}

function Gauge(props) {
  const r = props.result, vmax = r.heatmap_scale;
  const pct = (v) => Math.min(100, (v / vmax) * 100) + "%";
  const color = r.state === "HALT" ? "var(--red)" : r.state === "CAUTION" ? "var(--amber)" : "var(--green)";
  return h("div", { className: "gauge" },
    h("div", { className: "fill", style: { width: pct(r.score), background: color } }),
    h("div", { className: "mark", style: { left: pct(r.thresholds.caution) } },
      h("span", { className: "lab" }, "caution " + r.thresholds.caution.toFixed(1))),
    h("div", { className: "mark", style: { left: pct(r.thresholds.halt) } },
      h("span", { className: "lab" }, "halt " + r.thresholds.halt.toFixed(1))));
}

function StateCard(props) {
  const r = props.result;
  if (!r) return h("div", { className: "badge idle" }, h("div", { className: "big" }, "WAITING"),
                   h("div", { className: "cmd" }, "Upload a camera frame to start"));
  return h("div", { className: "badge " + r.final_state },
    h("div", { className: "big" }, r.final_state),
    h("div", { className: "cmd" }, r.command),
    r.reason ? h("div", { className: "why" }, r.reason) : null,
    r.final_state !== r.state
      ? h("div", { className: "why" }, "Score alone says " + r.state) : null);
}

function App() {
  const [cfg, setCfg] = useState(null);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [opacity, setOpacity] = useState(0.55);
  const [showBox, setShowBox] = useState(true);

  useEffect(() => {
    fetch("/health").then((r) => r.json()).then(setCfg)
      .catch(() => setError("Cannot reach the API. Is the server running?"));
  }, []);

  async function analyse(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    setBusy(true); setError("");
    for (let i = 0; i < files.length; i++) {
      setProgress("Frame " + (i + 1) + " of " + files.length + ": " + files[i].name);
      const fd = new FormData();
      fd.append("file", files[i]);
      try {
        const resp = await fetch("/predict", { method: "POST", body: fd });
        if (!resp.ok) {
          const body = await resp.json().catch(() => ({ detail: resp.statusText }));
          throw new Error(body.detail || resp.statusText);
        }
        const data = await resp.json();
        data.name = files[i].name;
        setResult(data);
        setHistory((hs) => [{ name: files[i].name, score: data.score, state: data.final_state,
                              ms: data.latency_ms }, ...hs].slice(0, 12));
      } catch (e) {
        setError(String((e && e.message) || e));
        break;
      }
    }
    setBusy(false); setProgress("");
  }

  const q = result && result.quality;
  return h("div", null,
    h("header", null,
      h("h1", null, "Robot perception: visual anomaly detection"),
      h("p", null, cfg
        ? "Detector: " + cfg.detector + (cfg.mock ? " (MOCK: scores are fake, for testing only)" : " (PatchCore, WideResNet-50)")
        : "Connecting...")),
    h("main", null,
      h("div", { className: "card" },
        h("h2", null, "Camera frame and anomaly heatmap"),
        result ? h(HeatCanvas, { result: result, opacity: opacity, showBox: showBox })
               : h("div", { className: "empty" }, "No frame yet. Choose one or more images below."),
        h("div", { className: "row" },
          h("input", { type: "file", accept: "image/*", multiple: true, disabled: busy,
                       onChange: (e) => { analyse(e.target.files); e.target.value = ""; } })),
        busy ? h("div", { className: "note" }, "Analysing... " + progress) : null,
        h("div", { className: "row" },
          h("label", null, "Heatmap opacity ",
            h("input", { type: "range", min: 0, max: 1, step: 0.05, value: opacity,
                         onChange: (e) => setOpacity(parseFloat(e.target.value)) })),
          h("label", null, h("input", { type: "checkbox", checked: showBox,
                                        onChange: (e) => setShowBox(e.target.checked) }),
            " Show anomalous region")),
        error ? h("div", { className: "err" }, error) : null,
        h("div", { className: "note" },
          "The heatmap covers the centre 224 x 224 crop the model sees. Region boxes are a heuristic: " +
          "this dataset has no pixel masks, so localisation is not validated.")),
      h("div", { className: "stack" },
        h("div", { className: "card" }, h("h2", null, "Robot command"),
          h(StateCard, { result: result }),
          result ? h(Gauge, { result: result }) : null,
          result ? h("div", { className: "kv" },
            h("span", null, "Anomaly score"), h("span", null, result.score.toFixed(2)),
            h("span", null, "Score state"), h("span", null, result.state),
            h("span", null, "Inference time"), h("span", null, Math.round(result.latency_ms) + " ms"))
          : null),
        h("div", { className: "card" }, h("h2", null, "Camera health"),
          q ? h("div", null,
            h("span", { className: "pill", style: { background: q.camera_health === "ok" ? "var(--green)" : "var(--amber)" } },
              q.camera_health === "ok" ? "image looks fine" : "image looks degraded: " + q.flags.join(", ")),
            h("div", { className: "kv", style: { marginTop: 10 } },
              h("span", null, "Sharpness"), h("span", null, q.sharpness.toFixed(1)),
              h("span", null, "Brightness"), h("span", null, q.brightness.toFixed(1)),
              h("span", null, "Dark area"), h("span", null, (q.dark_fraction * 100).toFixed(1) + " %")))
          : h("div", { className: "note" }, "Shown after the first frame.")),
        h("div", { className: "card" }, h("h2", null, "Recent frames"),
          history.length
            ? h("table", null,
                h("thead", null, h("tr", null, ["Frame", "Score", "State", "ms"].map((t) => h("th", { key: t }, t)))),
                h("tbody", null, history.map((x, i) => h("tr", { key: i },
                  h("td", null, x.name), h("td", null, x.score.toFixed(1)),
                  h("td", null, h("span", { className: "pill " + x.state }, x.state)),
                  h("td", null, Math.round(x.ms))))))
            : h("div", { className: "note" }, "Nothing yet.")))));
}

ReactDOM.createRoot(document.getElementById("root")).render(h(App));
</script>
</body>
</html>
'''

FILES['scripts/make_thresholds.py'] = r'''"""
Calibrate the Normal / Caution / Halt thresholds and the camera-health gate, and
write app/config.json for the API.

CAUTION threshold  = 95th percentile of PatchCore scores on clean VALIDATION frames
                     (no hazard labels needed).
HALT threshold     = lowest score at which at least 99% of flagged frames are real
                     hazards, tuned on half of the recording stretches and checked on
                     the other half (both directions). Maximising F1 is not used: it
                     would put the Halt threshold at or below the Caution one.
CAMERA-HEALTH GATE = thresholds from clean validation images (sharpness, brightness,
                     dark-area share). Checked on the clean test subset and on the
                     degraded images from phase5_robustness.py, if they exist.

Usage:
    python scripts/make_thresholds.py --dest C:\\hazards_raw_subset --ckpt C:\\hazards_raw_subset\\patchcore_run\\Patchcore\\v1\\weights\\lightning\\model.ckpt
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.quality import quality_flags, quality_metrics  # noqa: E402
from phase4_bootstrap import stretch_series  # noqa: E402

RESULTS_DIR = Path("./results")
CONFIG_PATH = ROOT / "app" / "config.json"


def pick_halt(s, y, theta1, min_precision, min_frames=20):
    order = np.argsort(-s)
    ss, yy = s[order], y[order]
    k = np.arange(1, len(s) + 1)
    prec = np.cumsum(yy) / k
    ok = (prec >= min_precision) & (k >= min_frames) & (ss >= theta1)
    if not ok.any():
        return float(ss[0]) + 1e-6  # nothing reaches the target: never halt
    return float(max(ss[np.flatnonzero(ok)[-1]], theta1))


def state_table(s, y, t1, t2):
    st = np.where(s >= t2, "HALT", np.where(s >= t1, "CAUTION", "NORMAL"))
    rows = []
    for name, mask in (("normal frames", y == 0), ("hazard frames", y == 1)):
        rows.append({"group": name, "n": int(mask.sum()),
                     **{k: round(float((st[mask] == k).mean()), 3)
                        for k in ("NORMAL", "CAUTION", "HALT")}})
    halted = st == "HALT"
    prec = float(y[halted].mean()) if halted.any() else float("nan")
    return pd.DataFrame(rows), prec


def measure(paths):
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            rows.append(quality_metrics(img))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--min-precision", type=float, default=0.99)
    ap.add_argument("--stride", type=int, default=25)
    a = ap.parse_args()
    dest = Path(a.dest)

    df = pd.read_csv(RESULTS_DIR / "phase4_scores.csv")
    val, test = df[df.split == "val"], df[df.split == "test"].copy()
    t1 = float(np.percentile(val.patchcore, 95))
    test["stretch"] = test.frame_id.map(stretch_series())
    base = test[test.frame_id % a.stride == 0].reset_index(drop=True)
    s, y = base.patchcore.values, (base.label.values != 0).astype(int)
    fold = (base.stretch.values % 2).astype(int)

    print(f"CAUTION threshold (95th pct of clean validation scores): {t1:.3f}")
    t2_all = pick_halt(s, y, t1, a.min_precision)
    t2_fold = {f: pick_halt(s[fold == f], y[fold == f], t1, a.min_precision) for f in (0, 1)}
    print(f"HALT threshold, precision >= {a.min_precision:.0%}: all stretches {t2_all:.3f}; "
          f"tuned on half A {t2_fold[0]:.3f}, half B {t2_fold[1]:.3f}")
    for f_cal, f_test in ((0, 1), (1, 0)):
        tab, prec = state_table(s[fold == f_test], y[fold == f_test], t1, t2_fold[f_cal])
        print(f"\nHeld-out check: tuned on half {'AB'[f_cal]}, shown for half {'AB'[f_test]} "
              f"(HALT precision {prec:.3f})")
        print(tab.to_string(index=False))
    tab, prec = state_table(s, y, t1, t2_all)
    print(f"\nDeployed thresholds on all evenly spaced test frames "
          f"(optimistic, tuned on this data; HALT precision {prec:.3f})")
    print(tab.to_string(index=False))

    # ---- camera-health gate ----
    man = pd.read_csv(dest / "manifest.csv")
    vm = measure([dest / p for p in man[man.split == "val"].path])
    q = {"sharpness_min": float(np.percentile(vm.sharpness, 1)),
         "brightness_min": float(np.percentile(vm.brightness, 1)),
         "brightness_max": float(np.percentile(vm.brightness, 99)),
         "dark_fraction_max": float(max(np.percentile(vm.dark_fraction, 99), 0.02))}
    print(f"\nCamera-health thresholds from {len(vm)} clean validation images: "
          + ", ".join(f"{k}={v:.3f}" for k, v in q.items()))

    sets = {"clean test subset": [dest / p for p in man[(man.split == "test") &
            (man.frame_id % 100 == 0)].path]}
    deg_root = dest / "degraded"
    if deg_root.exists():
        for d in sorted(deg_root.iterdir()):
            if d.is_dir():
                sets[d.name] = sorted(d.glob("*.jpg"))
    rows = []
    for name, paths in sets.items():
        m = measure(paths)
        flags = [quality_flags(r, q) for r in m.to_dict("records")]
        common = Counter(f for fl in flags for f in fl).most_common(2)
        rows.append({"images": name, "n": len(m),
                     "flagged_%": round(100 * np.mean([bool(f) for f in flags]), 1),
                     "main_flags": ", ".join(f"{k} ({v})" for k, v in common)})
    gate = pd.DataFrame(rows)
    print("\n=== Does the camera-health gate catch the degradations? ===")
    print(gate.to_string(index=False))
    gate.to_csv(RESULTS_DIR / "phase6_quality_gate.csv", index=False)

    # ---- example frames for the dashboard ----
    print("\n=== Frames to try in the dashboard ===")
    path_of = man[man.split == "test"].set_index("frame_id").path
    for cname in ("normal", "human", "box", "tape", "debris", "door", "water"):
        g = base[base.class_name == cname].head(2)
        for r in g.itertuples():
            state = "HALT" if r.patchcore >= t2_all else "CAUTION" if r.patchcore >= t1 else "NORMAL"
            print(f"  {cname:>7}  score {r.patchcore:7.2f}  {state:7}  {dest / path_of[r.frame_id]}")

    CONFIG_PATH.parent.mkdir(exist_ok=True)
    cfg = {"caution": t1, "halt": t2_all, "quality": q, "ckpt": a.ckpt,
           "min_halt_precision": a.min_precision,
           "note": "Caution = 95th pct of clean validation scores. Halt = lowest score with "
                   ">= min_halt_precision of flagged frames being real hazards."}
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
    print(f"\nWrote {CONFIG_PATH}")


if __name__ == "__main__":
    main()
'''

for rel, content in FILES.items():
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print("wrote", rel)
print("Done. Next: python scripts/make_thresholds.py --dest <raw folder> --ckpt <checkpoint path>")