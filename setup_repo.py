"""
One-time installer for the repo front door: README, tests, CI workflow, Dockerfile.
Run from the project root:   python setup_repo.py
- Moves your old README.md to docs/phase1_setup.md (once) and writes the new README.md.
- Adds tests/, pytest.ini, requirements-ci.txt, .github/workflows/tests.yml, Dockerfile, .dockerignore.
- Lets the API read the checkpoint path from the PATCHCORE_CKPT environment variable.
Does not touch app/config.json or your results.
"""
from pathlib import Path

FILES = {}

FILES['README.md'] = r'''# Visual anomaly detection for robotic perception

PatchCore (WideResNet-50, via [anomalib](https://github.com/open-edge-platform/anomalib)) on real robot-camera
footage, with a Normal / Caution / Halt decision layer, a camera-health check and a web dashboard.

Individual project, work in progress. Everything below was measured; the limitations are listed
explicitly in their own section. A running log of findings and decisions is in `PROJECT_LOG.md`.

![Dashboard](docs/dashboard.png)

## What the project does

- **Adopts an existing model** (PatchCore) instead of training new detectors, and evaluates it on
  **Hazards&Robots**, an open dataset of real hazards (cones, tape, boxes, people, debris, ...) recorded by a
  ground robot's front camera in three environments.
- **Compares it with a CLIP nearest-neighbour baseline on the same frames**, with 95% intervals obtained by
  resampling whole recording stretches (consecutive frames are near-duplicates, so frame-level resampling
  would overstate certainty).
- **Studies deployment questions:** temporal smoothing of scores, transfer between environments, and
  robustness to blur, lighting changes and occlusion.
- **Serves the result** through a FastAPI endpoint and a React dashboard: upload a frame, get the anomaly
  score, a heatmap, the Normal / Caution / Halt state and a camera-health check.

## Key results

All numbers use the evenly spaced test frames (5,194 frames from 217 recording stretches). The detection
threshold is the 95th percentile of scores on clean validation frames.

| Method | AUROC (95% CI) | Accuracy | Recall | False alarms |
|---|---|---|---|---|
| PatchCore, WideResNet-50, 600 training frames | **0.961** (0.943 to 0.974) | **89.4%** | **86.9%** | 5.8% |
| CLIP 1-NN, same 600 training frames | 0.915 (0.877 to 0.943) | 82.4% | 76.0% | 5.5% |
| CLIP 1-NN, all 47,157 training frames | 0.924 (0.888 to 0.950) | 82.7% | 74.8% | 2.6% |

PatchCore minus CLIP (same frames): AUROC +0.046 (+0.028 to +0.069), recall +10.9 points (+7.1 to +15.6).
The gain holds for hazards with at least 15 independent stretches (tape, trolley, debris, floor, cable, box)
and is absent for hazards CLIP already handles (humans, cones, objects on the robot).

**Robustness (PatchCore, threshold fixed from clean frames, 1,299 frames):**

| Condition | AUROC | Recall | False alarms |
|---|---|---|---|
| clean | 0.959 | 87.0% | 5.5% |
| motion blur 9 px | 0.953 | 88.9% | 10.2% |
| motion blur 25 px | 0.860 | 100% | 99.1% |
| darker (x0.5) | 0.953 | 83.0% | 4.0% |
| brighter (x1.6) | 0.963 | 90.2% | 9.5% |
| occlusion 10% | 0.688 | 100% | 100% |
| occlusion 25% | 0.625 | 100% | 100% |

Mild blur and lighting changes barely move the ranking, but a threshold calibrated once on clean frames
stops working under heavy blur or occlusion (the detector then flags nearly every frame).

**Other findings (CLIP embeddings, full test sequence):**

- *Transfer between environments:* a memory built in one environment still ranks frames reasonably elsewhere
  (AUROC 0.84 to 0.92 vs 0.93 to 0.95 at home), but its threshold flagged every normal frame in 5 of 6
  transfers. Thresholds need recalibration with normal frames from the new place.
- *Temporal smoothing* (causal mean over 60 frames): AUROC 0.925 to 0.936, accuracy 82.2% to 83.4%, at the
  cost of slower detection (median 18 to 37 frames) and fewer hazard stretches detected (95.4% to 85.4%).

**Decision layer (`app/config.json`):** Caution at 56.06 (95th percentile of clean validation scores), Halt at
60.55 (lowest score where at least 99% of flagged frames were real hazards). Checked on held-out recording
halves: Halt precision 97.8% to 99.3%, 0.9% to 2.9% of normal frames reaching Halt, 66% to 72% of hazard
frames reaching Halt.

**Camera-health check:** falsely flags 3.3% of held-out clean frames (calibrated across recordings) and
catches brighter, darker and occluded frames (99.8% to 100%). **It does not reliably catch blur** (25.6% of
heavy blur at 5% false flags), so the blur check is switched off.

## Limitations

- One run with one sample of 600 training frames, on a laptop CPU. Variation across training samples and
  seeds is not measured.
- Nine hazard classes (door, water, misc, clutter, sawdust, shard, foam, screws, cellophane) have only 1 or 2
  recording stretches in the test sample, so their per-class numbers are anecdotal. Sawdust and shards are
  not detected by either method.
- The heatmap and the region box are qualitatively plausible but **not quantitatively validated**:
  Hazards&Robots has no pixel masks (PRO and pixel-AUROC need masks).
- The robustness study covers PatchCore only; the black-square occlusion is a harsh case.
- The Halt decision is made per frame, without persistence over consecutive frames, and the camera frame rate
  is not yet established, so delays are reported in frames.
- The comparison with the dataset authors' published baseline has not been matched to their exact protocol,
  so it is not claimed here.
- Temporal smoothing and transfer between environments were measured with CLIP embeddings, not with PatchCore.
- The `Dockerfile` is untested.

## Reproduce

    1. pip install -r requirements.txt
    2. python scripts/download_hazards_robots.py        (about 0.8 GB; unzip as described in docs/phase1_setup.md)
    3. CLIP-embedding experiments: scripts/phase2_*.py and scripts/phase3_*.py
    4. python scripts/fetch_raw_subset.py --dest C:\hazards_raw_subset     (about 0.5 GB, read from Zenodo)
    5. python scripts/phase4_patchcore_raw.py --dest C:\hazards_raw_subset  (about 1 hour on a laptop CPU)
       python scripts/phase4_bootstrap.py
    6. python scripts/phase5_robustness.py --dest C:\hazards_raw_subset --ckpt <path to model.ckpt>
    7. python scripts/make_thresholds.py --dest C:\hazards_raw_subset --ckpt <path to model.ckpt>
       python scripts/phase6_gate_eval.py --dest C:\hazards_raw_subset --write

## Run the dashboard

    pip install fastapi uvicorn python-multipart
    python -m uvicorn app.main:app --port 8000        then open http://127.0.0.1:8000

Set `MOCK=1` to run with a fake model (scores are meaningless) when no checkpoint is available.
`PATCHCORE_CKPT` overrides the checkpoint path in `app/config.json`.

## Tests and CI

`pip install -r requirements-ci.txt` then `pytest -q`. The 16 tests cover the API (with the fake model), the
camera-health logic, the Halt calibration and the image degradations; they need no model and no dataset.
GitHub Actions runs them on every push (`.github/workflows/tests.yml`).

## Repository layout

    app/            FastAPI service, camera-health module, dashboard page, calibrated thresholds
    scripts/        experiments in the order they were run (phase2 to phase6)
    results/        small CSV and JSON outputs of each experiment
    tests/          pytest suite
    docs/           phase1_setup.md (original environment walkthrough), dashboard.png
    PROJECT_LOG.md  findings and decisions as they were made
    setup_*.py      one-time installers used to create files; can be ignored

## Data and licences

- Hazards&Robots: CC-BY-4.0, https://zenodo.org/records/7859211 . Not redistributed in this repository.
- MVTec AD: CC BY-NC-SA 4.0 (non-commercial), used only for an initial pipeline check.

## References

- Roth, K., Pemula, L., Zepeda, J., Schoelkopf, B., Brox, T., Gehler, P. (2022). Towards Total Recall in
  Industrial Anomaly Detection (PatchCore). CVPR 2022. arXiv:2106.08265.
- Akcay, S. et al. (2022). Anomalib: A Deep Learning Library for Anomaly Detection. IEEE ICIP 2022.
- Mantegazza, D., Xhyra, A., Gambardella, L. M., Giusti, A., Guzzi, J. (2023). Hazards&Robots: A dataset for
  visual anomaly detection in robotics. Data in Brief 48, 109264. doi:10.1016/j.dib.2023.109264.
- Mantegazza, D., Redondo, C., Espada, F., Gambardella, L. M., Giusti, A., Guzzi, J. (2022). Sensing anomalies
  as potential hazards: datasets and benchmarks. Towards Autonomous Robotic Systems (TAROS), Springer,
  pp. 205 to 219.
- Wozniak, P., Krzeszowski, T. (2026). Patch Memory Bank k-NN for Semi-supervised Visual Hazard Detection in
  Indoor Mobile Robots. ICCS 2026 Workshops. https://zenodo.org/records/19475791
- Bergmann, P., Fauser, M., Sattlegger, D., Steger, C. (2019). MVTec AD: A Comprehensive Real-World Dataset
  for Unsupervised Anomaly Detection. CVPR 2019.
'''

FILES['Dockerfile'] = r'''# UNTESTED: written without access to Docker. Build and report any error before relying on it.
#
# Build:  docker build -t hazard-api .
# Run:    docker run -p 8000:8000 -v <folder containing model.ckpt>:/model hazard-api
# Then open http://127.0.0.1:8000
#
# The model checkpoint is not part of the image (137 MB). Mount the folder that holds it,
# named model.ckpt. The first start also downloads the WideResNet-50 weights, so it needs internet.
FROM python:3.11-slim

WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "anomalib[core]" fastapi "uvicorn[standard]" python-multipart \
    pillow opencv-python-headless numpy

COPY app ./app
ENV PATCHCORE_CKPT=/model/model.ckpt
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
'''

FILES['.dockerignore'] = r'''venv/
data/
datasets/
results/
scripts/
tests/
demo_frames/
app/_work/
__pycache__/
.git/
'''

FILES['requirements-ci.txt'] = r'''# Everything the automated tests need. No PyTorch, no model, no dataset.
numpy
pandas
scikit-learn
opencv-python-headless
pillow
fastapi
httpx
python-multipart
pytest
'''

FILES['pytest.ini'] = r'''[pytest]
pythonpath = . scripts
testpaths = tests
'''

FILES['tests/conftest.py'] = r'''import os

# The API tests run with a fake model, so they need neither the checkpoint nor the dataset.
os.environ.setdefault("MOCK", "1")
'''

FILES['tests/test_api.py'] = r'''"""API tests with the fake (mock) detector: structure, states, camera-health guard, bad input."""
import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

STATES = {"NORMAL", "CAUTION", "HALT"}


def jpg(img):
    return cv2.imencode(".jpg", img)[1].tobytes()


def textured(seed=0):
    return np.random.default_rng(seed).integers(0, 255, (512, 512, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def post(client, img, name="frame.jpg"):
    return client.post("/predict", files={"file": (name, jpg(img), "image/jpeg")})


def decode(b64):
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_UNCHANGED)


def test_health_reports_thresholds(client):
    h = client.get("/health").json()
    assert h["mock"] is True
    assert 0 < h["caution"] < h["halt"]


def test_dashboard_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Robot perception" in r.text


def test_predict_response_structure(client):
    r = post(client, textured())
    assert r.status_code == 200
    d = r.json()
    for key in ("score", "state", "final_state", "command", "thresholds", "heatmap_png",
                "crop_png", "quality", "latency_ms"):
        assert key in d
    assert d["state"] in STATES and d["final_state"] in STATES
    heat, crop = decode(d["heatmap_png"]), decode(d["crop_png"])
    assert heat.shape == (224, 224) and heat.dtype == np.uint8
    assert crop.shape == (224, 224, 3)


def test_state_follows_the_thresholds(client):
    d = post(client, textured()).json()
    t = d["thresholds"]
    expected = "HALT" if d["score"] >= t["halt"] else "CAUTION" if d["score"] >= t["caution"] else "NORMAL"
    assert d["state"] == expected


def test_degraded_camera_is_never_reported_as_normal(client):
    blocked = textured()
    blocked[60:460, 60:460] = 0  # most of the lens covered
    d = post(client, blocked).json()
    assert d["quality"]["camera_health"] == "suspect"
    assert d["final_state"] != "NORMAL"


def test_halt_is_never_downgraded_by_the_guard(client):
    d = post(client, textured(1)).json()
    if d["state"] == "HALT":
        assert d["final_state"] == "HALT"


def test_unreadable_file_gets_a_clear_400(client):
    r = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_missing_file_is_rejected(client):
    assert client.post("/predict").status_code == 422


def test_oversized_upload_is_rejected(client):
    r = client.post("/predict", files={"file": ("big.jpg", b"0" * (16 * 1024 * 1024), "image/jpeg")})
    assert r.status_code == 413
'''

FILES['tests/test_logic.py'] = r'''"""Unit tests for camera-health metrics, Halt calibration and the robustness degradations."""
import cv2
import numpy as np

from app.quality import quality_flags, quality_metrics
from make_thresholds import pick_halt
from phase5_robustness import degrade


def scene(seed=0):
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(size=(512, 512)).astype(np.float32), (0, 0), 1.5)
    img = np.clip(110 + 35 * noise / noise.std(), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_blur_ratio_is_higher_for_blurred_images():
    sharp = quality_metrics(scene())["blur_ratio"]
    blurred = quality_metrics(cv2.GaussianBlur(scene(), (0, 0), 6))["blur_ratio"]
    assert blurred > sharp


def test_brightness_and_dark_fraction_respond():
    img = scene()
    assert quality_metrics((img * 0.5).astype(np.uint8))["brightness"] < quality_metrics(img)["brightness"]
    covered = img.copy()
    covered[:, :256] = 0  # left half black
    assert 0.45 < quality_metrics(covered)["dark_fraction"] < 0.55


def test_flags_raised_for_each_problem():
    q = {"blur_ratio_max": 0.2, "brightness_min": 80, "brightness_max": 150, "dark_fraction_max": 0.05}
    ok = {"sharpness": 300, "blur_ratio": 0.01, "brightness": 110, "dark_fraction": 0.0}
    assert quality_flags(ok, q) == []
    assert "blurred" in quality_flags({**ok, "blur_ratio": 0.5}, q)
    assert "too dark" in quality_flags({**ok, "brightness": 40}, q)
    assert "too bright" in quality_flags({**ok, "brightness": 200}, q)
    assert "blocked or dark region" in quality_flags({**ok, "dark_fraction": 0.3}, q)


def test_old_sharpness_config_still_works_and_missing_blur_key_disables_check():
    old = {"sharpness_min": 100, "brightness_min": 80, "brightness_max": 150, "dark_fraction_max": 0.05}
    m = {"sharpness": 20, "blur_ratio": 0.9, "brightness": 110, "dark_fraction": 0.0}
    assert "blurred" in quality_flags(m, old)
    new_without_blur = {"brightness_min": 80, "brightness_max": 150, "dark_fraction_max": 0.05}
    assert quality_flags(m, new_without_blur) == []


def test_halt_threshold_meets_the_precision_target():
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(40, 3, 1500), rng.normal(62, 6, 1500)]
    y = np.r_[np.zeros(1500, int), np.ones(1500, int)]
    theta1 = 48.0
    halt = pick_halt(s, y, theta1, min_precision=0.99)
    assert halt >= theta1
    flagged = s >= halt
    assert y[flagged].mean() >= 0.99


def test_halt_never_triggers_when_no_threshold_is_precise_enough():
    rng = np.random.default_rng(1)
    s = rng.normal(50, 5, 2000)
    y = rng.integers(0, 2, 2000)  # scores carry no information
    assert pick_halt(s, y, 45.0, min_precision=0.99) > s.max()


def test_degradations_do_what_they_say():
    img = np.full((512, 512, 3), 200, np.uint8)
    img[:, ::8] = 80  # vertical stripes: the blur is horizontal, so it can smooth these
    assert degrade(img, "blur", 25, 0).std() < img.std()
    assert abs(degrade(img, "brightness", 0.5, 0).mean() - img.mean() * 0.5) < 2
    flat = np.full((512, 512, 3), 200, np.uint8)
    occluded = degrade(flat, "occlusion", 0.25, 7)
    black = (occluded[..., 0] == 0).mean()
    assert 0.24 < black < 0.26
    assert (degrade(flat, "occlusion", 0.25, 7) == occluded).all()  # same seed, same square
'''

FILES['.github/workflows/tests.yml'] = r'''name: tests

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: requirements-ci.txt
      - run: pip install -r requirements-ci.txt
      - run: pytest -q
'''

MARKER = "# Visual anomaly detection for robotic perception"
readme = Path("README.md")
if readme.exists() and MARKER not in readme.read_text(encoding="utf-8"):
    Path("docs").mkdir(exist_ok=True)
    Path("docs/phase1_setup.md").write_text(readme.read_text(encoding="utf-8"), encoding="utf-8")
    print("moved old README.md to docs/phase1_setup.md")

for rel, content in FILES.items():
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print("wrote", rel)

main = Path("app/main.py")
text = main.read_text(encoding="utf-8")
OLD = 'self.ckpt = CONFIG["ckpt"]'
NEW = 'self.ckpt = os.environ.get("PATCHCORE_CKPT") or CONFIG["ckpt"]'
if NEW in text:
    print("app/main.py already reads PATCHCORE_CKPT")
elif OLD in text:
    main.write_text(text.replace(OLD, NEW), encoding="utf-8")
    print("patched app/main.py (PATCHCORE_CKPT)")
else:
    print("WARNING: could not find the checkpoint line in app/main.py")
print("Done. Save your dashboard screenshot as docs/dashboard.png, then: pip install pytest httpx && python -m pytest -q")