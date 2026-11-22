# Visual anomaly detection for robotic perception

A research prototype using anomalib PatchCore with WideResNet-50 on robot-camera
images, causal temporal scoring, a Normal / Caution / Halt state machine, and a
FastAPI + React/TypeScript dashboard for images and video clips.

The implementation and several experimental studies are complete. The matched
published-autoencoder comparison and independent policy validation remain open.
This is a behaviour-recommendation demo, not a validated robot safety controller.

## Start here

- [Project guide](docs/guide.md): setup, dashboard, code structure and experiment commands.
- [Research report](docs/research.md): findings, limitations, protocols and remaining work.
- [Original proposal](docs/Revised_Proposal_Visual_Anomaly_Detection.pdf).

Results are compact: results/summary.csv contains combined summary tables and
results/evidence.zip preserves all 109 original artifacts. Before reproducing an
analysis that reads saved results, run `python scripts/restore_results.py`.
Expanded results are ignored by Git; no experiment evidence was discarded.

## Run the dashboard

From the repository root, with the project virtual environment activated:

```text
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000. Set `PATCHCORE_CKPT` to your checkpoint path; the
checked-in `app/config.json` contains a historical local path and exploratory
thresholds. The checkpoint and raw datasets are not included in Git.

For a mock-model demonstration in PowerShell:

```powershell
$env:MOCK = "1"
python -m uvicorn app.main:app --port 8000
```

Mock scores have no scientific meaning. For this mode, the lightweight test
requirements plus `uvicorn` suffice; no PyTorch or checkpoint is needed.

The dashboard supports image upload and bounded clip analysis with mean, median
or EMA smoothing and configurable FSM persistence. It shows raw, smoothed, FSM
and camera-health-adjusted decisions separately. Each clip starts with fresh state.

`POST /predict` accepts an image up to 15 MB. `POST /predict/clip` accepts MP4,
AVI, MOV, MKV or WebM, subject to local decoders, up to 50 MB and 120 analysed
frames. Clip form fields are `method`, `window`, `alpha`, `caution_frames`,
`halt_frames`, `release_frames`, `frame_step`, and `max_frames`. Defaults analyse
every third frame, up to 60 frames, with raw scores and one-frame persistence.
Responses arrive after processing; this is not live streaming. Container FPS
provides approximate timestamps for variable-rate clips. The legacy `crop_png`
response key contains a full-frame view aligned with the heatmap.

## Principal measured findings

| Study | Finding | Qualification |
| --- | --- | --- |
| v3 robot sample, 5,194 test frames | PatchCore AUROC 0.961, accuracy 89.4%; same-memory CLIP AUROC 0.915 | One 600-image training sample; uncertainty uses unverified label/environment stretches |
| Temporal sample, 18 windows | Median-5 reduces clean false Halt episodes from 3 to 1; median delay rises from 4 to 6 frames | Six hazard onsets; existing Halt threshold used test labels |
| Original Corridors to Factory/Tunnel | Both WRN and CLIP source thresholds flag every target frame | 100% normal-frame false positives; no successful zero-shot policy |
| MVTec reference | Bottle/cable/carpet image AUROC 1.000/0.985/0.984, with pixel metrics | Three categories and declared 224-pixel crop, not the full benchmark |
| CPU serving benchmark | Median 454 ms, p95 484 ms; peak sampled RSS about 1.09 GiB | Historical pre-refactor run; excludes HTTP/upload decoding |

See the report for complete results, paired comparisons, robustness conditions,
and limits. The original published baseline is not numerically interchangeable
with these results. Image ranking quality does not establish a safe operating threshold.

## Development checks

```text
python -m pip install -r requirements-ci.txt
python -m pytest -q
npm ci
npm run check:ui
npm run build:ui
```

Edit `app/static/app.ts`; `app.js` is its committed generated asset so serving
needs no Node runtime. CI checks Python tests, TypeScript and generated-JS parity.
React itself is loaded from a CDN, so the dashboard currently needs network access.
Optional desktop/mobile checks: `python scripts/check_dashboard_browser.py`
(requires Playwright and an installed browser; see the completed-studies guide).

## Layout and artifact policy

```text
app/          API, detector adapters, rendering, decision policy and dashboard
experiments/  reusable research logic and resumable study runners
scripts/      setup tools, plotting and historical experiment entry points
tests/        lightweight automated checks; no dataset/model download
docs/         proposal, methods, report, review and completion tracker
results/      summary.csv and evidence.zip; expanded outputs are ignored
```

Older `phase2` through `phase7` scripts reproduce reported studies and remain
supported. Raw data, checkpoints, model work directories, caches and smoke runs
are excluded. Historical results and source hashes describe the code that produced
them; refactoring does not retroactively update those measurements.

## Data and model references

The proposal and report retain the research references. Data sources are
[Hazards&Robots v3](https://zenodo.org/records/7859211) and
[original scenarios](https://zenodo.org/records/7035788), under CC-BY-4.0.
MVTec AD is used as a non-commercial reference under CC BY-NC-SA 4.0.
The adopted model is [anomalib PatchCore](https://github.com/open-edge-platform/anomalib).
No raw dataset is redistributed here.
