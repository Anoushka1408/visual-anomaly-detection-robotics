# Robot-camera anomaly detection

Detect unusual conditions in a mobile robot's camera images: people in its path,
hanging cables, water and other dataset-labelled hazards. The model learns normal
appearance, returns an anomaly score and heatmap, and displays a Normal / Caution /
Halt recommendation. It does not classify every object or control a physical robot.

**This README is the only usage guide.** The separate [project report](docs/report.md)
contains protocols, detailed results, limitations and the original proposal checklist.
The [original proposal](docs/Revised_Proposal_Visual_Anomaly_Detection.pdf) is unchanged.

## Results we are presenting

All rows below use the same 17,971 original Corridors test frame identities.
Thresholds use each model's 95th-percentile normal-validation score.

| Method | AUROC | Accuracy | Hazard recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| Full-budget adapted autoencoder | 0.6958 | 64.21% | 27.57% | **3.76%** |
| Matched PatchCore 256px | 0.8854 | 82.25% | 69.27% | 6.41% |
| Matched PatchCore 512px | 0.9396 | 87.32% | 77.98% | 4.51% |
| DINOv2 patch memory, three-seed mean | **0.9593** | **88.46%** | **90.88%** | 13.66% |

- **Resolution finding:** 512px detects more hazards with fewer false alarms than
  the matched 256px control, but median CPU app processing rises from 356 to 885 ms.
- **Foundation-feature finding:** DINOv2 improves ranking and recall with a 9.44 MB
  memory bank versus 37.75 MB. Human recall rises from 61.2% to 97.7%, but normal
  false alarms increase and water detection worsens. Its predeclared overall
  success rule fails; it has not replaced the app's model.
- **Required supporting studies:** temporal filtering reduces short false alarms
  at a delay cost; frozen source thresholds fail on Factory/Tunnel; corruption
  and three-category MVTec studies provide robustness/localisation context.

These are exploratory results on exposed data. Training/pretraining and scoring
methods differ between AE, PatchCore and DINOv2. Exact historical AE reproduction,
independent recording-level HALT-F1 validation remain open. Docker build and offline
real-model integration checks have passed. Negative
results are retained, not removed to make the experiment look better.

The completed retrospective HALT-F1 study fits thresholds on one group of windows
and evaluates the other, then swaps groups. Across 2,700 frames, FSM persistence
reduces false-HALT episodes from 15 to 3 while hazardous-frame recall falls from
69.33% to 66.33%. Both rules detect all six annotated onsets. These windows were
previously examined; this is not independent validation, and no policy was deployed.

A separate normal-validation threshold study reduces DINOv2 false positives from
13.66% to 5.39%, with recall changing from 90.88% to 85.04% and accuracy to 90.15%.
The combined DINO/PatchCore confirmation rule loses too much recall and is rejected.
All three seeds and the failed candidate are preserved in the evidence archive.

AUROC measures ranking across thresholds; accuracy measures correct decisions at
one threshold. Recall is the fraction of hazards flagged. False-positive rate is
the fraction of normal frames incorrectly flagged. A score is not a probability.

## Run the dashboard

On this computer, open PowerShell in the project root:

```powershell
.\venv\Scripts\Activate.ps1
Remove-Item Env:MOCK -ErrorAction SilentlyContinue
$env:PATCHCORE_CKPT = "C:\hazards_raw_subset\patchcore_run\Patchcore\v1\weights\lightning\model.ckpt"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Wait for `Model ready`, then open **http://127.0.0.1:8000**. Keep the terminal
running; Ctrl+C stops it. The historical demo checkpoint matches the existing
exploratory app policy. Do not substitute DINOv2 or the 512px candidate weights
without a compatible adapter and candidate-specific calibration.

Three rehearsed examples are in `results/_work/demo_images/`: a normal image,
a detected hazard and a missed hazard. Their `demo.json` records source labels,
selection and real API responses. They illustrate behaviour, not accuracy.

For interface-only testing without weights, set `$env:MOCK = "1"` before starting
the server. Mock scores have no scientific meaning. Remove `MOCK` and restart to
return to real inference. React is bundled locally; model setup may need downloads.

Images: up to 15 MB. Clips: up to 50 MB and 120 analysed frames, with supported
MP4/AVI/MOV/MKV/WebM decoders. Clip results return after processing, not as a live
stream. The dashboard separates raw, smoothed, FSM and camera-quality decisions.

For a new environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Windows Python 3.12 and 3.13 have been tested. Dataset images and fitted weights
are not included in Git. For lightweight tests use `requirements-ci.txt` instead.
The archived package inventories describe measured environments; requirements are
not a complete cross-platform dependency lock.

## Where everything lives

| Folder | One purpose |
| --- | --- |
| `app/` | The running API, model adapter, decisions and dashboard |
| `experiments/` | The retained research runners and shared analysis code |
| `scripts/` | Result restoration, browser check and one Colab notebook |
| `tests/` | Checks that calculations, data handling and app behaviour remain correct |
| `data/` | Local datasets, ignored by Git |
| `results/` | `summary.csv`, `evidence.zip`, and ignored `_work/` storage |
| `docs/` | One project report and the original proposal |

There is now **one dataset directory inside the repository: `data/`**.

| Data subfolder | What to find there |
| --- | --- |
| `hazards_original_subset/Corridors/test/` | Actual 512px robot JPEGs; start here to view examples |
| `hazards_original_subset/Factory/`, `Tunnel/` | Original scenario-transfer image samples |
| `hazards_corridors_s8/` | 64px images used by the autoencoder study |
| `hazards_robots/` | Later-release metadata, precomputed embeddings and validation data |
| `MVTecAD/` | Bottle, cable and carpet reference images and pixel masks |

`train`, `val` and `test` mean normal fitting data, calibration data and evaluation
data respectively. A manifest records image identities and labels. These datasets
serve different experiments, so they are not interchangeable duplicates.
The older demo/temporal data remains at `C:\hazards_raw_subset` outside the repository;
it was not moved because the installed checkpoint and historical manifests use it.
`venv` and `node_modules` are local installed dependencies, not project source.

## Inspect results without training or a GPU

```powershell
python -m experiments.summarize_transfer --resolution
python -m experiments.summarize_transfer --full-corridors
python scripts/restore_results.py
python -m experiments.fsm --halt-f1 --output results/_work/halt_f1_new
```

The first two commands verify saved evidence and regenerate tables and figures in
`results/_work/`. Restoration now defaults to `results/_work/restored/`, keeping
`results/` tidy. It refuses to overwrite different files; use a fresh `--output`
if needed. It does not execute archived code.

After restoration, inspect:

- `foundation_review/comparison.png`, `statistics.csv`, `class_comparison.csv`:
  the verified DINOv2 findings, including false alarms and water failures.
- `resolution_comparison/`: matched PatchCore scores and budgets.
- `autoencoder_full_budget/`, `patchcore_full_corridors/`: the baseline comparison.
- `temporal/`, `temporal_robustness/`, `scenario_comparison/`, `mvtec_reference/`:
  the remaining proposal studies.

These paths are relative to `results/_work/restored/`. `summary.csv` combines
study tables; check `source_file` rather than mixing different dataset releases.
Large checkpoints and working caches stay under ignored `results/_work/` or the
existing external demo folder.

## Retained research commands

Use `python -m experiments.<module> --help` for inputs and output options.
New runs write into `results/_work/`; use fresh directories after code/protocol changes.

| Purpose | Module |
| --- | --- |
| Original robot scenarios / full Corridors images | `scenario_data` |
| Later-release metadata and embeddings | `download_data` |
| Full-budget author AE comparison | `run_autoencoder` |
| PatchCore baseline / scenario transfer | `run_transfer` |
| Controlled 256px/512px experiment | `run_resolution` |
| DINOv2 memory study | `run_foundation` |
| CLIP transfer reference | `run_transfer_clip` |
| Temporal, corruption and industrial studies | `run_temporal`, `run_robustness`, `run_mvtec` |
| Decision persistence / calibration exposure | `fsm`, `split_audit` |
| CPU app timing / offline tracking | `benchmark_runtime`, `export_tracking` |

Only `scripts/colab.ipynb` remains as the visible notebook. It reproduces the
completed DINOv2 study using its **frozen** `colab_foundation.zip` bundle. Its code
is the measured snapshot, not automatically replaced by repository cleanup. The
old AE/resolution notebook sections and numbered phase scripts are archived.
Do not rerun completed GPU experiments just to view their findings.

## Development and history

```powershell
python -m pytest -q
npm run check:ui
npm run build:ui
python scripts/check_dashboard_browser.py --output results/_work/ui
```

The browser check uses a mock model and blocks external requests. It requires
Playwright and installed Edge, or an explicit `--browser` path. Edit
`app/static/app.ts`; `app.js` is its generated serving asset. Tests remain because
they protect the results and app during further development.

Old experiments were removed from the active tree only after their exact source
was preserved in `results/evidence.zip`, under `archive/2026-12-06/source/`.
The complete pre-cleanup backup is
`results/_work/before_concise_cleanup_2026-12-06.zip`. Earlier scientific archive
entries and summary rows are unchanged. Restore historical code into a separate
work folder if you need it; do not overwrite current files with old snapshots.
The source backup does not include raw datasets or model weights.

**Next research priority:** diagnose DINOv2's normal-scene false alarms and water
failures, then obtain representative independent calibration/test evidence.
The deployed app and its thresholds remain unchanged during this research.
