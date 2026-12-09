# Robot-camera anomaly detection

Detect unusual conditions in a mobile robot's camera images: people in its path,
hanging cables, water and other dataset-labelled hazards. The model learns normal
appearance, returns an anomaly score and heatmap, and displays a Normal / Caution /
Halt recommendation. It does not classify every object or control a physical robot.

**Professor review:** [Interim progress report (PDF)](docs/Intermediate_Report.pdf), with the method, measured results and four verified scenarios.

**This README is the only maintained Markdown guide.** The interim PDF is a progress
review for feedback, not the final submission.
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

The dashboard has two views: **Live inspection** runs uploaded images, clips or
four built-in labelled examples through the API. **Research findings** presents four verified scenes from the same original-v1
test set and PatchCore512 checkpoint as the main comparison, alongside model
results, detection/false-alarm trade-offs and per-hazard failures.
Clip analysis includes raw/smoothed score traces and a state timeline. The selected
examples include a missed hazard and are illustrations, not an accuracy estimate.
Dataset attribution and image hashes accompany the small example assets.

Research charts are generated from `results/evidence.zip` using
`python -m experiments.dashboard_data`. Rebuild them after changing the cited
evidence; tests check that displayed values match the archive. They represent
research candidates, not the historical model running in the live demo.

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

Data is organised into two independent study groups:

```text
data/
  robot/
    original_64/     # Older Corridors images: autoencoder baseline
    original_512/    # Older robot images: PatchCore and scenario transfer
    corridors_v3/   # Newer robot release: separate experiments
  industrial/
    mvtec/           # Bottle, cable and carpet: industrial reference only
```

**What should be compared with what?**

| Question | Correct comparison |
| --- | --- |
| Is PatchCore better than the adapted autoencoder? | Compare predictions for the **same original Corridors test-frame IDs**; disclose different training budgets and image sizes. |
| Does higher resolution help? | PatchCore 256px vs 512px using the **same training/test images and memory-vector budget**. |
| Do DINOv2 features help? | DINOv2 vs PatchCore within the **same dataset release and test identities**; show both detection and false alarms. |
| Does the robot model transfer to another environment? | Fit on original Corridors; evaluate separately on original Factory and Tunnel. This measures transfer, not interchangeable test sets. |
| Does the method work on industrial defects? | Evaluate MVTec separately, within each industrial category. Never mix its scores with robot scores. |

**Do not mix older and newer robot releases into one performance comparison.**
The pending v3.1 study fits, calibrates and tests within v3.1. Earlier v1 results
stay separate. Likewise, a high MVTec score does not establish robot performance.

Training teaches normal appearance; validation sets thresholds; testing measures
performance. A local folder may contain only a selected subset, not every image
used by every historical experiment. For robot examples, start with
`data/robot/original_512/Corridors/test/`, or use the dashboard's built-in examples.

`train`, `val` and `test` mean normal fitting data, calibration data and evaluation
data respectively. A manifest records image identities and labels. These datasets
serve different experiments, so they are not interchangeable duplicates.
The older demo/temporal data remains at `C:\hazards_raw_subset` outside the repository;
it was not moved because the installed checkpoint and historical manifests use it.
`venv` and `node_modules` are local installed dependencies, not project source.

## What the results files are for

| File or folder | Purpose | Needed for normal use? |
| --- | --- | --- |
| `results/summary.csv` | Combined experiment tables; `source_file` identifies each study. | Useful for checking numbers, not required to operate the live detector. |
| `results/evidence.zip` | Compact scientific record: per-image scores, settings, source hashes and study tables. | Keep it: tests and research summaries verify findings against it. |
| `results/_work/` (ignored) | Local model checkpoints, unfinished Colab bundles and regenerable working outputs. | Only specific checkpoints/bundles are needed; it is not published to GitHub. |
| `app/static/findings.json` | Small, verified metrics consumed by the dashboard. | Yes, for the research charts. |
| `app/static/research_scenarios.json` | Four recorded predictions, thresholds and heatmaps. | Yes, for the research scenarios. |
| `app/static/images/` | One shared folder for the eight distinct live/research example images. | Yes, for examples; these are not duplicate copies of each other. |

CSV files store measured scores or tables. JSON files store settings and provenance,
so a result can be checked later. They are evidence, not extra datasets or models.
Do not combine studies just because they share a CSV format. Normal dashboard use
does not require extracting the evidence archive. Duplicate previews and older
report exports have been removed; trained weights and the unfinished Colab run are retained.

## Inspect results without training or a GPU

```powershell
python -m experiments.summarize_transfer --resolution
python -m experiments.summarize_transfer --full-corridors
python -m experiments.fsm --halt-f1 --output results/_work/halt_f1_new
```

The first two commands verify saved evidence and regenerate tables and figures in
`results/_work/`. Restoration now defaults to `results/_work/restored/`, keeping
`results/` tidy. It refuses to overwrite different files; use a fresh `--output`
if needed. It does not execute archived code.

Only if you need individual historical files, run `python scripts/restore_results.py`.
This expands the archive into an ignored working folder; it is not needed to use the dashboard.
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

## Code organisation

- `app/main.py`: API routes; `detectors.py`: model adapters.
- `app/decisions.py`: smoothing, persistent states and decision rules together.
- `app/video.py`, `quality.py`, `rendering.py`: clip handling, camera checks and visual output.
- `app/static/`: dashboard source, generated JavaScript and small findings/example assets.
- `experiments/runtime.py`: artifact writing, inference and cached scoring together.
- `experiments/sequences.py`: sequence selection and integrity checks together.
- `experiments/metrics.py`: event and pixel evaluation together.
- Other experiment files represent distinct studies or substantive calibration/data tasks.

The README is the only maintained Markdown document; `docs/` keeps the interim PDF
and the original proposal. Earlier Word/PDF exports and report images were removed.
Dependency/dataset documentation and frozen archive contents are not project guides.
Frozen Colab bundles retain their original code, so repository cleanup does not
change a running experiment. Use fresh output directories for new-code reruns;
old protocol-bound caches must use their original frozen code.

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

Only `scripts/colab.ipynb` remains as the visible notebook. It now runs the
matched v3.1 study with **`colab_consistent_release.zip`**: 600 shared normal
training images, the official normal validation split, and a fixed stratified
test subset. Both PatchCore512 and all three DINOv2 seeds refit their memories.
The paired bundle is generated locally under `results/_work/` and is not in Git.
The notebook exports `colab_consistent_release_results.zip`; GPU results are pending.
Completed calibration code, notebook and results are in `results/evidence.zip`
under `public_calibration/`. Its cross-release thresholds were rejected: original
Corridors recall fell to 3.10% for PatchCore and 19.29% on average for DINOv2,
despite zero false positives. Do not mix those thresholds with the older test set.
Old experiments remain archived; there is no need to rerun them to view findings.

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

**Next research priority:** complete the matched public v3.1 comparison.
Use one release throughout fitting, calibration and evaluation. This remains
retrospective: no verified recording-independent test set is claimed.
The deployed app and its thresholds remain unchanged during this research.


## Prepare scenarios for presentation (no GPU)

```powershell
python -m experiments.presentation --robot-root C:/hazards_raw_subset --checkpoint C:/hazards_raw_subset/patchcore_run/Patchcore/v1/weights/lightning/model.ckpt --output results/_work/presentation_new
```

The main presentation is the existing dashboard's **Research findings** view,
not a separate review site. Its four scenes and quantitative charts now use the
same v1 study. Recorded predictions are clearly labelled; arbitrary uploads in
Live inspection still use the historical prototype.

For the historical live-demo preparation command above, use a fresh output
directory. Its optional `scenarios.html` is a working review of four real
scenes and one explicitly artificial camera-quality control. Each has the input,
heatmap, real API response, source label, threshold values and flag explanation.
`scenarios.csv` is the scenario table. `model_comparison.csv` and
`class_comparison.csv` support the research graphs; `temporal_comparison.csv` and
`temporal_fold_details.csv` preserve the separate retrospective temporal study.
These are preparation materials, not the final professor-requested report.
The live scenarios use the historical v3.1 demo; research plots use the explicitly
labelled v1 comparison. Do not mix those populations or infer accuracy from four
selected scenes. Dataset labels describe the source annotation, not a semantic
class predicted by the model.

To regenerate the main dashboard's same-study scenario evidence, run:

```powershell
python -m experiments.presentation --research-scenes --robot-root data/robot/original_512 --checkpoint results/_work/resolution_checkpoints/512/model.ckpt --output results/_work/research_scenes_new
```

This verifies predictions against the archived per-frame scores before exporting
four explicit illustrations. The dashboard assets are under
`app/static/images/` (shared images) and `app/static/research_scenarios.json`
(verified predictions); tests validate their model, images and threshold.

The findings view also reports precision, F1, missed-hazard rate, average precision,
balanced accuracy, MCC and confusion counts. DINO metrics are calculated per seed
before averaging. A separate fixed p90 PatchCore512 candidate improves recall and
F1 but increases false alarms; it is displayed as a trade-off, not deployed.
Reproduce with `python -m experiments.dashboard_data --sensitivity-output results/_work/sensitivity_new`.
