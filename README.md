# Robot-camera anomaly detection

PatchCore learns normal camera appearance and flags unusual frames. The dashboard
shows an anomaly score, heatmap and Normal / Caution / Halt recommendation.
It does not classify objects or control a physical robot.

## Run the dashboard

Use Python 3.12 and run these commands from the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** after the model loads. Keep the terminal running.
The default model is the recovered **512px PatchCore trained on 2,400 normal
Corridors images**. Place its `model.ckpt` at
`results/_work/deployed/model.ckpt`. Weights and full datasets are not stored in Git.
The expected checkpoint SHA256 is
`31df7e8d9f0b444e3d1deeb06df1a27951c78c1e23e1297fecbe8ea1cab24074`.
The API checks this identity before loading the model.

To test the interface without weights:

```powershell
$env:MOCK = "1"
python -m uvicorn app.main:app --port 8000
```

Mock predictions are synthetic. Remove `MOCK` and restart for real inference.
`PATCHCORE_CKPT` can override the weight location. A different model requires its
own calibrated JSON profile through `PATCHCORE_CONFIG`; changing weights alone
will fail the checksum check.

## Demonstration flow

1. Open **Live inspection** and check the displayed model identity.
2. Run the four built-in examples: screws, water, a missed cable and a normal-scene
   false alarm. These demonstrate both improvements and failures.
3. Upload an image or short video. Inspect raw score, heatmap, temporal state and
   final recommendation separately. Camera warnings can raise Caution, not Halt.
4. Open **Research findings**. Select the robot, industrial, transfer, temporal or
   matched-release study. Compare models within the same evaluation population.

Images are limited to 15 MB. Clips are limited to 50 MB and 120 analysed frames.
Clip analysis finishes before returning its timeline; it is not live streaming.
Anomaly scores are not probabilities. Robot heatmaps and region boxes are
illustrations, since this dataset has no pixel-level defect masks.

## Main measured result

Same 17,971 original Corridors test images; each model uses its own normal-validation
95th-percentile threshold. These are retrospective results on previously examined data.

| PatchCore 512px training images | AUROC | Hazard recall | False-positive rate | F1 |
| --- | ---: | ---: | ---: | ---: |
| 600 | 0.9396 | 77.98% | 4.51% | 85.16% |
| 1,200 | 0.9507 | 82.52% | 5.24% | 87.54% |
| 2,400, used in the demo | 0.9546 | 85.79% | 6.46% | 88.81% |

Expanded training detects 654 additional hazard frames with 187 additional false
alarms at these policies. A separate retrospective comparison at the same
false-alarm ceiling finds 394 additional detections with 479 false alarms in both
models. That ROC comparison is not a deployable threshold-selection rule.
The recovered checkpoint and all 20,011 validation/test scores exactly match the
original experiment. Memory-bank storage remains 36 MiB.

The dashboard also retains the adapted autoencoder and DINOv2 comparisons,
failed Factory/Tunnel transfer, temporal/robustness studies and MVTec localisation.
DINOv2 can outperform PatchCore on some metrics; no universal superiority is claimed.
Camera-quality limits warn on 7.76% of normal test frames. These are appearance
warnings, not validated corruption detections.

## Completed confirmation experiments

Three coreset seeds compare 600 and 2,400 normal v1 training images on the same
17,971 test frames, keeping the memory bank at 6,144 vectors. Seed 0 reuses the
original experiment; seeds 1 and 2 are additional runs. Each run calibrates p95
on normal validation images. These are means, not an ensemble or confidence interval.

| Training images | Mean AUROC | Mean hazard recall | Mean false-positive rate | Mean F1 |
| --- | ---: | ---: | ---: | ---: |
| 600 | 94.20% | 78.89% | 4.79% | 85.58% |
| 2,400 | 95.63% | 86.26% | 6.62% | 89.00% |

A secondary retrospective ROC check holds the false-alarm ceiling at 5%:
the larger model detects **394, 551 and 387 additional hazard frames** across the
three seeds, with no more false alarms (479 in each control; 479, 479 and 478 in
the expanded models). The dashboard also shows the 1% and 10% ceilings and
standardized partial AUROC through 5% FPR. This supports better anomaly ranking,
not just more permissive alerts. Test-label-derived operating points are not
deployable thresholds or independent validation.

All three seeds meet the planned gain/cost criteria. This confirms repeatability
under coreset randomness, not independent generalisation or universal superiority.

A separate v3.1 model uses 600 normal fitting images, 2,801 normal calibration
images and the existing 2,700-frame sequence sample. Median-5 smoothing reduces
false-HALT episodes from **17 to 5**, while frame recall changes from **67.67% to
66.83%**. All six onsets remain detected; median delay increases from zero to
**two sampled frames**. This passes the planned temporal criterion. It is not a
new recording-level test, nor the deployed v1 model.

Fixed-budget normal-image augmentation increases mean AUROC by **1.26 percentage
points** over six persistent blur/illumination conditions and reduces false-HALT
rate by **7.41 points**, but loses **3.25 points of hazard recall**, exceeding the
planned two-point limit. It is rejected. Occlusion outcomes and all temporal rules
remain visible, including the augmented model's missed onset after smoothing.

The existing evidence archive contains the returned export and a compact reference
of original input metadata and seed-0 scores. `python -m experiments.dashboard_data`
recomputes the confirmation tables from this evidence without datasets, weights,
a GPU or the large Colab input ZIP. The original bundle hash and verification
source snapshot are retained. The final report has not been rewritten.

## Datasets and fair comparisons

| Study | Data | Models compared |
| --- | --- | --- |
| Main robot comparison | Original Corridors v1, same test frame IDs | Adapted autoencoder, PatchCore variants, DINOv2 |
| Matched-release check | Corridors v3.1, kept separate from v1 | PatchCore and three DINOv2 seeds |
| Environment transfer | Train Corridors; test Factory and Tunnel | WideResNet PatchCore and CLIP features |
| Temporal and robustness | Selected robot sequence windows | Raw scores, smoothing and FSM policies |
| Industrial reference | MVTec bottle, cable and carpet | Separate PatchCore model for each category |

There are two dataset families, not five interchangeable datasets. MVTec results
are not robot results. Dataset releases, seeds and resolutions are not new model types.
Local data lives in `data/robot/{original_64,original_512,corridors_v3}` and
`data/industrial/mvtec`. The older temporal study uses `C:\hazards_raw_subset`.
The dashboard only needs its shared example images and a checkpoint, not full datasets.

## Repository structure

| Folder | Purpose |
| --- | --- |
| `app/` | API, model adapter, decisions and dashboard |
| `experiments/` | Dataset preparation, retained study runners and evaluation |
| `scripts/` | One Colab experiment notebook, browser check and evidence restoration |
| `tests/` | Calculation, provenance, API and integration checks |
| `results/` | One verified evidence archive; the dashboard is the current results summary |
| `results/_work/` | Ignored local weights and regenerable working files |
| `data/` | Ignored local datasets |
| `docs/` | Original proposal and unchanged interim report PDF |

`results/evidence.zip` preserves scores, protocols and provenance, including negative
results. It is not a training-data archive. Research JSON assets are generated from
it; tests check consistency. Shared images live only in `app/static/images/`.
Old demo assets remain inside the evidence archive rather than cluttering the UI.
Empty `__init__.py` files are Python package markers and are intentional.

## Verification and reproduction

```powershell
python -m pip install -r requirements-ci.txt
python -m pytest -q
npm ci
npm run build:ui
python -m experiments.dashboard_data
```

The unit suite uses a mock detector. `tests/check_container.py` separately checks
real image/clip scores and heatmaps against direct model inference. GitHub Actions
runs lightweight tests, TypeScript checks and an offline Docker integration fixture.
The Docker service expects the matching model mounted at `/model/model.ckpt`.

To render new scenario evidence without writing a report:

```powershell
python -m experiments.presentation --checkpoint results/_work/deployed/model.ckpt --output results/_work/new_presentation
```

Use a fresh output directory. `scripts/colab.ipynb` now runs the ordered confirmation
study using its paired `colab_confirmation.zip`: repeated coreset seeds, matched-v3.1
temporal scoring, and one fixed-budget normal-image augmentation candidate.
The bundle contains existing, hash-verified images and a checkpoint; no remote
dataset download is needed. Setup/upload cells 1-3 run on CPU; only experiment
cells 4-6 require a GPU. Reuse the saved Drive ZIP after switching runtimes. Keep
at least 5 GB free in Drive. Temporary features stay in Colab storage, while checkpoints and scores persist in Drive. Each completed
stage exports its results automatically. The final download cell also works on CPU.
These experiments are complete. Returned scores passed verification, including all
340 robustness rows. The live checkpoint is unchanged; augmentation was rejected. The previous completed evaluation
notebook remains available in Git history.

The completed final-model CPU benchmark measures a median 1.17 s and p95 1.53 s
per frame over 30 normal validation images, excluding HTTP upload. This is not a
real-time robot-control demonstration. A fixed normal-validation pixel-p99.9
candidate improves MVTec mask IoU for all three categories relative to p99.5, but
reduces cable pixel recall. Both policies and their costs are shown in the dashboard.
The current model's retrospective HALT-F1 cross-fit reduces false stops but loses
substantial hazard recall; it has not replaced the live policy. The final-model GPU evaluation is complete: all 340 metric rows were recomputed
from saved scores. Calibration on 2,801 separate normal v3.1 images reduces clean
sequence false HALTs from 1,281 to 7, but hazard detections fall from 600 to 42
(**100% to 7% recall**). This candidate is rejected and is not deployed. Raw AUROC
falls from 77.10% on clean windows to 51.29% under persistent 25% occlusion.
The dashboard's Temporal robustness view shows every condition and scoring rule.
One CPU/GPU score exceeded the strict tolerance; reviewed numerical compatibility
preserved that failure and all scores, with no Caution/HALT decision changes.
Compatibility limits were introduced after diagnosis, not preregistered.

## Proposal and supervisor review

Status checked against the revised proposal on 26 December 2026. **Implemented**
means the experiment or feature exists and has evidence; it does not mean its
hypothesis succeeded. All three GPU confirmation stages have completed and their returned scores have been verified.

| Requirement | Status and evidence | What remains |
| --- | --- | --- |
| Published PatchCore on robot-camera data, with a named baseline | Implemented: original Corridors comparison, adapted autoencoder and published-paper context | Exact baseline reproduction is unavailable; do not describe the cross-paper numbers as a controlled comparison |
| MVTec reference and localisation | Implemented: bottle, cable and carpet; image metrics, pixel AUROC, AUPRO, IoU, small-defect and peak-location analysis | No claim about all 15 categories or robot pixel localisation |
| Temporal scoring and latency | Implemented: raw, mean, median and EMA; false-alarm episodes, onset coverage and delay | Matched-release confirmation complete; existing windows are not independent recordings |
| Corridors to Factory/Tunnel transfer, including CLIP | Implemented: source-only fitting and target evaluation; poor transfer retained | CLIP uses global embedding nearest neighbours, not a spatial PatchCore backbone swap |
| Blur, illumination and occlusion robustness | Implemented: clean/degraded conditions, persistent/burst corruption and temporal variants | Fixed-budget augmentation evaluated and rejected: recall loss exceeds the planned limit |
| Calibrated Normal/Caution/Halt decisions | Implemented: validation thresholds, persistence and retrospective HALT-F1 comparison | Recalibration lost too much recall and was rejected; no independently validated safety policy |
| API, React dashboard and four scenarios | Implemented: image/clip inference, heatmaps, timeline and four robot examples with generated flags | Behaviour recommendations only; no physical robot control or real-time streaming claim |
| Reproducibility, runtime and memory | Implemented: verified manifests/checkpoints, saved scores, offline tracking, CPU benchmark, tests and Docker/CI setup | Three coreset seeds verified; this does not establish training-subset or independent-recording uncertainty |
| Report and submission | Interim report retained; final report deferred | Final write-up and submission packaging, including the agreed repository access |

The professor's concern about superficial detection is addressed with **non-person
hazard breakdowns**, simple appearance-based controls, small-defect groups,
annotated MVTec heatmaps and joint detection/localisation counts. These expose
failures as well as successes: for carpet defects occupying at most 1% of the crop,
33 of 34 images are flagged, but only 22 have the strongest heatmap point inside
the annotated defect. Correct detection alone is not proof of correct localisation.

The confirmation workflow is complete: **repeat seeds, matched-release temporal
evaluation, augmentation robustness, verified evidence and dashboard integration**.
The remaining submission work is the final report and packaging. No candidate
automatically replaces the live model. Original proposal assumptions
about the published baseline metric, release/class counts and the chosen libraries
must be corrected in the final report rather than silently treated as fulfilled.

## Reading the code

For the live demonstration, follow this path:

1. `app/main.py` validates the model profile and receives an image or clip.
2. `app/detectors.py` runs PatchCore and returns its raw score and anomaly map.
3. `app/decisions.py` applies causal smoothing and consecutive-frame state rules.
4. `app/quality.py` adds appearance warnings; it cannot independently trigger Halt.
5. `app/rendering.py` prepares the heatmap and illustrative region for display.
6. `app/static/app.ts` displays the result; `app/video.py` repeats the same flow in
   source-frame order with a separate decision history for each clip.

Research charts follow a different computation path: retained experiment runners
produce scores and protocols; `results/evidence.zip` preserves the evidence;
`experiments/dashboard_data.py` verifies and summarises it; the dashboard displays
those recorded measurements. Uploading an image does not retrain the model or
recompute the research tables. Edit TypeScript source, not generated `app.js`.

## Scope and remaining research limitations

The exact published autoencoder training details are unavailable; our adapted
baseline is not an exact reproduction. The original paper reports **AUROC**,
not accuracy: Corridors S8 is **0.74** ([Table 1](https://arxiv.org/pdf/2110.14706)).
Our deployed model reaches **0.9546** on the released test population, with different
pretraining, image resolution and training budget; this is cross-paper context.
The dashboard also compares MVTec categories with published PatchCore-1% results.
Paired block-resampling checks quantify the 600-to-2,400-image gains on fixed
predictions, and original annotation groups expose where misses remain. Temporal
HALT-F1 evaluation uses previously examined windows, not independent recordings.
The deployed v1 model was also checked on 2,700 existing v3.1 sequence frames:
its unchanged HALT threshold detects all 600 hazard frames but falsely halts on
1,281 of 2,100 normal frames (61%). Five of six onsets already have HALT active
before the hazard. This cross-release stress test fails; smoothing does not fix
the sustained false stops. Its complete results remain visible alongside the
stronger same-release results.
MVTec covers three categories, not all fifteen. Factory/Tunnel transfer fails at
source-calibrated thresholds. These limitations remain visible in the dashboard.

The [original proposal](docs/Revised_Proposal_Visual_Anomaly_Detection.pdf) and
[interim report](docs/Intermediate_Report.pdf) are retained. The final report is
not part of this cleanup.
