# Research report and remaining work

This document consolidates the expos? tracker, experimental report and research protocols.
See the [project guide](guide.md) for setup and execution. Original result files are inside
[the evidence archive](../results/evidence.zip); restore them with
`python scripts/restore_results.py` to inspect individual tables and figures.

- [Completion status](#status)
- [Report](#report)
- [Independent calibration](#calibration)
- [Published baseline](#baseline)
- [Temporal study](#temporal)
- [Robustness protocol](#robustness)
- [Literature scope](#literature)


<a id="status"></a>

## Expose completion tracker

Reviewed against `Revised_Proposal_Visual_Anomaly_Detection.pdf`, updated 2026-11-20.
See [completed studies and reproduction](guide.md#reproduction) for measured results.
The [repository review](research.md#status) explains the cleanup, detailed achievements,
and remaining acceptance criteria; the refactored suite passes 118 tests.
Implementation, completed measurements and independent scientific validation are
separate statuses. A working command alone does not complete an experiment.

| Requirement | Current evidence/status | Remaining work |
| --- | --- | --- |
| Adopt anomalib PatchCore/WRN50 | Complete baseline; `results/phase4_*`; environment snapshot recorded | Cross-platform pinned runtime verification |
| Representative robot dataset preparation | v3.1 subsets plus verified 4,044-image v1 scenario sample | Verified recording identities; full published-protocol matching |
| Published autoencoder comparison (4.1, 7.3) | Source checked; proposal metric/version mismatch found | Complete [matched protocol](research.md#baseline): same-frame autoencoder/PatchCore evaluation; no direct published-number claim |
| MVTec cross-domain reference | Complete bottle/cable/carpet reference with image and pixel AUROC, accuracy and AUPRO | Three categories explicitly reported; no full-15 benchmark claim |
| Temporal scoring (4.2, 7.5) | Mean/median/EMA measured on 18 windows; `results/temporal` | Independent confirmation; no learned head is required if fixed aggregators satisfy the 2-3-strategy scope |
| Corridors to Tunnel/Factory transfer (4.2, 7.6) | Complete matched sampled v1 WRN50/CLIP runs; results/scenario_comparison | Both fixed source thresholds fail on targets; independent recordings remain unverified |
| Within-Corridors environment transfer | CLIP study complete; `phase3_cross_environment.csv` | Do not substitute this for the preceding cross-scenario requirement |
| Raw + temporal robustness (4.3, 7.4) | Complete 8 conditions, persistent/burst schedules, all 10 aggregators and paired plots | Independent confirmation; results remain exploratory |
| Robustness on MVTec (timeline) | Complete 8 corruptions for bottle/cable/carpet, including pixel metrics | Static categories have no genuine temporal ordering |
| FSM decisions and trade-offs | Code/tests, exploratory grid and cross-fit complete | HALT-F1 helper implemented/tested; fit on verified calibration data and compare with precision-target policy |
| Independent policy calibration | Audit/validator complete; user confirmed no new recordings available on 2026-11-19 | Recording metadata and untouched labelled test recordings; full policy including camera-health gate |
| Frame/clip API + React heatmap/FSM dashboard | Implemented and tested, real-model clip smoke passed | TypeScript migration and desktop/mobile browser checks complete; independent deployment calibration pending |
| Latency and memory | Complete 30-frame CPU benchmark, cold/warm timing and peak RSS; `results/runtime` | No GPU measurement; repeat on deployment hardware |
| Docker + CI | CI exists; Dockerfile is explicitly untested | Build/run verification when Docker is available; pinned reproducible runtime |
| Experiment tracking | JSON/CSV hashes, resumable caches and W&B offline export complete | No external upload; rerun export after new measurements |
| Report, literature gap and final repository | Experimental report, focused literature correction and figures written | Resolve matched baseline and validation gaps before submission |

### Corrections required before final submission

- The v3.1 download contains **Corridors**, with `1long`, `1short`, and
  `underground` environments. These are not Factory and Tunnel. The v1 archives
  supply the actual three scenarios. User confirmed retaining the exact scope.
  Sources: [official release](https://zenodo.org/records/7859211),
  [original release](https://zenodo.org/records/7035788),
  [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10294035/).
- TAROS Table 1 reports **AUROC**, including S8 Corridors 0.74 and across-scenario
  average 0.82. The proposal's approximately 80-84% accuracy is not a verified
  matched baseline. Its older release differs from our v3.1 data; do not subtract
  these values to claim a measured improvement. See
  [TAROS paper, sections 4.4 and 5 / Table 1](https://arxiv.org/pdf/2110.14706).
- Label/environment stretches are not verified independent recordings. Existing
  intervals and folds remain exploratory. The independent calibration audit still
  applies; obtaining older scenario data does not automatically prove independence.
- Pixel localization metrics require masks, available in MVTec but absent from
  current Hazards&Robots annotations. Region boxes on robot frames remain heuristic.
- The proposal's novelty claims require a current literature check; do not repeat
  categorical claims that no published PatchCore robotics study exists.

### Current execution order

Cross-scenario WRN50/CLIP experiments and reporting are complete. Resolve the published
baseline protocol, recording provenance and untouched calibration/test data. Verify
Docker and the proposal's Python 3.12 runtime when available. The current local
measurements use Python 3.13; CI/Docker currently target 3.11. Do not label these
remaining validation requirements complete.


<a id="report"></a>

## Visual anomaly detection for robotic perception: experimental report

Status: measured development report, 19 November 2026. Independent deployment
validation and the exact published-baseline comparison remain incomplete.
The [requirement tracker](research.md#status) records these distinctions.

### Research question and reused components

The project tests whether an existing normal-feature memory model remains useful
for robot-camera anomaly detection when observations are temporally correlated,
the camera view degrades, or the robot moves to a new scenario. PatchCore,
pretrained WRN50 and CLIP encoders, anomalib, and the datasets are reused.
The contribution is the evaluation and decision-interface integration described
in the [literature gap analysis](research.md#literature), not a new architecture.

There are two distinct Hazards&Robots releases in the experiments. The v3.1
Corridors data support the baseline, temporal and robustness studies. The v1
Corridors/Factory/Tunnel release supports actual cross-scenario transfer.
Within-Corridors environment changes must not be renamed Tunnel/Factory transfer.

### Experimental evidence

The v3.1 evenly spaced 5,194-frame comparison gives image AUROC 0.961 for
PatchCore trained on 600 normal images, versus 0.915 for CLIP cosine 1-NN using
the same memory images. These are internal comparisons on matched sampled
frames. Existing bootstrap intervals group label/environment stretches, whose
independence as recordings is unverified; they should not be interpreted as
recording-level confidence intervals.

A separate MVTec reference uses bottle, cable and carpet. Clean image AUROC is
1.000, 0.985 and 0.984 respectively. Corresponding AUPRO is 0.921, 0.899 and 0.928.
This demonstrates the implementation's detection/localization behavior on
industrial images. It is neither a full 15-category benchmark nor a controlled
estimate of a causal domain gap. Category coverage, training distributions and
anomaly types differ from the robot study.

The temporal study comprises 18 windows and six hazard onsets. Raw scoring
produces three false Halt episodes and a median four-sampled-frame Halt delay.
Median-5 produces one false episode and six frames of delay; mean-5 produces
one and seven; EMA-0.2 produces one and 8.5. All detect six onsets, while
hazard-frame recall decreases with stronger smoothing. The evidence supports
an alarm-stability/delay trade-off on these windows, not universal superiority.

The full temporal robustness extension measures eight corruptions on the same
2,700 frames under persistent and burst schedules. Persistent 9-pixel motion blur
raises raw false Halt episodes to eight; median-5 reduces them to one, adding
two sampled frames of median delay. Persistent heavy motion blur and occlusion
drive nearly all normal frames above Caution. Smoothing cannot remove sustained
distribution shift. Some illumination changes improve AUROC while worsening
fixed-threshold false-positive rate: the hypothesis that every degradation must
lower ranking performance is not supported. Both ranking and operating-point
metrics are needed.

Cross-scenario CLIP results use a frozen 600-image normal Corridors memory and a
threshold from 200 normal source validation images. Image AUROC is 0.7905 on
719 Corridors frames, 0.4109 on 241 Factory frames and 0.6596 on 2,284 Tunnel
frames. Every Factory/Tunnel frame exceeds the fixed source threshold, including
every normal frame. A perfect target hazard recall here does not imply useful
detection. This global-feature baseline fails to separate novelty of scene
from novelty of hazard at that operating point.

The matched WRN50 PatchCore run is complete: AUROC is 0.8842 in Corridors,
0.2712 in Factory and 0.7497 in Tunnel. Both target scenarios again have 100%
normal-frame false positives at the frozen source threshold. WRN50 ranks better
than CLIP in Corridors and Tunnel but worse in Factory. This does not isolate a
backbone effect: patch-level PatchCore and global-feature CLIP also differ in
memory construction and score aggregation. Scores retain their source orientation;
no target-label-based inversion or threshold recalibration was performed.

| Method | Corridors AUROC | Factory AUROC | Tunnel AUROC |
| --- | ---: | ---: | ---: |
| WRN50 PatchCore | 0.8842 | 0.2712 | 0.7497 |
| CLIP global 1-NN | 0.7905 | 0.4109 | 0.6596 |

![Matched scenario comparison](../results/evidence.zip)


The MVTec corruption study also includes localization metrics. For example,
carpet AUPRO falls from 0.928 clean to 0.269 under 25% occlusion. Corruptions
are treated as nuisance changes; original defect masks and image labels remain
the target even when occlusion hides a defect. These tests measure robustness
to degraded observations, not recognition of occlusion as a newly annotated defect.

### Decision layer and demonstrator

The API exposes frame and bounded clip processing, causal aggregation, three-state
persistence, heatmaps and camera-health information. The React/TypeScript
dashboard lets users inspect sampled clip frames and the raw-score, smoothed-score,
FSM and camera-adjusted decisions separately. This is a behaviour-recommendation
demonstration; it has not been connected to a physical robot controller.

An exploratory 80-setting FSM study and two-fold window cross-fit are complete.
The calibration fold's delay constraint failed in one fold; fallback was recorded
rather than presented as a successful constrained policy. The HALT-F1 objective
is now implemented with tie-safe threshold selection. It has not been fitted
on a verified independent calibration split or deployed in the API.

On the current CPU, 30 warmed frame analyses give median 454 ms and p95 484 ms.
Peak sampled process RSS is approximately 1.09 GiB. These measurements exclude
HTTP upload and video decoding. Model initialization took 15.23 seconds and can
include cache/network checks. A low-latency robot control claim is not established.

An earlier run had median 233 ms. Both summaries are retained in results/runtime.
The variation's cause was not isolated, so a stable performance guarantee or a
causal performance effect from the display fix is not claimed. The full-frame
overlay alignment fix preserves model preprocessing and has a border regression test.

### Reproducibility and validation

[Completed-study protocols](guide.md#reproduction) provide commands and artifact
links. Data preparation checks archive CRCs and content hashes. Scoring caches
record inputs, checkpoints and implementation identities. The source scenario
manifest is retained in [results/scenario_data](../results/evidence.zip).
[Environment metadata](../results/evidence.zip) records package
versions; it is not a portable dependency lock.

The Python suite passed 107 tests at measurement time; the subsequent cleanup suite passes 118 tests, including altered-file, cross-split-content,
target-memory and path-containment regression checks. TypeScript compiles and
the mock-model browser check passes image upload, clip analysis, timeline
selection and desktop/mobile layouts. Real-model scoring and runtime runs
provide separate inference checks. W&B tracking is local/offline.

### Unresolved requirements and limits

The proposal's autoencoder comparison requires the corrected metric and
[matched protocol](research.md#baseline). Sampling a subset from the original release does not reproduce a full
published test evaluation. No superiority claim against its published number
is made.

The existing robot Halt threshold used test labels, and previously evaluated
frames cannot be made untouched by a new random split. The user confirmed on 19 November 2026 that no new recordings are available.
Recording identities, an independent labelled calibration set and untouched labelled test recordings
are required to complete HALT-F1 policy validation, including the camera-health
gate. The [exposure audit](research.md#calibration) specifies the acceptance
criteria. Scenario archive split names alone do not establish recording
independence.

Docker is unavailable locally, so its build/run is unverified. Local model
experiments use Python 3.13; the proposal's Python 3.12 runtime has not been
validated. Source FPS is not established for the temporal research windows;
delays remain sampled-frame counts. Results use one seed and small sampled
datasets, without claims of significance from correlated frames.

The present findings support a practical conclusion: smoothing can stabilize
brief alarms at a measurable delay cost, while scene changes and sustained
camera degradation require more than smoothing or a fixed source threshold.
They do not establish a deployable robot safety policy.


<a id="calibration"></a>

## Independent calibration: audit and next requirements

### Current finding

Independent calibration/evaluation is **not yet possible with verified provenance**.
The audit found 600 training, 450 validation and 5,737 test images in the local
subset manifest. The historical Halt-calibration script selects 5,194 test frames
at its default stride of 25, including 3,385 hazard frames. This is reconstructed
from code defaults, not a saved invocation log. Caution uses validation scores.

All 2,700 temporal frames (18 windows) have already been evaluated. Of these,
108 are exact frame matches with phase4 test scores. Lack of an exact match does
not establish independence: neighbouring frames may belong to the same recording.
The saved CLIP report also evaluates all 129,846 published test frames.

Available metadata contains frame IDs, environment IDs and labels, but no verified
recording IDs. The historical `stretch_series()` groups label/environment runs;
these are not evidence of original recording boundaries. Equal frame numbers in
train, validation and test archives are different identities, so the audit does
not incorrectly treat those numbers alone as leakage.

Existing results remain useful **exploratory/retrospective evidence**. Repartitioning
previously evaluated data cannot make it an untouched final test. No thresholds or
deployment settings were changed by this audit.

### Reproduce

```powershell
python -m experiments.split_audit --dest C:\hazards_raw_subset
```

Outputs in `results/calibration_audit/`:

- `audit.json`: counts, input hashes, evidence and unresolved requirements.
- `window_exposure.csv`: per-window exact overlap with phase4 test frames.

The command deliberately reports `blocked_for_independent_calibration`; exit code
zero means the audit completed, not that the data passed independence checks.

### Required provenance

Obtain verified recording identities/boundaries, complete checkpoint training
membership, and untouched labelled recordings for final evaluation. If only the
existing dataset is available, a recording-grouped retrospective study remains an
option once boundaries are verified, but must not be reported as untouched testing.

Provide a CSV with these columns:

| Column | Meaning |
| --- | --- |
| source | Archive/dataset namespace for frame IDs |
| frame_id | Nonnegative integer within that source |
| recording_id | Globally unique original recording identity, including across archives |
| split | train, calibration or test |
| sha256 | Lowercase SHA-256 of the actual image file |
| prior_use | 1 if previously used in project training, tuning, inspection or evaluation; otherwise 0 |

Include all checkpoint training images and all proposed calibration/test frames.
Do not generate recording IDs from labels, window numbers or environment names.

```powershell
python -m experiments.split_audit --dest C:\hazards_raw_subset --provenance path/to/provenance.csv
```

The validator rejects incomplete identities, shared recordings across splits,
identical image hashes across splits, duplicate source/frame identities and
previously used test frames. It verifies structure only: supplied recording IDs,
hashes, use history and checkpoint membership require external verification.
Passing it does not automatically certify independence or enable calibration.

### Calibration protocol once provenance is verified

1. Freeze recording-level assignments and checkpoint identity before scoring.
   Both calibration and test sets need normal footage and labelled hazard onsets;
   report recording/event counts and environment coverage. Keep test outcomes sealed.
2. Predeclare the smoothing/persistence candidate grid, threshold-selection rule,
   minimum event recall and maximum delay in sampled frames. Resolve these operational
   constraints before seeing evaluation results. Preserve a raw per-frame baseline.
3. Fit thresholds and choose settings on calibration recordings only. Handle tied
   scores together when measuring Halt precision. An infeasible constraint set must
   produce an explicit failure, not a silently substituted deployable policy.
4. Save the frozen policy with input/checkpoint hashes, sampling interval, state-reset
   rules and calibration metrics. Evaluate it on test recordings only after freezing.
5. Report event detection, missed events, false Halt episodes, frame precision/recall,
   false-positive rate and delay with misses reported separately. Use recording-level
   uncertainty estimates when enough recordings exist; avoid treating frames as IID.
6. Evaluate the camera-health-adjusted command separately from the detector/FSM state.
   Freeze camera-health thresholds too; the current audit is not a full-policy validation.

Implementation status: audit and structural split validation are complete. Fitting
and freezing a new policy, independent evaluation, and deployment are pending the
required data/provenance and an agreed operational recall/delay target.

### HALT-F1 implementation and current data availability

The user confirmed on 2026-11-19 that no new untouched labelled recordings are
available. The original-scenario download does not remove this constraint:
its source validation subset is normal-only, and archive splits do not establish
recording independence or absence of overlap with newer releases.

After provenance and split assignments are independently verified, use
experiments.calibration_policy.fit_halt_f1 with finite calibration scores,
binary hazard labels (original label != 0), and a frozen Caution threshold.
It maximizes calibration frame-level F1 over score >= Halt rules with Halt
strictly above Caution. All equal scores enter together; equal F1 values choose
the highest threshold. Missing classes or no useful feasible threshold raise an
error. The returned deployment_ready flag is always false: this helper neither
certifies the data nor validates a full temporal/FSM/camera-health policy.
Do not use final-test labels as its calibration input.


### Precision-policy review correction (2026-11-20)

The historical precision-target selector now lives alongside HALT-F1 in
experiments/calibration_policy.py. It evaluates whole tied-score groups and
requires Halt strictly above Caution. The former selector could accept a partial
score tie even though the deployed >= rule selects every member of that tie.
Regression tests cover that failure and invalid inputs. The no-feasible-threshold
comparison policy returns a threshold above all calibration scores; this is not
an acceptable independently validated deployment policy.

No existing config, scores or result tables were recalibrated by this cleanup.
The correction affects future uses of the historical calibration command; the
current demo policy remains the previously recorded exploratory configuration.


<a id="baseline"></a>

## Published baseline matching: protocol audit

Status: unresolved comparison, 19 November 2026.

The project's original-scenario transfer run is a valid sampled transfer study.
It is not a reproduction of the published autoencoder's test protocol. The
proposal's direct numerical comparison must remain pending until the following
protocol is resolved.

### Verified source and implementation differences

The authors identify TAROS code under OLD_CODE in their
[official repository](https://github.com/idsia-robotics/hazard-detection).
The inspected tree was commit
[0c4814f86d155c75d1699d4f903ec3951dc1f6db](https://github.com/idsia-robotics/hazard-detection/tree/0c4814f86d155c75d1699d4f903ec3951dc1f6db/code/OLD_CODE).
It contained code, but no released checkpoint or per-frame score files in that
subtree.

The code maps Corridors to dataset 2 and S8 to scale level 3. Its defaults select
Factory/S4 instead. The autoencoder works on 64-pixel patches; larger-scale
images use patch sampling, while S8 supplies a single full-image patch. The
runner reports multiple reconstruction-error aggregation metrics. Default
command-line values alone therefore do not identify the published table's
selected experiment. See the pinned
[runner](https://github.com/idsia-robotics/hazard-detection/blob/0c4814f86d155c75d1699d4f903ec3951dc1f6db/code/OLD_CODE/run.py),
[dataset adapter](https://github.com/idsia-robotics/hazard-detection/blob/0c4814f86d155c75d1699d4f903ec3951dc1f6db/code/OLD_CODE/dataset.py)
and
[scenario/scale mapping](https://github.com/idsia-robotics/hazard-detection/blob/0c4814f86d155c75d1699d4f903ec3951dc1f6db/code/OLD_CODE/paper_utils/variables_util.py).

Our current PatchCore transfer uses 600 source training images, 200 source normal
validation images and every 25th original test frame. Its pretrained feature
processing differs from autoencoder reconstruction. Its source operating
threshold is a normal-validation percentile. None of these choices turn a
published AUROC into a thresholded accuracy measurement.

### Acceptance criteria for the direct comparison

1. Identify the exact published table row, dataset release, source training and
   validation membership, image scale, model configuration and score aggregation.
   Reconcile archive frame counts and exclusions with the paper.
2. Obtain the corresponding released weights/scores if available, or reproduce
   the authors' model with their code in an isolated compatible environment.
   Preserve the source commit, dependencies and seeds; do not execute external
   training code in the application environment without reviewing its side effects.
3. Evaluate both methods on identical original frame identities and binary labels.
   A paired subset comparison is possible if both methods score that subset,
   but must be labelled as a new subset experiment rather than reproduction of
   the published full-test number.
4. Compare AUROC with AUROC. For accuracy, freeze an explicit threshold using
   validation data and apply the same threshold-selection protocol to both
   methods. Never choose that threshold from the final test labels.
5. Report different input scales, pretraining and training-data budgets openly.
   Keep the existing Corridors-to-target experiment separate from within-scenario
   baseline training. Do not tune the source model using target labels.
6. Provide recording-level uncertainty only if original recording identities
   become available. Otherwise report point estimates and the dependence
   limitation.

No baseline weights were downloaded, no author contacted, and no autoencoder
training was started during this protocol audit. The existing findings therefore
make no direct superiority claim over the published autoencoder.


<a id="temporal"></a>

## PatchCore temporal experiment

Completed 2026-11-14 using the existing PatchCore checkpoint.
Source artifacts: [comparison](../results/evidence.zip),
[FSM cross-fit](../results/evidence.zip), and
[run provenance](../results/evidence.zip).

### Sample and method

18 complete, non-overlapping windows: six hazard onsets and twelve normal-driving
windows; 2,700 sampled frames (600 hazard, 2,100 normal). Sampling step is three
source frames. Windows stay within one environment, and all positions are
validated before evaluation. The new plan required 1,517 additional images.

Raw, causal mean, median and EMA scores use the same existing Caution/Halt
thresholds. Aggregators reset at each window. No parameter was deployed.
All ten settings detected all six hazard onsets in this sample.

### Selected descriptive comparisons

| Scorer | AUROC | Normal-frame false positives | Hazard-frame recall | False Halt episodes | Median Halt delay (sampled frames) |
| --- | --- | --- | --- | --- | --- |
| Raw | 0.9050 | 3.86% | 80.67% | 3 | 4 |
| Mean, 5 frames | 0.9078 | 3.38% | 79.00% | 1 | 7 |
| Median, 5 frames | 0.9029 | 3.33% | 79.33% | 1 | 6 |
| EMA, alpha 0.2 | 0.9160 | 2.67% | 78.33% | 1 | 8.5 |

The full CSV includes all predefined settings. Smoothing reduced false Halt
episodes but stronger smoothing delayed reactions and reduced frame-level
recall. Detecting all six events does not mean detecting every hazardous frame.

![Temporal comparison](../results/evidence.zip)

### FSM persistence

The 80-setting grid was evaluated on raw scores. Each of two folds has three
hazard and six normal windows. Settings were selected on the other fold.

- Evaluation fold 0: the calibration fold had no setting satisfying the
  20-sampled-frame delay cap and recall constraint. The fallback was the
  per-frame rule; its one false Halt remained one.
- Evaluation fold 1: the other fold selected Caution/Halt/release persistence
  of 5/2/3 frames. False Halts decreased from two to one, event detection stayed
  3/3, and median Halt delay increased from 24 to 25 sampled frames.

The calibration delay cap is not a guaranteed bound on a new evaluation fold.
The CSV records whether selection was feasible, rather than presenting fallback
as a successful constrained choice.

### Interpretation and remaining work

These are exploratory results, not independent final-test estimates. Existing
Halt thresholds were fitted using test labels, only six onsets are included,
and environment boundaries do not prove recording/sortie independence. The
sample differs from the main baseline evaluation; its AUROC is not directly
comparable to the README's pooled baseline.

Delays are sampled-frame counts. Source FPS has not been verified, so no seconds
or real-time deployment claim is made. Median delays exclude missed events.
The runner's elapsed time describes the latest invocation, including cache reuse;
it is not a model latency benchmark.

Frame/clip temporal/FSM integration is now implemented. Independent recording-level
calibration remains blocked by provenance; the paired temporal robustness study is
complete. See [completed studies](guide.md#reproduction) for corruption results,
MVTec localization and measured CPU latency/memory. See [the expose tracker](research.md#status) for the full scope.
The exact published-baseline comparison and independent policy validation remain
unresolved. The original-scenario transfer study is tracked separately.

### Validation

The model scored all 2,700 images. A subsequent local-only run reused all cached
scores without model loading. Unit tests cover sequence integrity, deterministic
sampling, interrupted scoring recovery, changed-input cache rejection, and FSM
and API behavior.

See [architecture and reproduction commands](guide.md#architecture).


<a id="robustness"></a>

## Paired raw/temporal robustness study

Status: full measurement in progress. A successful smoke test is not a measured result.

```powershell
python -m experiments.run_robustness --dest C:\hazards_raw_subset
python scripts/plot_robustness_results.py
```

The experiment uses the same 18 windows and 2,700 frames as the clean temporal
study. It keeps Caution/Halt thresholds fixed and reports all ten predefined
raw/mean/median/EMA settings. These thresholds were informed by test data;
results are exploratory, with no new policy selected or deployed.

Eight conditions: horizontal motion blur (9/25 pixels), Gaussian blur (sigma
1/3 pixels), illumination multipliers (0.5/1.6), and occlusion (10/25% area).
Corruptions operate on decoded source pixels; temporary PNG encoding is lossless.
The clean baseline uses the original JPEGs, avoiding extra JPEG recompression.

Each condition has two schedules:

- Persistent: every frame is corrupted.
- Burst: 3 of every 15 sampled frames are corrupted. Each window has a deterministic
  phase derived from its name and seed, without consulting labels or hazard onset.
  This schedule tests compensation by neighbouring clean frames. It is an experimental
  schedule, not an estimated distribution of real robot-camera failures.

Occlusion location stays fixed inside a window and its visibility toggles during
bursts. Rectangular patches preserve the requested image-area fraction approximately,
subject to rounding. This differs from the old per-frame random square occlusions;
compare against the paired clean baseline here, not against the old robustness table.

The content-addressed clean cache checks image hashes, checkpoint and anomalib
version. Corrupted scores are checkpointed every 128 frames. Identity metadata
also records corruption implementation, config, sampling schedule and seed.
Temporary generated images are removed only after their scores have been cached.
Rerunning regenerates these deterministic inputs and verifies cache identity.

`run.json` distinguishes running from complete experiments. `comparison.csv` is
updated after each completed condition and may therefore be partial while running.
Per-condition score CSVs retain original sequence identity and a corruption mask.
Do not interpret a partial comparison as the full suite. Use a new output directory
if inputs or settings change. Smoke outputs live in a separate subdirectory.

Report AUROC, accuracy, false-positive rate, hazard-frame recall, event detection,
false Halt episodes and median delay. Delay is in sampled frames; missed events
are excluded from median delay and retained in event-detection rates. The current
study applies per-frame thresholds after temporal scoring, without camera-health
escalation or additional FSM persistence. Those remain separate policy experiments.

The curve plots show raw, mean-5, median-5 and EMA-0.2 as fixed descriptive examples;
the CSV preserves all variants. No claim of statistical significance or recording-level
independence is made from these 18 windows.


<a id="literature"></a>

## Literature scope and contribution

Reviewed 19 November 2026. This is a focused source check, not evidence that no
other related work exists.

PatchCore and its memory-bank model are reused from published work; this project
does not introduce a new anomaly-detection architecture.
[Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265) establishes the original
method and industrial benchmark context. Our results must not be presented as a
reproduction of its full MVTec benchmark.

The robot-data baseline is an autoencoder study over three scenarios.
[Mantegazza et al., TAROS 2022](https://arxiv.org/abs/2110.14706) is the appropriate
source. The proposal's numerical comparison needs correction as described in the
[requirement tracker](research.md#status); it cannot establish a matched advantage
from differently sampled experiments.

A categorical claim that feature-memory hazard detection has not been studied
on real robots is no longer defensible. The 2026
[Patch Memory Bank k-NN project](https://zenodo.org/records/19475791) explicitly
uses normal-feature memories for indoor robot hazard detection on MDDRobots-based
data with synthetic hazards. It uses a different dataset from this project, but
is relevant prior work. This source alone neither proves nor rules out prior
PatchCore evaluation on Hazards&Robots.

The defensible project contribution is the reproducible combination of:

- A documented Hazards&Robots adapter with explicit release and scenario identities.
- Paired raw/causal temporal evaluation, including alarm frequency and delay.
- A Corridors-only memory transfer comparison on real Tunnel and Factory scenes.
- Persistent and intermittent corruption schedules, with MVTec mask-based
  localization as a separate reference.
- A tested score-to-FSM/API/dashboard demonstration and an explicit calibration
  exposure audit.

Mean, median, EMA, nearest-neighbour scoring and finite-state machines are existing
techniques. Their integration and measured trade-offs are the project's applied
contribution; no first-in-literature claim is made. The interface recommends
behaviour but does not control a physical robot, so the demo is not evidence of
closed-loop robot safety.

The current evidence supports a bounded conclusion: industrial reference scores
do not guarantee stable robot decisions under domain shifts or camera corruption.
A causal claim about the size of the industrial-to-robot domain gap additionally
requires matched protocols, representative coverage and uncertainty estimated
at verified recording level. Correlated frames must not be treated as thousands
of independent trials.

The [official dataset repository](https://github.com/idsia-robotics/hazard-detection)
also documents the 2022 RAL Real-NVP outlier-exposure study on the extended
Corridors release. Thus a blanket absence-of-normalizing-flow claim is also
inappropriate. Keep dataset version, supervision and model family explicit.
