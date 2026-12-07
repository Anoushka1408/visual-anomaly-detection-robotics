# Research report and proposal checklist

Current project review: **7 December 2026**. Read the [README](../README.md)
for setup, data locations, demo commands and result inspection.
The [original proposal](Revised_Proposal_Visual_Anomaly_Detection.pdf) is preserved.
All numbers below are measured results, not targets or promises.

<a id="status"></a>

## 1. What is complete, and what is not?

The prototype and the main exploratory experiments are implemented and measured.
The strongest controlled finding is a resolution improvement at fixed training-image
and memory-vector budgets. Independent decision-policy validation and an exact
reproduction of the historical published baseline are not complete.

| Expos? requirement | Delivered evidence | Status / remaining condition |
| --- | --- | --- |
| Adopt anomalib PatchCore / WideResNet-50 | Normal memory-bank fitting, robot dataset adapters, inference | Implemented and evaluated |
| Robot data preparation | v3 subset, original v1 scenarios, full original Corridors S8/S1 identities | Complete for declared samples; original recording boundaries unverified |
| Compare with named published AE | Author architecture, paper-informed full 2-million-presentation run and identical test frame IDs | Comparison complete; exact historical normalization/augmentation unresolved |
| Industrial reference | MVTec bottle, cable and carpet; image and pixel metrics | Complete three-category reference, not all 15 categories |
| Temporal scoring | Mean, median and EMA; 18 windows, 2,700 frames, six hazard onsets | Measured; exploratory, not independent confirmation |
| Corridors ? Factory/Tunnel | WRN50 and CLIP evaluated on identical original-scenario samples | Measured; source thresholds fail on target normal frames |
| Blur, illumination and occlusion robustness | Eight conditions, persistent/burst schedules, raw plus temporal variants | Measured; assumptions and exposure limits below |
| FSM and false-alarm/delay trade-off | State logic, persistence grid and exploratory cross-fit | Implemented and measured retrospectively |
| Validation-calibrated HALT F1 (section 7.7) | Threshold fitting and FSM selection on calibration folds; held-out-window metrics | Retrospective experiment complete; independent recording-level validation remains unfulfilled |
| API + React/TypeScript demo | Image/clip upload, heatmap, separate raw/smoothed/FSM/quality states | Implemented; behaviour recommendations, not physical robot control |
| Runtime and memory | Paired CPU app timings and separate T4 batch measurements | Measured; no numeric speed target is specified in the proposal |
| Python 3.12 | Full test suite and both real checkpoints checked on Windows CPU | Verified inference smoke; not a full retraining study |
| Docker + CI | Linux container build, mock startup and offline real-model image/clip parity with synthetic fixture | CI verified; trained research checkpoint also checked through local Windows API, not cross-platform checkpoint parity |
| Experiment tracking | Checksummed JSON/CSV provenance and W&B offline export | Complete offline; no external upload claimed |
| Final submission/public repo | One README, separate report, original proposal, compact evidence and source | Final formatting, professor feedback and publication still require completion |

Faiss and Albumentations were proposed implementation choices, not independently
measured contributions. The installed anomalib path uses PyTorch distance search;
our corruption implementation uses OpenCV. We document actual dependencies rather
than claim unused libraries were part of the experiment.

<a id="report"></a>

## 2. Research question and contribution

Can a published normal-feature memory detector identify unusual imagery from a
moving robot, and how do resolution, temporal filtering, corruption and scenario
changes affect its usefulness?

We reuse PatchCore, WideResNet-50, CLIP, the autoencoder architecture and public
datasets. Our contribution is the reproducible application/evaluation pipeline,
controlled comparisons, temporal/robustness/transfer findings, and integration into
a working decision-recommendation dashboard. Mean, median, EMA and FSMs are existing
techniques. No new architecture or first-in-literature claim is made.

The app's heatmap localises unusual appearance. Hazards&Robots has no pixel masks
in the annotations used here, so robot heatmaps and bounding regions have no
measured pixel-localisation accuracy. MVTec supplies masks for the separate
localisation reference.

### Reading the metrics

- **AUROC:** how well scores rank hazards above normal images across thresholds;
  0.5 is random ranking and 1 is perfect ranking. It is not percentage accuracy.
- **Accuracy:** fraction of all test frames classified correctly at one threshold.
- **Recall:** fraction of true hazard frames flagged; high recall means fewer misses.
- **False-positive rate:** fraction of normal frames incorrectly flagged.
- **Precision:** fraction of flagged frames that are actually hazardous.
- **F1:** harmonic mean of precision and recall at a chosen threshold.
- **Pixel AUROC / AUPRO:** mask-based localisation metrics, used only where masks exist.
- **p95 latency:** 95% of the measured frame times are at or below this value;
  it is not a guaranteed worst-case bound.

## 3. Datasets and fair comparison boundaries

| Study | Data used | Important distinction |
| --- | --- | --- |
| Earlier robot baseline | v3 Corridors sample, 5,194 reported test frames | `1long`, `1short`, `underground` are Corridors environments, not Factory/Tunnel |
| Original scenario transfer | 600 normal Corridors train, 200 normal validation; 719 Corridors, 241 Factory, 2,284 Tunnel test | Original v1 release; test sampled every 25th frame |
| Full AE comparison | 25,844 normal train, 2,040 normal validation, 17,971 test | Original Corridors S8 images for AE; matching S1 frame IDs for PatchCore |
| Matched resolution | Same 600 normal training images, 2,040 validation and 17,971 test | Same input identities, seed, candidate-pool and memory-vector budgets |
| Temporal/robustness | 18 windows, 2,700 frames, six hazard onsets | Window boundaries are not verified independent recording identities |
| MVTec | Bottle, cable, carpet | Industrial reference only |

Archive CRCs, image hashes, manifests and split checks support input integrity.
Distinct image hashes do not prove independent recordings: adjacent video frames
can be near duplicates while their files differ. Report point estimates; do not
interpret thousands of correlated frames as thousands of independent trials.

<a id="baseline"></a>

## 4. Full-test PatchCore versus adapted published autoencoder

The full-budget AE uses the authors' architecture at pinned revision
`0c4814f86d155c75d1699d4f903ec3951dc1f6db`, widths [3,128,256,512,1024], bottleneck 16,
64px inputs, MSE training and MAE anomaly scoring. It completed exactly 2,000,000
sample presentations in 78 epochs, including the final partial epoch. The final
checkpoint was evaluated; an earlier validation-best checkpoint was not selected
post hoc after viewing test results. No test labels selected its training duration.

Both models below are evaluated on the same 17,971 original test frame identities.
Each threshold is its own 95th-percentile normal-validation score.

| Metric | Original PatchCore reference | Full-budget adapted AE |
| --- | ---: | ---: |
| AUROC | **0.8934** | 0.6958 |
| Accuracy | **83.15%** | 64.21% |
| Hazard recall | **71.06%** | 27.57% |
| Normal-frame false-positive rate | 6.29% | **3.76%** |
| Correctly detected hazard frames | 5,955 | 2,310 |
| Missed hazard frames | 2,425 | 6,070 |
| False-positive normal frames | 603 | 361 |

PatchCore ranks and detects hazards better in this comparison, while the AE has
fewer false positives at the chosen rule. Their training counts (600 versus 25,844),
input resolution and ImageNet pretraining differ. This is not a matched architecture
ablation, and it does not show improvement on every metric.

The TAROS paper reports AUROC, including 0.74 for S8 Corridors; the proposal's
approximately 80?84% "accuracy" is not a verified equivalent baseline. Do not compare
our accuracy to a published AUROC or subtract results from different protocols.
The original release's training runner enables augmentation and external noise,
whereas our documented AE run does not. Its missing historical helper/configuration
cannot be inferred with certainty from the newer helper. These differences prevent
claiming exact reproduction of the paper's number.

The [author repository](https://github.com/idsia-robotics/hazard-detection),
[pinned runner](https://github.com/idsia-robotics/hazard-detection/blob/0c4814f86d155c75d1699d4f903ec3951dc1f6db/code/OLD_CODE/run.py)
and [paper](https://arxiv.org/abs/2110.14706) identify the source.
`baseline_source_audit/audit.json` preserves the reviewed source URLs and hashes.

## 5. Strongest controlled improvement: 256px versus 512px

Both fits use 600 identical normal training images, seed 0, 256 sampled candidate
patch vectors per image (153,600 total), and 6,144 selected memory vectors of width
1,536. Each memory bank contains 37,748,736 bytes. Resolution changes compute and
feature sampling; holding the vector count fixed does not make all other costs equal.

| Metric | Matched 256px | Matched 512px |
| --- | ---: | ---: |
| AUROC | 0.8854 | **0.9396** |
| Accuracy | 82.25% | **87.32%** |
| Hazard recall | 69.27% | **77.98%** |
| Normal-frame false-positive rate | 6.41% | **4.51%** |
| True positive / false negative | 5,805 / 2,575 | **6,535 / 1,845** |
| True negative / false positive | 8,976 / 615 | **9,158 / 433** |

That is **730 additional hazardous frames detected and 182 fewer normal-frame false
alarms** on this test set. Accuracy increases by about 5.07 percentage points, recall
by 8.71 points and AUROC by 0.0542. These are frame counts, not independent incidents.

AUROC improves in seven of eight hazard classes. Defects declines slightly
(0.99956 to 0.99576), although defect recall remains 100%. Human recall rises from
48.24% to 61.20%, while hanging-cable recall rises only from 44.37% to 46.83%.
Thin/distant hazards remain a weakness. Numeric classes 2 and 3 have a discrepancy
between upstream names and inspected images; original IDs are preserved and names
are flagged rather than silently corrected.

The original all-patch PatchCore result of 0.8934 is a separate reference. It is not
the matched 256px control of 0.8854. Do not merge these into one baseline.

This resolution hypothesis was motivated by already inspected test errors. It is
one exploratory seed on exposed data, not a fresh independent confirmation. The
result supports a bounded resolution improvement, not state-of-the-art superiority
against all existing methods or a validated robot safety system.

### Compute cost

| Measurement | 256px | 512px |
| --- | ---: | ---: |
| CPU app median/frame | **356.0 ms** | 885.2 ms |
| CPU app p95/frame | **428.7 ms** | 942.9 ms |
| Peak sampled CPU process RSS | **1.132 GB** | 1.171 GB |
| T4 batch-4 throughput | **31.53 frames/s** | 12.19 frames/s |
| T4 amortized time/frame | **31.72 ms** | 82.02 ms |

CPU runs use the same 30 normal validation frames, three warmups and eight Torch
threads, sequentially on one Windows machine. They include model adaptation,
heatmap rendering, camera checks and response processing, but exclude HTTP and
upload decoding. GB is decimal; RSS is sampled every 20 ms. Other system activity
is uncontrolled. These are single-run hardware observations.

512px takes about 2.49 times the median CPU time. T4 throughput is a separate short,
warmed batch measurement, not single-frame API latency. No numeric FPS or latency
acceptance threshold appears in the proposal. The measurement requirement is addressed;
suitability for a specific robot/controller is not established.

<a id="temporal"></a>

## 6. Temporal, robustness and transfer findings

### Temporal filtering

| Fixed descriptive setting | False HALT episodes | Median hazard detection delay |
| --- | ---: | ---: |
| Raw | 3 | 4 sampled frames |
| Median, window 5 | 1 | 6 sampled frames |
| Mean, window 5 | 1 | 7 sampled frames |
| EMA, alpha 0.2 | 1 | 8.5 sampled frames |

These are 18 windows with six hazard onsets, using historical exploratory thresholds.
The measured trade-off is fewer short alarms at a delay cost. Source FPS is not
verified, so these delays must not be relabelled as seconds. Missed events are
reported separately from delay among detected events. Additional FSM persistence
has its own retrospective grid/cross-fit analysis; no independently selected policy
has been deployed.

<a id="robustness"></a>

### Degraded-camera robustness

Eight conditions cover horizontal motion blur (9/25 pixels), Gaussian blur
(sigma 1/3), illumination multipliers (0.5/1.6) and occlusion (10/25% area).
All ten predefined raw/mean/median/EMA settings are retained. Persistent corruption
affects every frame; burst corruption affects three of every 15 sampled frames
with a fixed label-independent phase. MVTec has a separate static robustness suite
including mask-based localisation metrics.

Temporal aggregation can compensate for short perturbations when surrounding
frames are useful; it does not generally repair a persistent distribution shift.
The full condition tables and curves are archived. Do not choose only the best
condition and claim smoothing universally improves robustness. Robot heatmaps have
no pixel-mask ground truth; MVTec pixel metrics cannot validate robot localisation.

### Actual cross-scenario transfer

| Test scenario | WRN50 PatchCore AUROC | CLIP global 1-NN AUROC |
| --- | ---: | ---: |
| Corridors | 0.8842 | 0.7905 |
| Factory | 0.2712 | 0.4109 |
| Tunnel | 0.7497 | 0.6596 |

Memory and thresholds use only Corridors. Both frozen source thresholds flag every
target normal frame: **100% normal-frame false positives** on Factory and Tunnel.
This is a completed negative finding, not a missing experiment. A working detector
in one corridor cannot be assumed usable in a new environment without adaptation.
CLIP uses global embeddings and cosine nearest-neighbour distance; it is not a
patch-level PatchCore variant and supplies no localisation map.

### Industrial reference and earlier robot sample

The MVTec bottle/cable/carpet image AUROCs are 1.000/0.985/0.984; corresponding AUPRO
values are 0.921/0.899/0.928 under the recorded reference protocol. The older v3
robot sample gives PatchCore AUROC 0.9605 and same-memory CLIP 0.9149. These differ
in release, sampling and preprocessing from the full v1 experiment. They are
context, not a controlled numerical estimate of the industrial-to-robot domain gap.

<a id="calibration"></a>

## 7. Calibration, demo and scientific limits

The F1 helper evaluates complete tied-score groups and breaks equal-F1 ties toward
the highest threshold above Caution. The precision-target comparison helper is
also tie-aware. Software correctness does not create valid calibration data.

The exposure audit shows that historical HALT selection used test labels, all
current temporal windows have been evaluated, and metadata does not establish
original recording IDs. The user reported no new recordings. Normal-only validation
cannot optimise HALT F1 because it has no positive hazard examples.

To establish independent validation beyond the retrospective section 7.7 experiment:

1. Obtain verified recording identities, checkpoint training membership, labelled
   calibration recordings and untouched labelled test recordings.
2. Freeze recording-level splits and candidate policy settings before calibration.
3. Optimise HALT F1 on calibration only; compare with the precision-target rule.
4. Freeze the complete policy, including temporal persistence and camera-quality
   guard, then evaluate once on the untouched test recordings.

Until then, app thresholds and policy measurements remain exploratory. The camera
quality gate may escalate a recommendation separately from anomaly scoring; its
historical calibration also does not establish independence. No threshold or app
checkpoint was replaced to make selected demo images look better.

The completed HALT-F1 study uses two deterministic folds of the 18 existing
nonoverlapping windows. Within each fold, Caution is the 95th percentile of
calibration normal scores; Halt maximizes frame-level F1 on calibration labels,
strictly above Caution. The existing persistence grid is selected on that same
calibration fold. Each window is evaluated once per rule using the opposite
fold's thresholds and settings. The app configuration is unchanged.

| Pooled out-of-fold measurement | Calibrated per-frame cutoff | Calibrated FSM |
| --- | ---: | ---: |
| HALT F1 | 0.7894 | 0.7804 |
| Hazardous-frame recall | 69.33% | 66.33% |
| HALT precision | 91.63% | 94.76% |
| Normal frames in HALT | 1.81% | 1.05% |
| False-HALT episodes | 15 | 3 |
| Detected annotated onsets | 6/6 | 6/6 |

Fold-specific median HALT delays increase from 0 to 4 and from 24 to 25 sampled
frames. These medians are not averaged into a pooled latency. Only six onsets are
available. No verified source frame rate or independent recording identities are
claimed. F1 maximization applies to the per-frame threshold on calibration data;
the persistence rule trades recall/F1 for fewer false stops. Evidence, fold
assignments, per-frame predictions and calibration receipts are under
`halt_f1_retrospective/` in `results/evidence.zip`.

The API supports bounded frame/clip analysis and shows a behaviour recommendation.
There is no physical robot integration, live streaming or proven safe closed loop.
The 512px candidate is not the default deployed app model. A demo illustrates
behaviour; the saved full-test tables establish the reported performance.

Other submission limits: one exploratory resolution seed; correlated frames;
limited temporal/MVTec coverage; disputed class names; incomplete historical AE
settings; no cross-platform parity measurement for the trained research checkpoint. Expected hypotheses need not all be
confirmed. Negative transfer results and accuracy/speed trade-offs are valid findings.

## 8. Reproducibility and evidence map

Run these from the project root without a GPU or raw dataset downloads:

```powershell
python -m experiments.summarize_transfer --resolution
python -m experiments.summarize_transfer --full-corridors
python scripts/restore_results.py
```

The first two commands verify and regenerate tables/figures from archived scores.
They do not retune thresholds or fit models. Results are in ignored work folders;
see the [README](../README.md#retained-research-commands) for other experiment entry points.
Restoration defaults to `results/_work/restored/`; raw archive paths below are relative to it.

| Inside `results/evidence.zip` | Contents |
| --- | --- |
| `autoencoder_full_budget/` | Protocol, history, scores, full-budget status and frozen source bundle |
| `patchcore_full_corridors/` | Full-test scores, identities, protocol and original comparison |
| `resolution_comparison/` | Paired scores, fit budgets, hashes, runtime and per-class results |
| `runtime_resolution/` | Actual CPU app timings and model verification |
| `temporal/`, `temporal_robustness/` | Clean and corrupted sequence studies |
| `scenario_transfer/`, `scenario_transfer_clip/`, `scenario_comparison/` | Original scenario transfer |
| `mvtec_reference/` | Three industrial-category studies and plots |
| `full_corridors_visual_review/` | 29 selected error/correct examples; diagnostic, not representative sampling |
| `calibration_audit/` | Exposure and recording-provenance blockers |
| `portability/` | Python 3.12/3.13 checkpoint parity and package inventory |
| `wrapup/` | Dated verification and offline tracking receipt; later portability records supersede the earlier 3.12 limitation |
| `submission_history/2026-12-05/` | Historical documents before consolidation, for detailed old commands and audit history |
| `submission_review/` | Latest regenerated figures, source/asset provenance and verification receipt |

Windows Python 3.12 and 3.13 previously passed all 143 tests. On three shared
normal validation images per fitted resolution, both environments produced identical
scores and heatmaps and exercised the app frame path. This is a six-pair CPU inference
smoke check, not full retraining or Linux/container parity. The final submission
review adds tests for the saved-resolution evidence verifier; its dated receipt
records the updated test count and browser result.

Raw data, installed environments and fitted checkpoints remain local/ignored.
Git alone is not a backup of those files. Preserve them separately before submission.
Archived historical evidence is retained byte-for-byte; cleanup does not revise
old scientific measurements. W&B tracking is offline and no upload is claimed.

<a id="literature"></a>

## 9. Literature positioning and claims to use

The original [PatchCore paper](https://arxiv.org/abs/2106.08265) supplies the adopted
method. [Hazards&Robots](https://pmc.ncbi.nlm.nih.gov/articles/PMC10294035/) and the
[TAROS baseline](https://arxiv.org/abs/2110.14706) supply the robot context.
Keep the [original v1 release](https://zenodo.org/records/7035788) separate from the
[later Corridors release](https://zenodo.org/records/7859211).

The earlier focused literature review found related robot feature-memory work,
including [Patch Memory Bank k-NN](https://zenodo.org/records/19475791), and the
[official dataset repository](https://github.com/idsia-robotics/hazard-detection)
documents a Real-NVP outlier-exposure study. Therefore the proposal's blanket claims
of no memory-based or flow-based robot work should not be repeated. This is not
an exhaustive literature review or a claim that the cited project uses our dataset.

A defensible conclusion is:

> Under the declared experimental protocol, higher-resolution PatchCore improved
> detection at a fixed memory-vector budget, with greater compute cost. Temporal
> filtering reduced short false alarms at a measurable delay cost. Source-only
> thresholds failed under cross-scenario transfer. These results motivate explicit
> calibration and domain checks before using anomaly scores for robot decisions.

Do not claim universal superiority, exact paper reproduction, statistical significance
from correlated frames, or independently validated robot safety. Before final submission,
incorporate professor feedback and confirm the required report/slides/demo format.


## 10. Research extension: foundation-feature memory (protocol fixed 5 December)

The next question is whether self-supervised transformer patch features improve
robot hazard detection under a compact memory budget. The three-seed experiment is now verified; its false-positive constraint failed.
The full findings and limitations are recorded below. [AnomalyDINO](https://github.com/dammsi/AnomalyDINO)
provides the published motivation; its current documentation also compares DINOv3
and notes that newer features do not automatically improve its default results.
[DINOv3](https://github.com/facebookresearch/dinov3) remains a subsequent candidate
subject to access, licensing and a separately declared protocol.

The implemented first candidate uses DINOv2 ViT-S/14, pinned public timm weights
at revision `4610ca143709d58a633b6397a74412c2c3842454`. It uses full-frame RGB
bicubic resize to 518px (a multiple of patch size 14), model-config normalization,
last-block patch tokens, unit-normalized features, deterministic 256-patch sampling
per training image, and a 6,144-vector k-center memory. Image score is the mean
of the worst 1% patch cosine nearest-memory distances (rounded up). No scene
background is masked and no rotation augmentation is applied. These are explicit
robot-domain adaptations, not reproduction of the AnomalyDINO benchmark.

Same 600 normal training images, 2,040 validation and 17,971 test identities as
the existing comparison. Threshold remains the 95th normal-validation percentile.
Seeds 0, 1 and 2 are declared now and every result is retained. The candidate's
384-dimensional bank has 9,437,184 float32 bytes versus PatchCore's 37,748,736;
this is memory-bank storage only, not total process/GPU memory. Its 518px input,
representation, metric and aggregation differ from PatchCore: a system comparison,
not an isolated causal backbone ablation. Existing baseline seed variability has
not been measured by this extension.

Before the full run, the prospective success rule is: across the three candidate
seeds, mean AUROC and recall exceed the existing 512px reference (0.9395683 and
0.7798329) while mean normal-frame false-positive rate is no higher than 0.0451465.
Also show each seed and each hazard class; mark inconsistent directions explicitly.
This rule defines an engineering target, not a significance test or a requirement
to hide negative results. Runtime and total memory must be measured and reported
separately before claiming an efficiency improvement or promoting a model.

The local eight-normal-image smoke run completed, including fixed-weight loading,
feature extraction, memory construction and finite validation scoring. It measures
no detection accuracy. Full Colab results have now been returned and verified. Current tests
pass 148 cases. No new candidate has replaced the deployed app or old result tables.

Work order with up to a month available, targeting roughly two weeks first:

1. Run the fixed three-seed foundation comparison and verify its exported evidence.
2. Compare per-class failures and actual runtime; retain negative outcomes. Predeclare
   any subsequent scoring/feature ablation before running it, rather than repeatedly
   adjusting settings to maximize the exposed test score.
3. Evaluate the selected candidate on the declared temporal, corruption and scenario
   studies; improvement on clean Corridors alone is insufficient.
4. Seek genuinely untouched recording-level evaluation data. Without that evidence,
   the extension and HALT-F1 policy cannot be called independently validated.
5. Execute container validation and incorporate professor feedback into the final
   write-up. Modern features do not waive original proposal requirements.

All experiments on the existing exposed test set remain exploratory even though
this new protocol is fixed before its own run. No spectacular outcome is promised.


### Verified three-seed foundation results

All three seeds completed on the expected 600 normal training, 2,040 validation
and 17,971 test identities. Source code matches the frozen input bundle; protocol,
score and fitted-memory hashes match. Overall/per-class metrics were recomputed,
and all three protocols match except seed. No seed was discarded.

| Metric | Matched PatchCore 512px | DINOv2 mean (three seeds) |
| --- | ---: | ---: |
| AUROC | 0.9396 | **0.9593** |
| Accuracy at frozen validation rule | 87.32% | **88.46%** |
| Hazard recall | 77.98% | **90.88%** |
| Normal-frame false-positive rate | **4.51%** | 13.66% |
| Memory-bank storage | 37.75 MB | **9.44 MB** |

DINOv2 AUROC is 0.9571/0.9611/0.9598 across seeds (sample standard deviation
0.0021). Recall ranges 90.54?91.25%; false-positive rate ranges 12.98?14.49%.
True positives are 7,612/7,647/7,587 versus 6,535 for PatchCore 512px; false
positives are 1,390/1,295/1,245 versus 433. This is roughly 1,080 additional
hazardous frames detected, but roughly 877 additional normal-frame false alarms
on average. These are frame counts, not independent incidents.

**The predeclared overall success rule failed.** AUROC and recall improved,
but the false-positive constraint did not. The candidate must not replace the
app's model/policy based on this result. Its accuracy increase does not erase
the operational cost of more false alarms.

The improvement is especially strong for humans: mean per-class AUROC 0.9903
versus 0.8885, and recall 97.74% versus 61.20%. Hanging-cable AUROC improves
0.8394 ? 0.9281 and recall 46.83% ? 78.99%. Recall comparisons use each model's
validation-derived threshold and therefore have different false-positive rates.
Water becomes worse: AUROC 0.9002 ? 0.7531 and recall 72.28% ? 56.72%.
Screw-class AUROC also declines (0.9542 ? 0.9444). Do not claim every hazard improves.

A post-result descriptive ROC diagnostic addresses ranking at common false-positive
rates without choosing a deployment threshold:

| Test ROC diagnostic | PatchCore 512px recall | DINOv2 mean recall |
| --- | ---: | ---: |
| At no more than 1% test FPR | 60.14% | **73.89%** |
| At no more than 5% test FPR | 78.66% | **84.58%** |

These are empirical ROC envelopes using test labels, not validation-selected
operating points. They support better low-FPR ranking but cannot be used to
retroactively tune a deployable threshold or rescue the predeclared success rule.
Independent representative calibration and testing are still needed.

Short T4 batch-4 throughput was 24.67/19.95/20.19 frames/s, compared with the
previous 12.19 frames/s for PatchCore 512px. This is promising but comes from
separate runs and slightly different software/preprocessing paths; it is not a
matched simultaneous hardware benchmark. CPU application latency has not yet
been measured for this model. Smaller memory bank is not the same as fourfold
lower total model/process memory.

Evidence is under `foundation_comparison/` and `foundation_review/` in the same
archive. Large fitted memories are retained locally under
`results/_work/foundation_review/seed_*/memory.pt`, and the original returned ZIP
is retained in Downloads. The archive excludes those tensor files while keeping
their hashes and verified provenance. All preceding archive members and CSV rows
were preserved. The next research priority is representative calibration and
understanding the water/normal-scene failures, not another uncontrolled model swap.


## Repository consolidation (6 December 2026)

README.md is now the sole usage guide; this document is the separate scientific
report. The older numbered phase scripts, optional onboarding tools and historical
notebook sections were removed from the active tree after a byte-verified full
source snapshot was added to `archive/2026-12-06/source/` in the evidence archive.
This preserves negative results and reproducibility without keeping obsolete
entry points beside the current runners. FSM evaluation remains available as
`python -m experiments.fsm`; the calibration audit reads its historical source
from the archive. Tests remain active, including regression coverage for that fallback.

MVTec moved from `datasets/MVTecAD` to `data/MVTecAD`; 6,644 files and their
5,271,247,124 total bytes were preserved. Current MVTec commands use the new root.
Archived absolute paths are historical provenance, not rewritten measurements;
old path-bound caches require their frozen environment or a fresh run directory.
The external `C:\hazards_raw_subset` demo dataset was not moved. New outputs and
restored evidence default to ignored `results/_work/`. No models were retrained,
no thresholds changed and no adverse scientific findings were discarded.

Cleanup validation: 149 tests pass in both Python 3.12 and 3.13; desktop/mobile
image/clip browser checks pass with external requests blocked. The archived-source
calibration audit, restored-evidence path, main resolution comparison and consolidated
FSM command were exercised successfully. Model weights and deployment thresholds
were not changed.

The later data cleanup retained the three measured MVTec categories and removed
twelve unused categories plus three byte-verified redundant Hazards&Robots ZIPs.
It removed 4,663,810,864 logical bytes. All retained MVTec images/masks and the
demo checkpoint were checked; model weights and thresholds were unchanged.
The cleanup inventory and receipt are archived under `data_cleanup/2026-12-06/`.


## Public-data calibration and current completion boundary (7 December 2026)

The returned public-calibration run was verified against its frozen bundle, image
manifest, model parity checks and recomputed metrics. It used 400 additional v3.1
images only for calibration and retained the original v1 test scores. It failed:
PatchCore recall fell from 77.98% to 3.10%; DINOv2 mean recall fell to 19.29%,
compared with 85.04% under its original normal-validation 99th-percentile rule.
Both new policies produced zero normal false positives by missing most hazards.
The new normal-image score distribution was much higher. This is evidence against
transferring these thresholds across releases, not proof of the specific visual
cause. These policies were rejected; app settings remain unchanged. Evidence and
the verification receipt are under `public_calibration/` in the archive.

The next protocol refits both methods on the same 600 v3.1 normal training images,
calibrates using that release's normal validation split, and evaluates a fixed
stratified subset of up to 5,344 test images. Validation metadata lists 2,802 IDs,
but frame 2777 is absent from the published archive: 2,801 are available before
image-hash screening. The repair preserves the old preparation protocol and
records the source change. All three DINOv2 seeds and both declared percentile
policies must be reported. GPU fitting and evaluation are pending Colab access.
No performance improvement is claimed for this unfinished experiment.

Public data replaces any dependency on private recordings or author replies for
this extension. This does not fulfil the original independent-recording validation
claim: official split names and unique hashes cannot prove recording independence.
Likewise, the adapted AE is retained as an explicitly adapted baseline; unknown
historical training details are not invented. These are scope limitations to state
in the submission, not missing code that can be solved by further threshold tuning.

Local work focuses on the dashboard, reproducible result inspection and final
presentation. Optional portable packaging was removed to keep the maintained
workflow compact. The dashboard now exposes live examples, raw/smoothed clip traces,
verified comparisons and class-level gains and failures without new UI dependencies. The existing app demonstrates the historical PatchCore model; a
future candidate requires its own compatible adapter and calibrated policy before
deployment. Publication, final submission formatting and any professor-requested
changes remain separate from completion of the exploratory research software.


### Dataset organisation (7 December 2026)

The active local data now has two groups: `data/robot/` and `data/industrial/`.
The robot group contains `original_64`, `original_512` and `corridors_v3`; the
industrial group contains `mvtec`. This is a folder reorganisation, not a resplit
or a new experiment. Active command defaults were updated. Existing relative
image manifests remain valid; archived absolute paths are preserved as historical
provenance and must not be interpreted as current local paths. The original
versus newer release boundary and robot versus industrial boundary are maintained.
The README contains the short comparison guide.


### Module consolidation (7 December 2026)

Seven small helper files were folded into broader responsibility modules:
`app/decisions.py`, `experiments/runtime.py`, `experiments/sequences.py` and
`experiments/metrics.py`. Imports and provenance code-file lists were updated.
The pre-cleanup source and active notebook are preserved under
`archive/2026-12-07/pre_module_cleanup/` in the evidence archive. Model weights,
thresholds and frozen Colab input bundles were not changed. The README and this
report remain the only maintained Markdown documents.
