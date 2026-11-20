# PatchCore temporal experiment

Completed 2026-11-14 using the existing PatchCore checkpoint.
Source artifacts: [comparison](../results/temporal/comparison.csv),
[FSM cross-fit](../results/temporal/fsm_crossfit.csv), and
[run provenance](../results/temporal/run.json).

## Sample and method

18 complete, non-overlapping windows: six hazard onsets and twelve normal-driving
windows; 2,700 sampled frames (600 hazard, 2,100 normal). Sampling step is three
source frames. Windows stay within one environment, and all positions are
validated before evaluation. The new plan required 1,517 additional images.

Raw, causal mean, median and EMA scores use the same existing Caution/Halt
thresholds. Aggregators reset at each window. No parameter was deployed.
All ten settings detected all six hazard onsets in this sample.

## Selected descriptive comparisons

| Scorer | AUROC | Normal-frame false positives | Hazard-frame recall | False Halt episodes | Median Halt delay (sampled frames) |
| --- | --- | --- | --- | --- | --- |
| Raw | 0.9050 | 3.86% | 80.67% | 3 | 4 |
| Mean, 5 frames | 0.9078 | 3.38% | 79.00% | 1 | 7 |
| Median, 5 frames | 0.9029 | 3.33% | 79.33% | 1 | 6 |
| EMA, alpha 0.2 | 0.9160 | 2.67% | 78.33% | 1 | 8.5 |

The full CSV includes all predefined settings. Smoothing reduced false Halt
episodes but stronger smoothing delayed reactions and reduced frame-level
recall. Detecting all six events does not mean detecting every hazardous frame.

![Temporal comparison](../results/temporal/comparison.png)

## FSM persistence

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

## Interpretation and remaining work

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
complete. See [completed studies](completed_studies.md) for corruption results,
MVTec localization and measured CPU latency/memory. See [the expose tracker](expose_progress.md) for the full scope.
The exact published-baseline comparison and independent policy validation remain
unresolved. The original-scenario transfer study is tracked separately.

## Validation

The model scored all 2,700 images. A subsequent local-only run reused all cached
scores without model loading. Unit tests cover sequence integrity, deterministic
sampling, interrupted scoring recovery, changed-input cache rejection, and FSM
and API behavior.

See [architecture and reproduction commands](architecture.md).
