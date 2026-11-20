# Independent calibration: audit and next requirements

## Current finding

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

## Reproduce

```powershell
python -m experiments.split_audit --dest C:\hazards_raw_subset
```

Outputs in `results/calibration_audit/`:

- `audit.json`: counts, input hashes, evidence and unresolved requirements.
- `window_exposure.csv`: per-window exact overlap with phase4 test frames.

The command deliberately reports `blocked_for_independent_calibration`; exit code
zero means the audit completed, not that the data passed independence checks.

## Required provenance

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

## Calibration protocol once provenance is verified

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

## HALT-F1 implementation and current data availability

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
