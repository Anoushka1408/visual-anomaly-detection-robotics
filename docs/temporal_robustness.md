# Paired raw/temporal robustness study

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
