# Project structure

- `app/`: runtime API, dashboard, camera checks, temporal scorer and FSM.
- `experiments/`: reusable sequence planning, validation, model loading, metrics,
  content-addressed score caching, and the temporal experiment runner.
- `scripts/`: reproducible command-line entry points and historical experiments.
- `tests/`: runtime, experiment logic and interruption/recovery checks; no model download.
- `results/`: small measured artifacts, with temporal runs under `results/temporal/`.
- `docs/`: proposal, experiment instructions and architecture.

The five root `setup_*.py` generators were removed. They embedded obsolete copies
of source files and could overwrite fixes; Git history preserves them.
Historical phase 2?6 experiments remain because they reproduce reported results.

## Temporal experiment

Run from the repository root:

    python -m experiments.run_temporal --dest C:\hazards_raw_subset --plan-only
    python -m experiments.run_temporal --dest C:\hazards_raw_subset --prepare-only
    python -m experiments.run_temporal --dest C:\hazards_raw_subset --smoke
    python -m experiments.run_temporal --dest C:\hazards_raw_subset

Use `--local-only` to prohibit downloads, `--ckpt` to override the configured model,
and `--output` for a separate experiment directory. Rerun the same command after
interruption: successful scoring chunks are saved atomically and reused.
Checkpoint/image hashes and anomalib version must match before cached scores
are accepted. Do not run concurrent writers against the same output directory.

Artifacts: `manifest.csv`, `sequence_cache.json`, `scores.csv`,
`comparison.csv`, and `run.json`. Smoke mode prepares only 12 sampled images, has a separate cache, and does not
produce a scientific evaluation. Model loading remains lazy so unit tests need
no PyTorch or dataset.

Windows remain in one environment and do not overlap. Metadata is aligned by
frame ID. Every sampled position must exist; missing images and scores cause
failure instead of silently shifting hazard onset timing.

## Interpretation

The comparison uses a fixed grid of raw/mean/median/EMA scores and existing
thresholds. It is exploratory: the deployed Halt threshold already used test
labels. Do not claim independent final test performance or deploy a selected
setting based on this table. Median delay excludes undetected events; read it
alongside event-detection rate. Delay defaults to sampled frames; supply
`--fps` only after verifying the original recording rate.

FSM evaluation now reuses the same scores without reloading the model:

    python scripts/phase7_stream_fsm.py

It saves `fsm_grid.csv`, `fsm_crossfit.csv`, and `fsm_run.json`. The delay cap
is expressed in sampled frames (`--delay-cap-frames`); there is no implicit FPS.
The old `--dest/--ckpt/--reuse/--write` scoring/deployment options are replaced
by `--scores` and the separate resumable runner. Its window-level split is
exploratory and does not establish independent recording-level validation. The application now serves individual frames and bounded video clips through
`/predict/clip`. `app/video.py` handles sequential decoding; `app/decisions.py`
creates a fresh causal scorer and FSM for each clip. The camera-health guard
applies after the FSM. Dashboard assets live separately in `app/static/`.
Live camera streaming and independent deployment calibration remain pending.

## Plot saved results

    python scripts/plot_temporal_results.py

This exports a static figure comparing frame recall/false positives and event
false Halts/delay. Consult event-detection rate in the CSV alongside the delay
plot; missed events are not assigned an artificial delay.
