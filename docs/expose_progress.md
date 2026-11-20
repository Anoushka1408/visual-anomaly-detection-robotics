# Expose completion tracker

Reviewed against `Revised_Proposal_Visual_Anomaly_Detection.pdf`, updated 2026-11-19.
See [completed studies and reproduction](completed_studies.md) for measured results.
Implementation, completed measurements and independent scientific validation are
separate statuses. A working command alone does not complete an experiment.

| Requirement | Current evidence/status | Remaining work |
| --- | --- | --- |
| Adopt anomalib PatchCore/WRN50 | Complete baseline; `results/phase4_*`; environment snapshot recorded | Cross-platform pinned runtime verification |
| Representative robot dataset preparation | v3.1 subsets plus verified 4,044-image v1 scenario sample | Verified recording identities; full published-protocol matching |
| Published autoencoder comparison (4.1, 7.3) | Source checked; proposal metric/version mismatch found | Complete [matched protocol](baseline_protocol.md): same-frame autoencoder/PatchCore evaluation; no direct published-number claim |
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

## Corrections required before final submission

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

## Current execution order

Cross-scenario WRN50/CLIP experiments and reporting are complete. Resolve the published
baseline protocol, recording provenance and untouched calibration/test data. Verify
Docker and the proposal's Python 3.12 runtime when available. The current local
measurements use Python 3.13; CI/Docker currently target 3.11. Do not label these
remaining validation requirements complete.
