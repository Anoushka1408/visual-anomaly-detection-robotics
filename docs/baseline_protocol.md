# Published baseline matching: protocol audit

Status: unresolved comparison, 19 November 2026.

The project's original-scenario transfer run is a valid sampled transfer study.
It is not a reproduction of the published autoencoder's test protocol. The
proposal's direct numerical comparison must remain pending until the following
protocol is resolved.

## Verified source and implementation differences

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

## Acceptance criteria for the direct comparison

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
