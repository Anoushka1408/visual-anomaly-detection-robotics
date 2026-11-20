# Literature scope and contribution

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
[requirement tracker](expose_progress.md); it cannot establish a matched advantage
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
