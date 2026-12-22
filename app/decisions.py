"""Per-stream smoothing, persistence and decision recommendations."""

from collections import deque
from math import isfinite
from statistics import mean, median


class TemporalScorer:
    """Smooth scores causally; reset between clips to prevent history leakage."""

    def __init__(self, method="raw", window=5, alpha=0.3):
        if method not in {"raw", "mean", "median", "ema"}:
            raise ValueError("Unknown temporal method")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError("window must be a positive integer")
        if not isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.method, self.window, self.alpha = method, window, alpha
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.window)
        self.value = None

    def update(self, score):
        score = float(score)
        if not isfinite(score):
            raise ValueError("score must be finite")
        self.history.append(score)
        if self.method == "raw":
            self.value = score
        elif self.method == "ema":
            self.value = (
                score
                if self.value is None
                else self.alpha * score + (1 - self.alpha) * self.value
            )
        else:
            self.value = (mean if self.method == "mean" else median)(self.history)
        return self.value

    def run(self, scores):
        return [self.update(score) for score in scores]


NORMAL, CAUTION, HALT = "NORMAL", "CAUTION", "HALT"


class StreamFSM:
    """Require consecutive threshold crossings before changing recommendation.

    Scores equal to a threshold count as above it. Release requires consecutive
    frames below the relevant threshold; all persistence lengths count samples.
    """

    def __init__(
        self, caution, halt, caution_frames=1, halt_frames=1, release_frames=1
    ):
        if not isfinite(caution) or not isfinite(halt) or caution >= halt:
            raise ValueError("Thresholds must be finite with caution < halt")
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in (caution_frames, halt_frames, release_frames)
        ):
            raise ValueError("Persistence settings must be positive integers")
        self.caution_threshold = caution
        self.halt_threshold = halt
        self.caution_frames = caution_frames
        self.halt_frames = halt_frames
        self.release_frames = release_frames
        self.reset()

    def reset(self):
        self.state = NORMAL
        self.frames = 0
        self._above_caution = 0
        self._above_halt = 0
        self._below_caution = 0
        self._below_halt = 0

    def update(self, score):
        if not isfinite(score):
            raise ValueError("score must be finite")
        above_caution = score >= self.caution_threshold
        above_halt = score >= self.halt_threshold
        self._above_caution = self._above_caution + 1 if above_caution else 0
        self._above_halt = self._above_halt + 1 if above_halt else 0
        self._below_caution = 0 if above_caution else self._below_caution + 1
        self._below_halt = 0 if above_halt else self._below_halt + 1
        if self.state == NORMAL:
            if self._above_halt >= self.halt_frames:
                self.state = HALT
            elif self._above_caution >= self.caution_frames:
                self.state = CAUTION
        elif self.state == CAUTION:
            if self._above_halt >= self.halt_frames:
                self.state = HALT
            elif self._below_caution >= self.release_frames:
                self.state = NORMAL
        else:  # HALT
            if self._below_halt >= self.release_frames:
                self.state = CAUTION if above_caution else NORMAL
        self.frames += 1
        return self.state

    def run(self, scores):
        return [self.update(s) for s in scores]


COMMANDS = {
    "NORMAL": "Continue",
    "CAUTION": "Slow down and log the anomaly position",
    "HALT": "Stop and send the anomalous region to the control system",
}


def score_state(score, caution, halt):
    return "HALT" if score >= halt else "CAUTION" if score >= caution else "NORMAL"


def apply_quality_guard(state, flags):
    """Raise a normal decision to Caution when image quality is suspect, never Halt."""
    if not flags:
        return state, ""
    detail = ", ".join(flags)
    if state == "NORMAL":
        return (
            "CAUTION",
            f"Camera image looks degraded ({detail}); detector may be unreliable",
        )
    return state, f"Camera image also looks degraded ({detail})"


class StreamDecision:
    """A new instance belongs to exactly one clip; no shared mutable stream state."""

    def __init__(
        self,
        caution,
        halt,
        method="raw",
        window=5,
        alpha=0.3,
        caution_frames=1,
        halt_frames=1,
        release_frames=1,
    ):
        self.scorer = TemporalScorer(method, window, alpha)
        self.fsm = StreamFSM(caution, halt, caution_frames, halt_frames, release_frames)

    def update(self, raw_score):
        smoothed = self.scorer.update(raw_score)
        return smoothed, self.fsm.update(smoothed)

    def reset(self):
        self.scorer.reset()
        self.fsm.reset()
