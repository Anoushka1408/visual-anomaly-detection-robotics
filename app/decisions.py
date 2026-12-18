"""Per-stream smoothing, persistence and decision recommendations."""

from collections import deque
from math import isfinite
from statistics import mean, median


# Temporal


class TemporalScorer:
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


# Fsm

NORMAL, CAUTION, HALT = "NORMAL", "CAUTION", "HALT"


class StreamFSM:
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
        self.t1, self.t2 = caution, halt
        self.kc, self.kh, self.m = caution_frames, halt_frames, release_frames
        self.reset()

    def reset(self):
        self.state = NORMAL
        self.frames = 0
        self._above1 = self._above2 = self._below1 = self._below2 = 0

    def update(self, score):
        if not isfinite(score):
            raise ValueError("score must be finite")
        above1, above2 = score >= self.t1, score >= self.t2
        self._above1 = self._above1 + 1 if above1 else 0
        self._above2 = self._above2 + 1 if above2 else 0
        self._below1 = 0 if above1 else self._below1 + 1
        self._below2 = 0 if above2 else self._below2 + 1
        if self.state == NORMAL:
            if self._above2 >= self.kh:
                self.state = HALT
            elif self._above1 >= self.kc:
                self.state = CAUTION
        elif self.state == CAUTION:
            if self._above2 >= self.kh:
                self.state = HALT
            elif self._below1 >= self.m:
                self.state = NORMAL
        else:  # HALT
            if self._below2 >= self.m:
                self.state = CAUTION if above1 else NORMAL
        self.frames += 1
        return self.state

    def run(self, scores):
        return [self.update(s) for s in scores]


# Decisions

COMMANDS = {
    "NORMAL": "Continue",
    "CAUTION": "Slow down and log the anomaly position",
    "HALT": "Stop and send the anomalous region to the control system",
}


def score_state(score, caution, halt):
    return "HALT" if score >= halt else "CAUTION" if score >= caution else "NORMAL"


def apply_quality_guard(state, flags):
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
