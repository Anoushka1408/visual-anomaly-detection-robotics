"""Causal score aggregation; create/reset one instance per independent stream."""
from collections import deque
from math import isfinite
from statistics import mean, median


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
            self.value = score if self.value is None else self.alpha * score + (1 - self.alpha) * self.value
        else:
            self.value = (mean if self.method == "mean" else median)(self.history)
        return self.value

    def run(self, scores):
        return [self.update(score) for score in scores]
