"""
Streaming Normal / Caution / Halt state machine with persistence (hysteresis).

A single noisy frame should not stop a robot, and one clean frame should not release a stop.
  caution_frames  consecutive frames at or above the Caution threshold to ENTER Caution
  halt_frames     consecutive frames at or above the Halt threshold to ENTER Halt
  release_frames  consecutive frames below a state's threshold to LEAVE that state
With all three set to 1 it is the plain per-frame rule.
"""
from math import isfinite

NORMAL, CAUTION, HALT = "NORMAL", "CAUTION", "HALT"


class StreamFSM:
    def __init__(self, caution, halt, caution_frames=1, halt_frames=1, release_frames=1):
        if not isfinite(caution) or not isfinite(halt) or caution >= halt:
            raise ValueError("Thresholds must be finite with caution < halt")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1
               for v in (caution_frames, halt_frames, release_frames)):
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
