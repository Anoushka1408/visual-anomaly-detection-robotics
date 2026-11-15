"""Per-stream score aggregation and decision policy."""
from app.fsm import StreamFSM
from app.temporal import TemporalScorer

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
        return "CAUTION", f"Camera image looks degraded ({detail}); detector may be unreliable"
    return state, f"Camera image also looks degraded ({detail})"


class StreamDecision:
    """A new instance belongs to exactly one clip; no shared mutable stream state."""

    def __init__(self, caution, halt, method="raw", window=5, alpha=0.3,
                 caution_frames=1, halt_frames=1, release_frames=1):
        self.scorer = TemporalScorer(method, window, alpha)
        self.fsm = StreamFSM(caution, halt, caution_frames, halt_frames, release_frames)

    def update(self, raw_score):
        smoothed = self.scorer.update(raw_score)
        return smoothed, self.fsm.update(smoothed)

    def reset(self):
        self.scorer.reset()
        self.fsm.reset()
