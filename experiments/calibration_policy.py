"""Calibration-only HALT-F1 objective from expose section 7.7.

This function does not select data, prove independence, or deploy a threshold.
Call only after verifying the calibration split; test labels must remain sealed.
"""
import numpy as np


def fit_halt_f1(calibration_scores, calibration_labels, caution):
    scores=np.asarray(calibration_scores,dtype=float)
    labels=np.asarray(calibration_labels)
    if scores.ndim!=1 or scores.shape!=labels.shape or not len(scores):
        raise ValueError("Need aligned nonempty calibration scores and labels")
    if not np.isfinite(scores).all() or not np.isfinite(caution):
        raise ValueError("Scores and caution threshold must be finite")
    if not np.isin(labels,[0,1]).all() or len(np.unique(labels))!=2:
        raise ValueError("HALT-F1 calibration requires both normal and hazard labels")
    order=np.argsort(-scores,kind="stable")
    values=scores[order]
    positives=labels[order].astype(int)
    ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(values)-1]
    # A >= threshold rule selects all tied scores, never a partial tie group.
    true_positive=np.cumsum(positives)[ends]
    predicted=ends+1
    actual=int(positives.sum())
    f1=2*true_positive/(predicted+actual)
    valid=(values[ends]>caution)&(true_positive>0)
    if not valid.any():
        raise ValueError("No useful Halt threshold strictly above Caution on calibration data")
    candidates=np.flatnonzero(valid)
    index=int(candidates[np.argmax(f1[candidates])])
    tp=int(true_positive[index]); fp=int(predicted[index]-tp); fn=actual-tp
    return {"halt":float(values[ends[index]]),"caution":float(caution),
        "calibration_f1":float(f1[index]),"calibration_precision":tp/(tp+fp),
        "calibration_recall":tp/actual,"tp":tp,"fp":fp,"fn":fn,
        "calibration_frames":len(scores),"tie_break":"highest threshold among equal F1 values",
        "deployment_ready":False}
