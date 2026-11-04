"""
Model-free camera-health check for the robot perception API.

PatchCore's anomaly score cannot tell a degraded camera from a real hazard (both
push the score up), so we check the image itself: is it sharp enough, bright
enough, and free of large black regions? Thresholds are calibrated on CLEAN
validation images by scripts/make_thresholds.py and stored in app/config.json.
"""
import cv2
import numpy as np


def quality_metrics(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return {
        "sharpness": float(cv2.Laplacian(small, cv2.CV_64F).var()),
        "brightness": float(small.mean()),
        "dark_fraction": float((small < 10).mean()),
    }


def quality_flags(m, q):
    flags = []
    if m["sharpness"] < q["sharpness_min"]:
        flags.append("blurred")
    if m["brightness"] < q["brightness_min"]:
        flags.append("too dark")
    if m["brightness"] > q["brightness_max"]:
        flags.append("too bright")
    if m["dark_fraction"] > q["dark_fraction_max"]:
        flags.append("blocked or dark region")
    return flags
