"""Model-free camera-health check for the robot perception API."""

import cv2


def quality_metrics(img_bgr):
    """Measure brightness, dark coverage and sharpness on a fixed-size BGR image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    lap = float(cv2.Laplacian(small, cv2.CV_64F).var())
    lap_reblurred = float(
        cv2.Laplacian(cv2.GaussianBlur(small, (0, 0), 2.0), cv2.CV_64F).var()
    )
    return {
        "sharpness": lap,
        "blur_ratio": lap_reblurred / (lap + 1e-3),
        "brightness": float(small.mean()),
        "dark_fraction": float((small < 10).mean()),
    }


def quality_flags(metrics, limits):
    """Compare measurements with configured limits; flags are appearance warnings."""
    flags = []
    blurred = False
    if "blur_ratio_max" in limits:
        blurred = metrics["blur_ratio"] > limits["blur_ratio_max"]
    elif "sharpness_min" in limits:  # older config
        blurred = metrics["sharpness"] < limits["sharpness_min"]
    if blurred:
        flags.append("blurred")
    if metrics["brightness"] < limits["brightness_min"]:
        flags.append("too dark")
    if metrics["brightness"] > limits["brightness_max"]:
        flags.append("too bright")
    if metrics["dark_fraction"] > limits["dark_fraction_max"]:
        flags.append("blocked or dark region")
    return flags


def calibrate_quality(normal_validation_metrics):
    """Fixed marginal quantiles; caller must supply normal validation images only.

    This is an exploratory camera-warning policy, not validated corruption recall.
    Never choose these quantiles using test labels or reported test performance.
    """
    import numpy as np

    values = np.asarray(
        [[m["brightness"], m["dark_fraction"]] for m in normal_validation_metrics],
        dtype=float,
    )
    if (
        values.ndim != 2
        or values.shape[0] < 2
        or values.shape[1] != 2
        or not np.isfinite(values).all()
    ):
        raise ValueError("Require finite normal-validation quality measurements")
    if (
        (values[:, 0] < 0)
        | (values[:, 0] > 255)
        | (values[:, 1] < 0)
        | (values[:, 1] > 1)
    ).any():
        raise ValueError("Quality measurements outside valid image ranges")
    return {
        "brightness_min": float(np.quantile(values[:, 0], 0.005)),
        "brightness_max": float(np.quantile(values[:, 0], 0.995)),
        "dark_fraction_max": float(np.quantile(values[:, 1], 0.995)),
    }
