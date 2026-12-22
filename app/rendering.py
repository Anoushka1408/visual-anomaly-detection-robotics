"""PNG encoding and heuristic regions for the dashboard response."""

import base64
import io

import cv2
import numpy as np
from PIL import Image


def png_b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def anomalous_region(amap):
    """Bound the largest connected region above 70% of the map maximum.

    Coordinates are fractions of the displayed frame. This heuristic has no
    robot pixel-mask validation and does not establish obstacle boundaries.
    """
    if amap.max() <= 0:
        return None
    mask = (amap >= 0.7 * amap.max()).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    height, width = amap.shape
    return {
        "x0": x / width,
        "y0": y / height,
        "x1": (x + w) / width,
        "y1": (y + h) / height,
    }


def render_frame(img, amap, heatmap_scale):
    """Encode a display frame and raw-score heatmap using a fixed shared scale."""
    if amap.shape != (224, 224):
        amap = cv2.resize(amap, (224, 224))
    heat = (np.clip(amap / heatmap_scale, 0, 1) * 255).astype(np.uint8)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    frame = np.array(Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR))
    return png_b64(frame), png_b64(heat), amap
