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
    """Bounding box of the strongest connected hot region (fractions of the displayed full frame).
    A heuristic: Hazards&Robots has no pixel masks, so this is not validated."""
    if amap.max() <= 0:
        return None
    mask = (amap >= 0.7 * amap.max()).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    H, W = amap.shape
    return {"x0": x / W, "y0": y / H, "x1": (x + w) / W, "y1": (y + h) / H}


def render_frame(img, amap, heatmap_scale):
    """Render the image and anomaly map using the same full-frame geometry."""
    if amap.shape != (224, 224):
        amap = cv2.resize(amap, (224, 224))
    heat = (np.clip(amap / heatmap_scale, 0, 1) * 255).astype(np.uint8)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    frame = np.array(Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR))
    return png_b64(frame), png_b64(heat), amap
