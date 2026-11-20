"""Pixel AUROC and exact region-weighted AUPRO under a global threshold."""
import cv2
import numpy as np
from sklearn.metrics import auc, roc_auc_score, roc_curve


def localization_metrics(masks, maps, fpr_limit=.3):
    masks, maps = np.asarray(masks), np.asarray(maps, dtype=float)
    if masks.ndim != 3 or masks.shape != maps.shape or not np.isfinite(maps).all():
        raise ValueError("Need aligned finite N,H,W masks and maps")
    if not np.isin(masks, [0,1]).all() or not 0 < fpr_limit <= 1:
        raise ValueError("Need binary masks and a valid FPR limit")
    if masks.min() == masks.max():
        raise ValueError("Pixel metrics need both normal and anomalous pixels")
    weights = np.ones(masks.shape, dtype=float)
    regions = 0
    for i, mask in enumerate(masks):
        count, components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        sizes = np.bincount(components.ravel())
        foreground = components > 0
        weights[i][foreground] = 1.0 / sizes[components[foreground]]
        regions += count - 1
    # Every foreground region has unit total weight, so TPR equals mean overlap.
    # Background weights are uniform, so FPR remains the global background rate.
    y, scores = masks.ravel(), maps.ravel()
    fpr, pro, _ = roc_curve(y, scores, sample_weight=weights.ravel(), drop_intermediate=False)
    keep = fpr < fpr_limit
    x = np.r_[fpr[keep], fpr_limit]
    z = np.r_[pro[keep], np.interp(fpr_limit, fpr, pro)]
    return {"pixel_auroc": float(roc_auc_score(y, scores)),
            "aupro": float(auc(x, z) / fpr_limit), "aupro_fpr_limit": fpr_limit,
            "regions": regions, "evaluated_pixels": int(masks.size)}
