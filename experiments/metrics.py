"""Event-level and pixel-level evaluation metrics."""

import numpy as np
from app.decisions import StreamFSM
import cv2
from sklearn.metrics import auc, roc_auc_score, roc_curve


# Metrics


def simulate(windows, t1, t2, kc, kh, m):
    onsets = c_hits = h_hits = dropouts = 0
    c_del, h_del = [], []
    normal = n_halt = n_caut = false_eps = 0
    for w in windows:
        fsm = StreamFSM(t1, t2, kc, kh, m)
        haz = w["label"].to_numpy() != 0
        states = fsm.run(w["score"].to_numpy())
        prev = "NORMAL"
        for i, st in enumerate(states):
            if not haz[i]:
                normal += 1
                n_halt += st == "HALT"
                n_caut += st == "CAUTION"
                false_eps += st == "HALT" and prev != "HALT"
            prev = st
        j = int(w["onset_t"].iloc[0])
        if j >= 0:
            onsets += 1
            end = j
            while end < len(haz) and haz[end]:
                end += 1
            run = states[j:end]
            dropouts += sum(
                1
                for k in range(1, len(run))
                if run[k - 1] == "HALT" and run[k] != "HALT"
            )
            fc = next((k for k, st in enumerate(run) if st != "NORMAL"), None)
            fh = next((k for k, st in enumerate(run) if st == "HALT"), None)
            if fc is not None:
                c_hits += 1
                c_del.append(fc)
            if fh is not None:
                h_hits += 1
                h_del.append(fh)
    return {
        "caution_detect": c_hits / max(onsets, 1),
        "halt_detect": h_hits / max(onsets, 1),
        "median_caution_delay": float(np.median(c_del)) if c_del else np.nan,
        "median_halt_delay": float(np.median(h_del)) if h_del else np.nan,
        "halt_dropouts_per_onset": dropouts / max(onsets, 1),
        "false_halt_per_1000": 1000 * false_eps / max(normal, 1),
        "normal_in_halt_%": 100 * n_halt / max(normal, 1),
        "normal_in_caution_%": 100 * n_caut / max(normal, 1),
        "onsets": onsets,
        "normal_frames": normal,
        "false_halt_episodes": int(false_eps),
    }


# Localization


def localization_metrics(masks, maps, fpr_limit=0.3):
    masks, maps = np.asarray(masks), np.asarray(maps, dtype=float)
    if masks.ndim != 3 or masks.shape != maps.shape or not np.isfinite(maps).all():
        raise ValueError("Need aligned finite N,H,W masks and maps")
    if not np.isin(masks, [0, 1]).all() or not 0 < fpr_limit <= 1:
        raise ValueError("Need binary masks and a valid FPR limit")
    if masks.min() == masks.max():
        raise ValueError("Pixel metrics need both normal and anomalous pixels")
    weights = np.ones(masks.shape, dtype=float)
    regions = 0
    for i, mask in enumerate(masks):
        count, components = cv2.connectedComponents(
            mask.astype(np.uint8), connectivity=8
        )
        sizes = np.bincount(components.ravel())
        foreground = components > 0
        weights[i][foreground] = 1.0 / sizes[components[foreground]]
        regions += count - 1
    # Every foreground region has unit total weight, so TPR equals mean overlap.
    # Background weights are uniform, so FPR remains the global background rate.
    y, scores = masks.ravel(), maps.ravel()
    fpr, pro, _ = roc_curve(
        y, scores, sample_weight=weights.ravel(), drop_intermediate=False
    )
    keep = fpr < fpr_limit
    x = np.r_[fpr[keep], fpr_limit]
    z = np.r_[pro[keep], np.interp(fpr_limit, fpr, pro)]
    return {
        "pixel_auroc": float(roc_auc_score(y, scores)),
        "aupro": float(auc(x, z) / fpr_limit),
        "aupro_fpr_limit": fpr_limit,
        "regions": regions,
        "evaluated_pixels": int(masks.size),
    }


def normal_threshold(scores, percentile=95):
    """Set a fixed operating point using normal validation scores only."""
    values = np.asarray(scores, dtype=float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or not 0 < percentile < 100
    ):
        raise ValueError(
            "Need finite normal-validation scores and percentile between 0 and 100"
        )
    return float(np.percentile(values, percentile))


def binary_metrics(labels, scores, threshold):
    from sklearn.metrics import average_precision_score, matthews_corrcoef

    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    if (
        y.ndim != 1
        or y.shape != s.shape
        or set(np.unique(y)) != {0, 1}
        or not np.isfinite(s).all()
        or not np.isfinite(threshold)
    ):
        raise ValueError(
            "Need aligned finite scores, both binary classes and a finite threshold"
        )
    y = y.astype(bool)
    p = s >= threshold
    tp, fp, fn, tn = [int(x.sum()) for x in [p & y, p & ~y, ~p & y, ~p & ~y]]
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=recall,
        miss_rate=1 - recall,
        specificity=specificity,
        false_positive_rate=1 - specificity,
        accuracy=(tp + tn) / len(y),
        balanced_accuracy=(recall + specificity) / 2,
        f1=2 * tp / (2 * tp + fp + fn),
        mcc=float(matthews_corrcoef(y, p)),
        auroc=float(roc_auc_score(y, s)),
        average_precision=float(average_precision_score(y, s)),
    )


def alarm_budget_metrics(labels, scores, budgets=(0.01, 0.05, 0.10)):
    """Retrospective ROC envelope; never a deployable threshold calibration."""
    y = np.asarray(labels)
    values = np.asarray(scores, dtype=float)
    if (
        y.ndim != 1
        or y.shape != values.shape
        or set(np.unique(y)) != {0, 1}
        or not np.isfinite(values).all()
    ):
        raise ValueError("Need aligned finite scores and both binary labels")
    if not budgets or any(not 0 < b < 1 for b in budgets):
        raise ValueError("Invalid false-alarm ceilings")
    fpr, tpr, _ = roc_curve(y, values, drop_intermediate=False)
    positive = int((y == 1).sum())
    negative = int((y == 0).sum())
    points = []
    for budget in budgets:
        eligible = np.flatnonzero(fpr <= budget)
        index = eligible[np.argmax(tpr[eligible])]
        points.append(
            dict(
                false_alarm_ceiling=float(budget),
                actual_false_positive_rate=float(fpr[index]),
                recall=float(tpr[index]),
                tp=int(round(tpr[index] * positive)),
                fp=int(round(fpr[index] * negative)),
            )
        )
    return dict(
        points=points,
        standardized_partial_auroc05=float(roc_auc_score(y, values, max_fpr=0.05)),
    )


def paired_block_intervals(
    frame_ids,
    labels,
    baseline,
    candidate,
    thresholds,
    block_size=150,
    replicates=2000,
    seed=20261219,
):
    """Paired ordered-block resampling, conditional on fixed models and thresholds.

    Blocks are released frame-ID ranges, not verified independent recordings.
    These intervals measure resampling sensitivity, not future deployment coverage.
    """
    ids = np.asarray(frame_ids)
    y = np.asarray(labels)
    values = [np.asarray(baseline, dtype=float), np.asarray(candidate, dtype=float)]
    if (
        ids.ndim != 1
        or y.shape != ids.shape
        or any(v.shape != ids.shape for v in values)
        or set(np.unique(y)) != {0, 1}
        or len(thresholds) != 2
        or not np.isfinite(ids).all()
        or not np.equal(ids, np.floor(ids)).all()
        or any(not np.isfinite(v).all() for v in values)
        or not np.isfinite(thresholds).all()
    ):
        raise ValueError(
            "Need matching frame IDs, binary labels, finite scores and thresholds"
        )
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size < 1
        or isinstance(replicates, bool)
        or not isinstance(replicates, int)
        or replicates < 2
    ):
        raise ValueError("Invalid block size or replicate count")
    order = np.argsort(ids)
    ids, y = ids[order], y[order].astype(bool)
    values = [v[order] for v in values]
    if not np.all(np.diff(ids) == 1):
        raise ValueError("Require unique consecutive released frame IDs")
    blocks = np.arange(len(ids)) // block_size
    count = int(blocks.max()) + 1
    if count < 2:
        raise ValueError("Need at least two blocks")
    draws = np.random.default_rng(seed).multinomial(
        count, np.full(count, 1 / count), size=replicates
    )
    positives = draws @ np.bincount(blocks, weights=y, minlength=count)
    negatives = draws @ np.bincount(blocks, weights=~y, minlength=count)
    valid = (positives > 0) & (negatives > 0)
    draws, positives, negatives = draws[valid], positives[valid], negatives[valid]
    if not len(draws):
        raise ValueError("No resample contains both classes")
    summaries, samples = [], []
    for scores, threshold in zip(values, thresholds):
        flags = scores >= threshold
        tp = draws @ np.bincount(blocks, weights=y & flags, minlength=count)
        fp = draws @ np.bincount(blocks, weights=~y & flags, minlength=count)
        metrics = {
            "recall": tp / positives,
            "false_positive_rate": fp / negatives,
            "f1": 2 * tp / (positives + tp + fp),
        }
        ranked = np.argsort(scores, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(scores[ranked])) + 1]
        auc_values = []
        for start in range(0, len(draws), 32):
            weights = draws[start : start + 32, blocks][:, ranked]
            pos = np.add.reduceat(weights * y[ranked], starts, axis=1)
            neg = np.add.reduceat(weights * ~y[ranked], starts, axis=1)
            numerator = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(axis=1)
            auc_values.extend(numerator / (pos.sum(axis=1) * neg.sum(axis=1)))
        metrics["auroc"] = np.asarray(auc_values)
        observed = binary_metrics(y.astype(int), scores, threshold)
        summaries.append({key: observed[key] for key in metrics})
        samples.append(metrics)
    rows = []
    for metric in samples[0]:
        delta = samples[1][metric] - samples[0][metric]
        rows.append(
            dict(
                metric=metric,
                baseline=summaries[0][metric],
                candidate=summaries[1][metric],
                difference=summaries[1][metric] - summaries[0][metric],
                lower=float(np.quantile(delta, 0.025)),
                upper=float(np.quantile(delta, 0.975)),
            )
        )
    return dict(
        block_size=block_size,
        blocks=count,
        requested_replicates=replicates,
        valid_replicates=len(draws),
        seed=seed,
        rows=rows,
        scope="Paired ordered-frame block resampling; not independent-recording confidence intervals or training-seed uncertainty",
    )
