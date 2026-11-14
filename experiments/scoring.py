"""Resumable scores; cache identity includes checkpoint, images and model version."""
import json
from pathlib import Path

import numpy as np

from experiments.artifacts import sha256, write_json


def score_cached(manifest, dest, checkpoint, cache, predictor_factory, model_version, chunk_size=64):
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    dest, cache = Path(dest), Path(cache)
    unique = manifest.drop_duplicates("frame_id").sort_values("frame_id")
    files = {int(r.frame_id): dest / r.path for r in unique.itertuples()}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} sequence images; first: {missing[0]}")
    identity = {"schema": 1, "checkpoint_sha256": sha256(checkpoint),
                "model_version": model_version,
                "images": {str(fid): sha256(path) for fid, path in files.items()}}
    saved = {"identity": identity, "scores": {}}
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved.get("identity") != identity:
            raise ValueError("Score cache belongs to different inputs/model. Use a new output directory.")
    scores = {int(k): float(v) for k, v in saved["scores"].items()}
    if not set(scores).issubset(files) or not all(np.isfinite(v) for v in scores.values()):
        raise ValueError("Invalid score cache")
    pending = [fid for fid in files if fid not in scores]
    if pending:
        predictor = predictor_factory()
        for start in range(0, len(pending), chunk_size):
            batch_ids = pending[start:start + chunk_size]
            values = np.asarray(predictor([files[fid] for fid in batch_ids]), dtype=float)
            if values.shape != (len(batch_ids),) or not np.isfinite(values).all():
                raise ValueError("Predictor returned missing or nonfinite scores")
            scores.update(zip(batch_ids, values.tolist()))
            write_json(cache, {"identity": identity, "scores": scores})
            print(f"Scored {len(scores)}/{len(files)} unique frames", flush=True)
    return scores
