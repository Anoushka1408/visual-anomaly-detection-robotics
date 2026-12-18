"""Shared experiment artifacts, lazy inference and resumable scoring."""

import hashlib
import json
from pathlib import Path
import numpy as np


# Artifacts


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


# Inference


def make_loader(files, batch_size, workers):
    from anomalib.data import PredictDataset
    from torch.utils.data import DataLoader

    if not files:
        raise ValueError("Cannot build an empty image loader")
    ds = PredictDataset(path=files[0])
    ds.image_filenames = list(files)
    return DataLoader(
        ds, batch_size=batch_size, num_workers=workers, collate_fn=ds.collate_fn
    )


class PatchcorePredictor:
    def __init__(
        self,
        checkpoint,
        work_dir,
        batch=8,
        workers=0,
        accelerator="auto",
        pre_trained=True,
        image_size=None,
    ):
        from anomalib.engine import Engine
        from anomalib.models import Patchcore

        preprocessing = (
            {}
            if image_size is None
            else {
                "pre_processor": Patchcore.configure_pre_processor(
                    image_size=(image_size, image_size)
                )
            }
        )
        self.model = Patchcore(
            pre_trained=pre_trained,
            **preprocessing,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        )
        self.engine = Engine(
            default_root_dir=str(work_dir),
            logger=False,
            enable_progress_bar=False,
            accelerator=accelerator,
            devices=1,
        )
        self.checkpoint = str(checkpoint)
        self.batch, self.workers = batch, workers
        self.first = True

    def __call__(self, files):
        predictions = self.engine.predict(
            model=self.model,
            dataloaders=make_loader(files, self.batch, self.workers),
            ckpt_path=self.checkpoint if self.first else None,
        )
        self.first = False
        scores = {}
        for batch in predictions:
            for path, score in zip(
                batch.image_path, batch.pred_score.reshape(-1).tolist()
            ):
                scores[str(Path(path).resolve())] = float(score)
        return [scores[str(Path(path).resolve())] for path in files]


# Scoring


def score_cached(
    manifest, dest, checkpoint, cache, predictor_factory, model_version, chunk_size=64
):
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    dest, cache = Path(dest), Path(cache)
    unique = manifest.drop_duplicates("frame_id").sort_values("frame_id")
    files = {int(r.frame_id): dest / r.path for r in unique.itertuples()}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} sequence images; first: {missing[0]}")
    identity = {
        "schema": 1,
        "checkpoint_sha256": sha256(checkpoint),
        "model_version": model_version,
        "images": {str(fid): sha256(path) for fid, path in files.items()},
    }
    saved = {"identity": identity, "scores": {}}
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved.get("identity") != identity:
            raise ValueError(
                "Score cache belongs to different inputs/model. Use a new output directory."
            )
    scores = {int(k): float(v) for k, v in saved["scores"].items()}
    if not set(scores).issubset(files) or not all(
        np.isfinite(v) for v in scores.values()
    ):
        raise ValueError("Invalid score cache")
    pending = [fid for fid in files if fid not in scores]
    if pending:
        predictor = predictor_factory()
        for start in range(0, len(pending), chunk_size):
            batch_ids = pending[start : start + chunk_size]
            values = np.asarray(
                predictor([files[fid] for fid in batch_ids]), dtype=float
            )
            if values.shape != (len(batch_ids),) or not np.isfinite(values).all():
                raise ValueError("Predictor returned missing or nonfinite scores")
            scores.update(zip(batch_ids, values.tolist()))
            write_json(cache, {"identity": identity, "scores": scores})
            print(f"Scored {len(scores)}/{len(files)} unique frames", flush=True)
    return scores
