"""Model adapters; importing this module does not load PyTorch or a checkpoint."""

import tempfile
from pathlib import Path

import cv2
import numpy as np


class MockDetector:
    """Fake model for testing the API and dashboard. Scores are NOT meaningful."""

    name = "mock"

    def __init__(self, caution):
        self.caution = caution

    def run(self, img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        small = cv2.resize(gray, (224, 224))
        local = np.abs(small - cv2.GaussianBlur(small, (0, 0), 12))
        amap = cv2.GaussianBlur(local, (0, 0), 6)
        score = self.caution * (0.5 + 1.6 * min(1.0, float(small.std()) / 80.0))
        amap = amap / (amap.max() + 1e-6) * score
        return float(score), amap


class PatchcoreDetector:
    """Load a checkpoint on first inference and return raw scores and anomaly maps."""

    name = "patchcore"

    def __init__(
        self,
        checkpoint,
        work_dir,
        image_size=256,
        accelerator="auto",
        pre_trained=True,
        crop_size=None,
    ):
        if image_size not in (256, 512):
            raise ValueError("Supported image sizes are 256 and 512")
        if accelerator not in ("auto", "cpu", "gpu"):
            raise ValueError("Unsupported accelerator")
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"PatchCore checkpoint not found: {checkpoint}")
        from anomalib.engine import Engine
        from anomalib.models import Patchcore

        self.model = Patchcore(
            pre_trained=pre_trained,
            post_processor=False,
            evaluator=False,
            visualizer=False,
            pre_processor=Patchcore.configure_pre_processor(
                image_size=(image_size, image_size),
                center_crop_size=(crop_size, crop_size) if crop_size else None,
            ),
        )
        self.engine = Engine(
            default_root_dir=str(work_dir),
            accelerator=accelerator,
            devices=1,
            logger=False,
            enable_progress_bar=False,
        )
        self.ckpt = str(checkpoint)
        self.first = True

    def run(self, img_bgr):
        from anomalib.data import PredictDataset
        from torch.utils.data import DataLoader

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            cv2.imwrite(str(path), img_bgr)
            dataset = PredictDataset(path=path)
            loader = DataLoader(
                dataset, batch_size=1, num_workers=0, collate_fn=dataset.collate_fn
            )
            predictions = self.engine.predict(
                model=self.model,
                dataloaders=loader,
                ckpt_path=self.ckpt if self.first else None,
            )
        self.first = False
        batch = predictions[0]
        score = float(batch.pred_score.reshape(-1)[0])
        if batch.anomaly_map is None:
            raise RuntimeError("model returned no anomaly map")
        amap = np.asarray(batch.anomaly_map.detach().cpu()).squeeze().astype(np.float32)
        return score, amap


class DinoDetector:
    name = "dinov2-memory"

    def __init__(self, checkpoint, weights):
        import torch
        from experiments.run_foundation import Extractor

        self.extractor = Extractor(weights, "cpu")
        self.memory = torch.load(checkpoint, map_location="cpu", weights_only=True)

    def run(self, img_bgr):
        from experiments.run_foundation import patch_scores

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            cv2.imwrite(str(path), img_bgr)
            scores, maps = patch_scores(self.extractor([path]), self.memory)
        return float(scores[0]), maps[0].reshape(37, 37).cpu().numpy()


class ModelCatalog:
    """One cached comparison model; callers serialize access with the inference lock."""

    def __init__(self, profiles, root, mock=False):
        self.profiles = {p["id"]: p for p in profiles}
        if len(self.profiles) != len(profiles):
            raise ValueError("Duplicate model profile IDs")
        self.root, self.mock = Path(root), mock
        self.active_id, self.active = None, None

    def path(self, value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.root / path

    def available(self, profile):
        return self.mock or all(
            self.path(profile[k]).is_file() for k in ("ckpt", "weights") if k in profile
        )

    def public_profiles(self):
        return [
            dict(
                id=p["id"],
                name=p["name"],
                dataset=p["dataset"],
                kind=p["kind"],
                threshold=p["threshold"],
                image_size=p["image_size"],
                crop_size=p["crop_size"],
                examples=p.get("examples", []),
                note=p["note"],
                available=self.available(p),
                mock=self.mock,
            )
            for p in self.profiles.values()
        ]

    def get(self, model_id):
        import hashlib
        import math

        profile = self.profiles[model_id]
        if not self.available(profile):
            raise FileNotFoundError("Required weights are not installed for this model")
        if self.active_id != model_id:
            if not math.isfinite(profile["threshold"]) or profile["threshold"] <= 0:
                raise ValueError("Invalid calibrated threshold")
            if not self.mock:
                for field, checksum in (
                    ("ckpt", "checkpoint_sha256"),
                    ("weights", "weights_sha256"),
                ):
                    if field in profile:
                        with self.path(profile[field]).open("rb") as source:
                            actual = hashlib.file_digest(source, "sha256").hexdigest()
                        if actual != profile[checksum]:
                            raise ValueError(
                                "Model weights differ from the calibrated profile"
                            )
            self.active, self.active_id = None, None
            if self.mock:
                model = MockDetector(profile["threshold"])
            elif profile["kind"] == "patchcore":
                model = PatchcoreDetector(
                    self.path(profile["ckpt"]),
                    self.root / "app/_work" / model_id,
                    image_size=profile["image_size"],
                    crop_size=profile["crop_size"],
                    accelerator="cpu",
                    pre_trained=False,
                )
            elif profile["kind"] == "dinov2":
                model = DinoDetector(
                    self.path(profile["ckpt"]), self.path(profile["weights"])
                )
            else:
                raise ValueError("Unsupported model kind")
            self.active, self.active_id = model, model_id
        return profile, self.active
