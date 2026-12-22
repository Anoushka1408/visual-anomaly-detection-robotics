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
        self, checkpoint, work_dir, image_size=256, accelerator="auto", pre_trained=True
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
                image_size=(image_size, image_size)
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
