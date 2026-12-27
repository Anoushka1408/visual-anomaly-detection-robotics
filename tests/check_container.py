"""Real-model HTTP integration check, separate from the lightweight unit suite.

--prepare creates synthetic fixtures (no accuracy claim), or uses --checkpoint.
--verify checks a running non-mock API against direct detector predictions.
CI runs both phases without network access; weights and fixtures stay temporary.
"""

import argparse
import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np


def prepare(output, checkpoint, image_size=256):
    import torch
    from app.detectors import PatchcoreDetector
    from experiments.run_foundation import Extractor

    assert callable(Extractor)  # Comparison inference must also be packaged offline.

    torch.set_num_threads(2)
    torch.manual_seed(0)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    images = [rng.integers(30, 220, (256, 256, 3), dtype=np.uint8) for _ in range(2)]
    for i, image in enumerate(images):
        assert cv2.imwrite(str(output / f"frame{i}.png"), image)
    if checkpoint is None:
        from anomalib.data import PredictDataset
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
        from torch.utils.data import DataLoader

        model = Patchcore(
            pre_trained=False,
            coreset_sampling_ratio=0.01,
            post_processor=False,
            evaluator=False,
            visualizer=False,
            pre_processor=Patchcore.configure_pre_processor(
                image_size=(image_size, image_size)
            ),
        )
        dataset = PredictDataset(path=output / "frame0.png")
        dataset.image_filenames = [output / f"frame{i}.png" for i in range(2)]
        loader = DataLoader(
            dataset, batch_size=2, num_workers=0, collate_fn=dataset.collate_fn
        )
        engine = Engine(
            default_root_dir=str(output / "fit"),
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
        )
        engine.fit(model=model, train_dataloaders=loader)
        checkpoint = output / "model.ckpt"
        engine.trainer.save_checkpoint(str(checkpoint))
    checkpoint = checkpoint.resolve()
    detector = PatchcoreDetector(
        checkpoint,
        output / "direct",
        image_size=image_size,
        accelerator="cpu",
        pre_trained=False,
    )
    score, amap = detector.run(images[0])
    assert np.isfinite(score) and np.isfinite(amap).all()
    np.save(output / "anomaly_map.npy", amap)
    # Verify a second call uses the restored model consistently.
    repeated, _ = detector.run(images[0])
    np.testing.assert_allclose(repeated, score, rtol=1e-5, atol=1e-4)
    video = output / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (256, 256))
    if not writer.isOpened():
        raise RuntimeError("MJPEG fixture encoder unavailable")
    for image in images:
        writer.write(image)
    writer.release()
    capture = cv2.VideoCapture(str(video))
    clip_scores = []
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            clip_scores.append(detector.run(image)[0])
    finally:
        capture.release()
    assert len(clip_scores) == 2
    reference = {
        "scope": "Software integration only; synthetic inputs are not accuracy evidence",
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "score": score,
        "map_shape": list(amap.shape),
        "clip_scores": clip_scores,
    }
    (output / "config.json").write_text(
        json.dumps(
            {
                "name": "Synthetic integration fixture",
                "image_size": image_size,
                "checkpoint_sha256": reference["checkpoint_sha256"],
                "ckpt": str(checkpoint),
                "caution": 56,
                "halt": 80,
                "quality": {
                    "brightness_min": 30,
                    "brightness_max": 220,
                    "dark_fraction_max": 0.05,
                },
                "note": "Synthetic software test; no accuracy claim",
            },
            indent=2,
        )
    )
    (output / "reference.json").write_text(json.dumps(reference, indent=2))
    print("Prepared direct-model reference", flush=True)


def upload(url, path, fields=None):
    boundary = "integration-check-boundary"
    body = bytearray()
    for key, value in (fields or {}).items():
        body.extend(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
        )
    body.extend(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
    )
    body.extend(path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def verify(output, url):
    reference = json.loads((output / "reference.json").read_text())
    deadline = time.monotonic() + 180
    while True:
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as response:
                health = json.load(response)
            break
        except (urllib.error.URLError, TimeoutError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(2)
    assert health["mock"] is False and health["detector"] == "patchcore", health
    result = upload(url + "/predict", output / "frame0.png")
    assert result["detector"] == "patchcore"
    np.testing.assert_allclose(
        result["score"], reference["score"], rtol=1e-4, atol=0.002
    )
    heatmap = cv2.imdecode(
        np.frombuffer(base64.b64decode(result["heatmap_png"]), np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    expected_map = cv2.resize(np.load(output / "anomaly_map.npy"), (224, 224))
    expected_heatmap = (
        np.clip(expected_map / health["heatmap_scale"], 0, 1) * 255
    ).astype(np.uint8)
    np.testing.assert_allclose(heatmap, expected_heatmap, rtol=0, atol=1)
    clip = upload(
        url + "/predict/clip", output / "clip.avi", {"frame_step": 1, "max_frames": 2}
    )
    assert clip["sampled_frames"] == 2 and clip["detector"] == "patchcore"
    np.testing.assert_allclose(
        [frame["score"] for frame in clip["frames"]],
        reference["clip_scores"],
        rtol=1e-4,
        atol=0.002,
    )
    assert [frame["source_frame_index"] for frame in clip["frames"]] == [0, 1]
    receipt = {
        **reference,
        "status": "passed",
        "mock": False,
        "checks": [
            "checkpoint restore",
            "repeat inference",
            "image HTTP score parity",
            "rendered heatmap parity",
            "decoded clip HTTP score parity",
        ],
    }
    (output / "verification.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.output, args.checkpoint, args.image_size)
    else:
        verify(args.output, args.url.rstrip("/"))


if __name__ == "__main__":
    main()
