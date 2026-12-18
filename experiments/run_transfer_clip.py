"""Matched original-scenario CLIP ViT-B/32 global-feature nearest-neighbour study."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from experiments.runtime import sha256, write_csv, write_json
from experiments.transfer import (
    cosine_scores,
    transfer_metrics,
    validate_transfer_manifest,
)


def load_encoder():
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai", device="cpu"
    )
    model.eval()
    digest = hashlib.sha256()
    for name, tensor in model.visual.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return model, preprocess, digest.hexdigest()


def encode_files(model, preprocess, files):
    import torch

    images = []
    for path in files:
        with Image.open(path) as image:
            images.append(preprocess(image.convert("RGB")))
    with torch.inference_mode():
        features = model.encode_image(torch.stack(images), normalize=True).cpu().numpy()
    if features.shape != (len(files), 512) or not np.isfinite(features).all():
        raise ValueError("Invalid CLIP encoder output")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/robot/original_512"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/_work/scenario_transfer_clip")
    )
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch must be positive")
    manifest = pd.read_csv(args.dest / "manifest.csv")
    validate_transfer_manifest(manifest, args.dest)
    args.output.mkdir(parents=True, exist_ok=True)
    model, preprocess, weights_hash = load_encoder()
    identity = {
        "manifest_sha256": sha256(args.dest / "manifest.csv"),
        "visual_weights_sha256": weights_hash,
        "model": "ViT-B-32-quickgelu",
        "pretrained": "openai",
        "open_clip": version("open_clip_torch"),
        "torch": version("torch"),
        "preprocess": str(preprocess),
        "implementation_sha256": sha256(Path(__file__)),
        "transfer_logic_sha256": sha256(Path(__file__).with_name("transfer.py")),
    }
    identity_path = args.output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("CLIP inputs changed; choose a new output directory")
    write_json(identity_path, identity)
    write_json(args.output / "run.json", {"status": "running"})
    cache_dir = args.output / "_work/features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_features = []
    # Fixed cache chunk size independent of requested inference batch size.
    for start in range(0, len(manifest), 64):
        rows = manifest.iloc[start : start + 64]
        cache = cache_dir / f"{start:06d}.npy"
        if cache.exists():
            features = np.load(cache, allow_pickle=False)
        else:
            files = [args.dest / p for p in rows.path]
            features = np.concatenate(
                [
                    encode_files(model, preprocess, files[i : i + args.batch])
                    for i in range(0, len(files), args.batch)
                ]
            )
            temporary = cache.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, features, allow_pickle=False)
            temporary.replace(cache)
        if features.shape != (len(rows), 512) or not np.isfinite(features).all():
            raise ValueError("Invalid cached features")
        all_features.append(features)
        print(f"CLIP: {start + len(rows)}/{len(manifest)} embeddings", flush=True)
    embeddings = np.concatenate(all_features)
    train = (manifest.split == "train").to_numpy()
    selected = manifest[~train].copy()
    selected["score"] = cosine_scores(embeddings[train], embeddings[~train])
    result = transfer_metrics(selected)
    write_csv(args.output / "scores.csv", selected)
    write_csv(args.output / "comparison.csv", result)
    write_json(
        args.output / "run.json",
        {
            "status": "complete",
            "identity_sha256": sha256(identity_path),
            "method": "CLIP ViT-B/32 global-feature cosine 1-NN",
            "memory_images": int(train.sum()),
            "scope": "Same sampled v1 source/target frames as WRN50; newly computed CLIP features, not v3 supplied features.",
            "threshold": "95th percentile of normal Corridors validation scores; fixed for target scenarios.",
        },
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
