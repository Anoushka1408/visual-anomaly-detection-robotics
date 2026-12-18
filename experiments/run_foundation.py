"""Frozen DINOv2 patch-memory comparison; adapted method, not AnomalyDINO reproduction."""

import argparse
import io
import json
import math
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.runtime import sha256, write_csv, write_json
from experiments.run_resolution import check_manifest, patch_indices, save_tensor
from experiments.runtime import score_cached
from experiments.transfer import compare_full_corridors, transfer_metrics

MODEL = "vit_small_patch14_dinov2.lvd142m"
REPO = "timm/" + MODEL
REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
SIZE = 518
MEMORY = 6144


def freeze(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("Run identity changed; use a fresh output directory")
    write_json(path, value)


def patch_scores(query, memory, fraction=0.01, chunk=1024):
    """Mean of worst 1% patch cosine distances; chunked exact nearest neighbours."""
    import torch

    if query.ndim != 3 or memory.ndim != 2 or query.shape[-1] != memory.shape[-1]:
        raise ValueError("Need B x patches x features and compatible memory")
    if min(query.shape) < 1 or len(memory) < 1 or not 0 < fraction <= 1 or chunk < 1:
        raise ValueError("Invalid patch scoring settings")
    for value in (query, memory):
        if not torch.isfinite(value).all() or (value.norm(dim=-1) == 0).any():
            raise ValueError("Nonfinite or zero feature vector")
    q = torch.nn.functional.normalize(query, dim=-1)
    m = torch.nn.functional.normalize(memory, dim=-1)
    flat = q.reshape(-1, q.shape[-1])
    distance = torch.cat(
        [(1 - part @ m.T).min(dim=1).values.clamp(0, 2) for part in flat.split(chunk)]
    )
    maps = distance.reshape(query.shape[:2])
    count = max(1, math.ceil(query.shape[1] * fraction))
    return maps.topk(count, dim=1).values.mean(1), maps


class Extractor:
    def __init__(self, weights, device):
        import torch
        import timm
        from safetensors.torch import load_file

        self.device = device
        self.model = timm.create_model(
            MODEL, pretrained=False, num_classes=0, img_size=SIZE
        )
        self.model.load_state_dict(load_file(str(weights)), strict=True)
        self.model.eval().to(device)
        config = timm.data.resolve_model_data_config(self.model)
        self.mean = torch.tensor(config["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(config["std"], device=device).view(1, 3, 1, 1)

    def __call__(self, files):
        import torch
        from PIL import Image

        pixels = []
        for path in files:
            with Image.open(path) as image:
                image = image.convert("RGB").resize(
                    (SIZE, SIZE), Image.Resampling.BICUBIC
                )
                pixels.append(np.asarray(image).copy())
        inputs = (
            torch.from_numpy(np.stack(pixels))
            .permute(0, 3, 1, 2)
            .to(self.device)
            .float()
            / 255
        )
        with torch.inference_mode():
            features = self.model.forward_features((inputs - self.mean) / self.std)
            features = features[:, self.model.num_prefix_tokens :, :]
        if features.shape[1:] != (1369, 384) or not torch.isfinite(features).all():
            raise ValueError("Unexpected DINOv2 patch features")
        return features


def build_memory(extractor, train, root, output, budget, seed, batch):
    import torch
    from anomalib.models.components.sampling import KCenterGreedy
    from lightning.pytorch import seed_everything

    checkpoint, receipt = output / "memory.pt", output / "fit.json"
    if receipt.exists():
        if sha256(checkpoint) != json.loads(receipt.read_text())["memory_sha256"]:
            raise ValueError("Fitted memory checksum differs")
        return torch.load(checkpoint, map_location=extractor.device, weights_only=True)
    index_path = output / "features.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    chunks = []
    for start in range(0, len(train), batch):
        rows = train.iloc[start : start + batch]
        path = output / "_work" / f"features_{start:04d}.pt"
        if path.name in index:
            if not path.exists() or sha256(path) != index[path.name]:
                raise ValueError("Feature cache checksum differs")
        else:
            features = extractor([root / p for p in rows.path])
            sampled = [
                features[
                    i,
                    patch_indices(1369, 256, row.source_frame_id).to(extractor.device),
                ]
                for i, row in enumerate(rows.itertuples())
            ]
            save_tensor(
                torch.nn.functional.normalize(torch.cat(sampled), dim=-1).cpu(), path
            )
            index[path.name] = sha256(path)
            write_json(index_path, index)
        chunks.append(path)
        print(
            f"Training features {min(start + batch, len(train))}/{len(train)}",
            flush=True,
        )
    pool = torch.cat(
        [torch.load(p, map_location="cpu", weights_only=True) for p in chunks]
    ).to(extractor.device)
    seed_everything(seed, workers=True)
    sampler = KCenterGreedy(pool, sampling_ratio=budget / len(pool))
    sampler.coreset_size = budget
    indices = sampler.select_coreset_idxs()
    if len(set(indices)) != budget:
        raise ValueError("Coreset size or uniqueness differs")
    memory = pool[indices].contiguous()
    save_tensor(memory.cpu(), checkpoint)
    write_json(
        receipt,
        {
            "training_images": len(train),
            "candidate_vectors": len(pool),
            "memory_vectors": len(memory),
            "memory_width": 384,
            "memory_bytes": memory.numel() * memory.element_size(),
            "memory_sha256": sha256(checkpoint),
        },
    )
    return memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("results/evidence.zip"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    import torch
    from huggingface_hub import hf_hub_download

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; choose GPU runtime or --device cpu")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    batch = 4
    full = pd.read_csv(args.training / "manifest.csv")
    train = full[(full.scenario == "Corridors") & (full.split == "train")].sort_values(
        "frame_id"
    )
    with zipfile.ZipFile(args.reference) as z:
        identity = json.loads(z.read("scenario_transfer/identity.json"))
        if sha256(args.training / "manifest.csv") != identity["manifest_sha256"]:
            raise ValueError("Training manifest differs from original 600-image study")
        baseline = pd.read_csv(
            io.BytesIO(z.read("patchcore_full_corridors/scores.csv"))
        )
        references = pd.read_csv(
            io.BytesIO(z.read("resolution_comparison/comparison.csv"))
        )
    check_manifest(train, args.training, training=True)
    evaluation = pd.read_csv(args.dest / "manifest.csv")
    if args.smoke:
        train = train.head(8)
        evaluation = evaluation[
            (evaluation.scenario == "Corridors") & (evaluation.split == "val")
        ].head(8)
        if len(evaluation) != 8 or (evaluation.label != 0).any():
            raise ValueError("Smoke requires eight normal validation images")
    else:
        compare_full_corridors(evaluation.assign(score=0.0), baseline)
        keys = ["scenario", "split", "source_frame_id", "label", "sha256"]
        pd.testing.assert_frame_equal(
            evaluation[keys].sort_values(keys).reset_index(drop=True),
            baseline[keys].sort_values(keys).reset_index(drop=True),
        )
    check_manifest(evaluation, args.dest)
    if set(train.sha256) & set(evaluation.sha256):
        raise ValueError("Training/evaluation image overlap")
    weights = Path(hf_hub_download(REPO, "model.safetensors", revision=REVISION))
    budget = 32 if args.smoke else MEMORY
    protocol = {
        "model": MODEL,
        "model_revision": REVISION,
        "weights_sha256": sha256(weights),
        "image_size": SIZE,
        "preprocessing": "RGB PIL bicubic square resize; model-config mean/std; no crop",
        "memory_vectors": budget,
        "candidate_patches_per_image": 256,
        "seed": args.seed,
        "score": "mean top 1 percent patch cosine nearest-memory distances; ceil count",
        "threshold": "95th percentile of normal-validation scores",
        "smoke": args.smoke,
        "device": args.device,
        "batch": batch,
        "input_hashes": {
            "training": sha256(args.training / "manifest.csv"),
            "evaluation": sha256(args.dest / "manifest.csv"),
            "reference": sha256(args.reference),
        },
        "code": {
            name: sha256(Path(__file__).parent / name)
            for name in [
                "run_foundation.py",
                "run_resolution.py",
                "runtime.py",
                "transfer.py",
                "runtime.py",
            ]
        },
        "versions": {
            name: version(name)
            for name in ["torch", "torchvision", "timm", "anomalib", "numpy", "Pillow"]
        },
        "scope": "Adapted foundation-feature memory; no paper reproduction or independent test claim",
    }
    freeze(args.output / "protocol.json", protocol)
    write_csv(args.output / "training_manifest.csv", train)
    write_csv(args.output / "evaluation_manifest.csv", evaluation)
    extractor = Extractor(weights, args.device)
    memory = build_memory(
        extractor, train, args.training, args.output, budget, args.seed, batch
    )

    def predict(files):
        scores = []
        for start in range(0, len(files), batch):
            with torch.inference_mode():
                values, _ = patch_scores(
                    extractor(files[start : start + batch]), memory
                )
            scores.extend(values.cpu().tolist())
        return scores

    runtime_path = args.output / "runtime.json"
    if not runtime_path.exists():
        files = [
            args.dest / p
            for p in evaluation[evaluation.split == "val"]
            .sort_values("source_frame_id")
            .path.head(32)
        ]
        predict(files[:batch])
        if args.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        predict(files)
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        write_json(
            runtime_path,
            {
                "frames": len(files),
                "batch": batch,
                "seconds": elapsed,
                "throughput_fps": len(files) / elapsed,
                "amortized_ms_per_frame": elapsed * 1000 / len(files),
                "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()
                if args.device == "cuda"
                else None,
                "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
                "scope": "Warmed loader-inclusive scoring; excludes heatmaps/API; not app latency",
            },
        )
    scores = score_cached(
        evaluation,
        args.dest,
        args.output / "memory.pt",
        args.output / "_work/scores.json",
        lambda: predict,
        sha256(args.output / "protocol.json"),
        64,
    )
    scored = evaluation.assign(score=evaluation.frame_id.map(scores))
    write_csv(args.output / "scores.csv", scored)
    if not args.smoke:
        own = transfer_metrics(scored).assign(method="dinov2_small_patch_memory")
        write_csv(
            args.output / "comparison.csv",
            pd.concat([references, own], ignore_index=True),
        )
        _, per_class = compare_full_corridors(baseline, scored)
        per_class.method = per_class.method.map(
            {
                "patchcore_existing_600_train": "original_patchcore_reference",
                "autoencoder_full_budget": "dinov2_small_patch_memory",
            }
        )
        write_csv(args.output / "per_class.csv", per_class)
        print(own.to_string(index=False), flush=True)
    write_json(
        args.output / "run.json",
        {
            "status": "smoke_complete" if args.smoke else "foundation_complete",
            "protocol_sha256": sha256(args.output / "protocol.json"),
            "scores_sha256": sha256(args.output / "scores.csv"),
            "memory_sha256": sha256(args.output / "memory.pt"),
            "independent_validation": False,
        },
    )
    print(
        "Complete: smoke is not a detection-accuracy result"
        if args.smoke
        else "Complete: retain all seeds, including failures",
        flush=True,
    )


if __name__ == "__main__":
    main()
