"""Fixed 256/512 PatchCore comparison: identical training images and memory budget.

Both variants refit with the same bounded per-image candidate sampling rule.
The original all-patch model is a separate reference, not a matched control.
"""
import argparse
import io
import json
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from experiments.artifacts import sha256, write_csv, write_json
from experiments.inference import PatchcorePredictor, make_loader
from experiments.scoring import score_cached
from experiments.transfer import transfer_metrics, compare_full_corridors


def patch_indices(patches, count, source_id):
    import torch
    if not 0 < count <= patches:
        raise ValueError("Invalid patch candidate count")
    generator = torch.Generator().manual_seed(int(source_id))
    return torch.randperm(patches, generator=generator)[:count]


def check_manifest(frame, root, training=False):
    required = {"scenario", "split", "source_frame_id", "frame_id", "path", "sha256", "label"}
    if not required.issubset(frame) or frame[list(required)].isna().any().any():
        raise ValueError("Missing manifest data")
    if frame.frame_id.duplicated().any() or frame.duplicated(["scenario", "split", "source_frame_id"]).any():
        raise ValueError("Duplicate input identity")
    if training and (len(frame) != 600 or set(frame.split) != {"train"} or (frame.label != 0).any()):
        raise ValueError("Require exactly the original 600 normal training images")
    if set(frame.scenario) != {"Corridors"}:
        raise ValueError("Only Corridors belongs in this comparison")
    import cv2
    for row in frame.itertuples():
        path = (root / row.path).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or sha256(path) != row.sha256:
            raise ValueError(f"Unverified image: {row.path}")
        pixels = cv2.imread(str(path))
        if pixels is None or pixels.shape != (512, 512, 3):
            raise ValueError("Require original 512px images")


def save_tensor(value, path):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def build_memory(base_checkpoint, train, root, output, size, budget, device, batch=4):
    """Resume hashed feature chunks; restart deterministic coreset selection if interrupted."""
    import torch
    from anomalib.models import Patchcore
    from anomalib.models.components.sampling import KCenterGreedy
    from lightning.pytorch import seed_everything
    seed_everything(0, workers=True)
    checkpoint = output / "model.ckpt"
    complete = output / "fit.json"
    if complete.exists():
        report = json.loads(complete.read_text())
        if sha256(checkpoint) != report["checkpoint_sha256"]:
            raise ValueError("Fitted checkpoint checksum differs")
        return checkpoint
    base = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
    model = Patchcore(pre_trained=False, post_processor=False, evaluator=False, visualizer=False,
                     pre_processor=Patchcore.configure_pre_processor(image_size=(size, size)))
    model.load_state_dict(base["state_dict"])
    model.to(device)
    model.model.train()
    model.model.feature_extractor.eval()  # never update pretrained batch-normalization statistics
    index_path = output / "features.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    chunks = []
    for start in range(0, len(train), batch):
        rows = train.iloc[start:start+batch]
        name = f"features_{start:04d}.pt"
        path = output / "_work" / name
        if name in index:
            if not path.exists() or sha256(path) != index[name]:
                raise ValueError("Feature cache checksum differs")
        else:
            loader = make_loader([root / p for p in rows.path], len(rows), 0)
            images = next(iter(loader)).image.to(device)
            with torch.inference_mode():
                prepared = model.pre_processor.transform(images)
                if tuple(prepared.shape[-2:]) != (size, size):
                    raise ValueError("Preprocessing resolution differs")
                embedding = model.model(prepared)
                model.model.embedding_store.clear()
                embedding = embedding.reshape(len(rows), -1, embedding.shape[-1])
                chosen = [embedding[i, patch_indices(embedding.shape[1], 256, row.source_frame_id).to(device)].cpu()
                          for i, row in enumerate(rows.itertuples())]
            save_tensor(torch.cat(chosen), path)
            index[name] = sha256(path)
            write_json(index_path, index)
        chunks.append(path)
        print(f"{size}px features: {min(start+batch,len(train))}/{len(train)} images", flush=True)
    del model, base
    if device == "cuda": torch.cuda.empty_cache()
    pool = torch.cat([torch.load(p, map_location="cpu", weights_only=True) for p in chunks]).to(device)
    if pool.shape != (len(train)*256, 1536) or not torch.isfinite(pool).all():
        raise ValueError("Unexpected candidate pool")
    seed_everything(0, workers=True)
    sampler = KCenterGreedy(pool, sampling_ratio=budget/len(pool))
    sampler.coreset_size = budget  # exact integer budget, not rounded floating-point ratio
    selected = sampler.select_coreset_idxs()
    memory = pool[selected].detach().cpu()
    if memory.shape != (budget, 1536) or len(set(selected)) != budget:
        raise ValueError("Memory budget or unique coreset selection differs")
    base = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
    base["state_dict"]["model.memory_bank"] = memory
    base["resolution_experiment"] = dict(image_size=size, memory_vectors=budget,
        candidates_per_image=256, seed=0, note="Inference must use matching explicit image_size")
    # Save actual preprocessing in Lightning hyperparameters for standalone loading too.
    base["hyper_parameters"]["pre_processor"] = Patchcore.configure_pre_processor(image_size=(size,size))
    base["hyper_parameters"]["coreset_sampling_ratio"] = budget / len(pool)
    save_tensor(base, checkpoint)
    write_json(complete, dict(checkpoint_sha256=sha256(checkpoint), image_size=size,
        training_images=len(train), candidate_vectors=len(pool), memory_vectors=budget,
        memory_bytes=memory.numel()*memory.element_size(), selection="anomalib k-center greedy on fixed sampled candidates"))
    return checkpoint


def benchmark(checkpoint, dest, val, output, size, device, batch):
    import torch
    accelerator = "gpu" if device == "cuda" else "cpu"
    predictor = PatchcorePredictor(checkpoint, output / "_work/benchmark", batch, 0,
                                  accelerator=accelerator, pre_trained=False, image_size=size)
    files = [dest / p for p in val.sort_values("source_frame_id").path.head(32)]
    predictor(files[:batch])
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    predictor(files)
    if device == "cuda": torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    result = dict(image_size=size, frames=len(files), batch=batch, seconds=elapsed,
        throughput_fps=len(files)/elapsed, amortized_ms_per_frame=elapsed*1000/len(files),
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        note="Same first 32 normal validation frames; warmed loader-inclusive throughput, not single-frame latency")
    del predictor
    if device == "cuda": torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if args.batch != 4: parser.error("This fixed protocol uses batch 4")
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; select a GPU runtime")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with zipfile.ZipFile(args.reference) as z:
        original = json.loads(z.read("scenario_transfer/run.json"))
        identity = json.loads(z.read("scenario_transfer/identity.json"))
        baseline = pd.read_csv(io.BytesIO(z.read("patchcore_full_corridors/scores.csv")))
    if sha256(args.checkpoint) != original["checkpoint_sha256"]:
        raise ValueError("Baseline checkpoint differs")
    if version("anomalib") != identity["anomalib"]:
        raise ValueError("Use the original anomalib version")
    if sha256(args.training / "manifest.csv") != identity["manifest_sha256"]:
        raise ValueError("Original training manifest differs")
    full = pd.read_csv(args.training / "manifest.csv")
    train = full[(full.scenario == "Corridors") & (full.split == "train")].sort_values("frame_id")
    check_manifest(train, args.training, training=True)
    evaluation = pd.read_csv(args.dest / "manifest.csv")
    compare_full_corridors(evaluation.assign(score=0.), baseline)
    check_manifest(evaluation, args.dest)
    keys = ["scenario", "split", "source_frame_id", "label", "sha256"]
    pd.testing.assert_frame_equal(evaluation[keys].sort_values(keys).reset_index(drop=True),
                                  baseline[keys].sort_values(keys).reset_index(drop=True))
    if set(train.sha256) & set(evaluation.sha256):
        raise ValueError("Training content overlaps evaluation")
    base = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    budget, width = base["state_dict"]["model.memory_bank"].shape
    if (budget, width) != (6144, 1536): raise ValueError("Unexpected original memory budget")
    del base
    protocol = dict(resolutions=[256,512], training_images=600, candidates_per_image=256,
        candidate_pool=153600, memory_vectors=budget, memory_width=width, seed=0,
        threshold="95th percentile of each model's 2040 normal-validation scores",
        comparison="Matched sampled-patch refits; original all-patch model is a separate reference",
        limitations="Exploratory hypothesis from exposed test images; no independent confirmation",
        input_hashes={"training":sha256(args.training/"manifest.csv"), "evaluation":sha256(args.dest/"manifest.csv"),
                      "checkpoint":sha256(args.checkpoint), "reference":sha256(args.reference)},
        versions={name:version(name) for name in ["torch","torchvision","anomalib","numpy","scikit-learn"]},
        device=args.device, batch=args.batch,
        code={name:sha256(Path(__file__).with_name(name)) for name in ["run_resolution.py","inference.py","scoring.py","transfer.py"]})
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Resolution protocol changed; use a fresh output directory")
    write_json(protocol_path, protocol)
    write_json(args.output / "run.json", dict(status="running"))
    checkpoints = {}
    for size in [256,512]:
        folder = args.output / str(size)
        checkpoints[size] = build_memory(args.checkpoint,train,args.training,folder,size,budget,args.device,args.batch)
    tables, runtimes = [], []
    for size in [256,512]:
        folder = args.output / str(size)
        runtime_path = folder / "runtime.json"
        if runtime_path.exists(): runtime = json.loads(runtime_path.read_text())
        else:
            runtime = benchmark(checkpoints[size],args.dest,evaluation[evaluation.split=="val"],folder,size,args.device,args.batch)
            write_json(runtime_path,runtime)
        runtimes.append(runtime)
    # Benchmark both before long test inference, to keep timing conditions comparable.
    for size in [256,512]:
        folder = args.output / str(size)
        values = score_cached(evaluation,args.dest,checkpoints[size],folder/"scores_cache.json",
            lambda:PatchcorePredictor(checkpoints[size],folder/"_work/inference",args.batch,0,
                accelerator="gpu" if args.device=="cuda" else "cpu",pre_trained=False,image_size=size),
            version("anomalib"),64)
        scored = evaluation.assign(score=evaluation.frame_id.map(values))
        write_csv(folder/"scores.csv",scored)
        tables.append(transfer_metrics(scored).assign(method=f"matched_patchcore_{size}px"))
        if args.device == "cuda": torch.cuda.empty_cache()
    tables.append(transfer_metrics(baseline).assign(method="original_patchcore_reference"))
    comparison = pd.concat(tables,ignore_index=True)
    write_csv(args.output/"comparison.csv",comparison)
    write_csv(args.output/"runtime.csv",pd.DataFrame(runtimes))
    left = pd.read_csv(args.output/"256/scores.csv")
    right = pd.read_csv(args.output/"512/scores.csv")
    _, per_class = compare_full_corridors(left,right)
    per_class["method"] = per_class.method.map({"patchcore_existing_600_train":"matched_patchcore_256px","autoencoder_full_budget":"matched_patchcore_512px"})
    write_csv(args.output/"per_class.csv",per_class)
    write_json(args.output/"run.json",dict(status="resolution_comparison_complete",protocol_sha256=sha256(protocol_path),
        scores_sha256={str(size):sha256(args.output/str(size)/"scores.csv") for size in [256,512]},
        checkpoint_sha256={str(size):sha256(checkpoints[size]) for size in [256,512]},
        runtime_gpu_names_match=len({row["gpu"] for row in runtimes}) == 1))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
