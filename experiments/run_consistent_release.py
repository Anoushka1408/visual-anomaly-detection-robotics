"""Matched public v3.1 study; normal-only fitting, fixed policies, retrospective test."""
import argparse
import gc
import json
import time
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.runtime import sha256, write_csv, write_json
from experiments.run_foundation import freeze

RECORD = "https://zenodo.org/records/7859211"
ARCHIVES = {"train": "training_set", "val": "validation_set", "test": "test_set"}


def plan(metadata):
    parts = []
    for split, name in ARCHIVES.items():
        frame = pd.read_csv(metadata / (name + "_frames_envs.csv"))
        if split == "val":
            frame = frame[frame.frame_id != 2777]  # Absent from the public v3.1 archive.
        if frame.frame_id.duplicated().any() or set(frame.env) != {0, 1, 2}:
            raise ValueError("Invalid official split metadata")
        if split == "test":
            labels = pd.read_csv(metadata / "test_frames_labels.csv")
            frame = frame.merge(labels, on="frame_id", how="outer", validate="one_to_one")
        else:
            frame["label"] = 0
        if frame.isna().any().any():
            raise ValueError("Unmatched labels and environments")
        groups = []
        for (env, label), group in frame.groupby(["env", "label"]):
            group = group.sort_values("frame_id")
            count = (200 if split == "train" else len(group) if split == "val"
                     else min(len(group), 400 if label == 0 else 100))
            if len(group) < count:
                raise ValueError("Insufficient training images")
            groups.append(group.iloc[np.linspace(0, len(group)-1, count).round().astype(int)])
        frame = pd.concat(groups).sort_values("frame_id").rename(columns={"frame_id": "source_frame_id"})
        frame["split"] = split
        frame["scenario"] = "Corridors"
        frame["path"] = [f"images/{split}/{i:06d}.jpg" for i in frame.source_frame_id]
        parts.append(frame)
    result = pd.concat(parts, ignore_index=True)
    result["frame_id"] = np.arange(len(result))
    return result


def remove_duplicates(frame):
    # Declared precedence is train, then val, then test. Never move a test image into training.
    if frame.loc[frame.split == "train", "sha256"].duplicated().any():
        raise ValueError("Duplicate training images; stop rather than silently change training budget")
    duplicate = frame.sha256.duplicated(keep="first")
    clean = frame[~duplicate].copy()
    if any((clean[(clean.split == "val") & (clean.env == env)]).shape[0] < 100 for env in [0,1,2]):
        raise ValueError("Too few distinct normal validation images")
    expected = set(map(tuple, frame.loc[frame.split == "test", ["env","label"]].to_numpy()))
    actual = set(map(tuple, clean.loc[clean.split == "test", ["env","label"]].to_numpy()))
    if actual != expected:
        raise ValueError("Duplicate screening removed a test class/environment group")
    return clean, frame[duplicate].copy()


def prepare(bundle, output):
    import cv2
    from remotezip import RemoteZip, RemoteFetcher
    from experiments.downloads import member_map
    class Fetcher(RemoteFetcher):
        def prepare_request(self, data_range=None):
            kwargs = super().prepare_request(data_range)
            if data_range:
                kwargs["params"] = {"requested_range": str(data_range)}
            return kwargs
    mapping = json.loads((bundle / "metadata/labels_mapping.txt").read_text())
    if mapping.get("normal") != 0:
        raise ValueError("Unexpected normal label mapping")
    selected = plan(bundle / "metadata")
    protocol = {
        "source": RECORD, "release": "3.1", "training": "200 normal frames per official environment; 600 total",
        "validation": "2801 available official normal validation images; metadata frame 2777 absent from archive",
        "test": "Evenly spaced IDs per environment/class; up to 400 normal and 100 each hazard",
        "duplicate_policy": "SHA256 unique across all selected images; precedence train, val, test; abort duplicate training",
        "models": ["PatchCore512 seed0", "DINOv2 seeds0,1,2"],
        "memory_vectors": 6144, "candidates_per_image": 256,
        "policies": ["normal validation 95th percentile", "normal validation 99th percentile"],
        "primary": "DINO val99 vs PatchCore val95: higher AUROC and recall with no higher FPR for all three seeds",
        "controls": "Both fixed percentiles reported for every model; no test-selected winner or tuning",
        "test_usage": "Evaluate only after all models and thresholds are frozen",
        "limitations": ["Retrospective: portions of this release were evaluated previously",
                       "No verified recording IDs; exact hashes cannot exclude near-duplicates",
                       "Stratified test subset; accuracy/F1 do not estimate natural deployment prevalence",
                       "No new temporal or independent-validation claim; no automatic deployment"],
        "inputs": {p.name: sha256(p) for p in (bundle / "metadata").iterdir() if p.is_file()},
        "implementation_sha256": sha256(Path(__file__)),
    }
    freeze(output / "data_protocol.json", protocol)
    write_csv(output / "requested.csv", selected)
    for split, name in ARCHIVES.items():
        rows = selected[selected.split == split]
        with RemoteZip(RECORD + "/files/" + name + ".zip?download=1", fetcher=Fetcher, timeout=90) as archive:
            members = member_map(archive)
            for i, row in enumerate(rows.itertuples(), 1):
                target = output / row.path
                info = archive.getinfo(members[row.source_frame_id])
                raw = target.read_bytes() if target.exists() else b""
                if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
                    for attempt in range(4):
                        try:
                            raw = archive.read(info.filename)
                            break
                        except Exception:
                            if attempt == 3: raise
                            time.sleep(2 ** attempt)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temp = target.with_suffix(".tmp")
                    temp.write_bytes(raw)
                    temp.replace(target)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape != (512,512,3):
                    raise ValueError("Invalid public image")
                if i % 50 == 0 or i == len(rows):
                    print(f"Verified {split} images {i}/{len(rows)}", flush=True)
    selected["sha256"] = [sha256(output / p) for p in selected.path]
    clean, excluded = remove_duplicates(selected)
    write_csv(output / "excluded_images.csv", excluded)
    write_csv(output / "manifest.csv", clean)
    write_csv(output / "split_counts.csv", clean.groupby(["split","env","label"]).size().rename("frames").reset_index())
    return clean


def fit_thresholds(validation):
    if set(validation.split) != {"val"} or (validation.label != 0).any():
        raise ValueError("Only normal validation scores may select thresholds")
    if not np.isfinite(validation.score).all() or len(validation) < 300:
        raise ValueError("Invalid normal calibration scores")
    return {f"val{q}": float(np.percentile(validation.score, q)) for q in [95,99]}


def metrics(test, threshold):
    y = test.label.to_numpy() != 0
    score = test.score.to_numpy()
    if not np.isfinite(score).all() or len(np.unique(y)) != 2:
        raise ValueError("Evaluation needs finite scores and both labels")
    p = score >= threshold
    tp, fp, fn, tn = [int(x.sum()) for x in [p & y, p & ~y, ~p & y, ~p & ~y]]
    recall, fpr = tp/(tp+fn), fp/(fp+tn)
    return dict(threshold=threshold,tp=tp,fp=fp,fn=fn,tn=tn,recall=recall,
                false_positive_rate=fpr,auroc=float(roc_auc_score(y,score)),
                balanced_accuracy=(recall+1-fpr)/2,f1=2*tp/(2*tp+fp+fn))


def run(bundle, output, frame, device):
    import torch
    from importlib.metadata import version
    from huggingface_hub import hf_hub_download
    from experiments.run_resolution import build_memory as build_patchcore
    from experiments.run_foundation import build_memory as build_dino, Extractor, patch_scores, REPO, REVISION
    from experiments.runtime import PatchcorePredictor
    from experiments.runtime import score_cached
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Select a GPU runtime")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    base = bundle / "models/patchcore512.ckpt"
    if sha256(base) != "5289490a11843b354f8bb04d9c6cf03a9a1f69e78d7e07c8e67e033784f90dc1":
        raise ValueError("Unexpected pretrained backbone container")
    protocol = dict(data_protocol_sha256=sha256(output/"data_protocol.json"),
        manifest_sha256=sha256(output/"manifest.csv"),base_sha256=sha256(base),device=device,
        versions={n:version(n) for n in ["torch","torchvision","timm","anomalib","numpy","Pillow"]},
        code={p.name:sha256(p) for p in Path(__file__).parent.glob("*.py")},
        backbone_note="Reuse frozen ImageNet features only; replace entire PatchCore memory with v3.1 training features",
        independent_validation=False,deployment_ready=False)
    freeze(output/"protocol.json",protocol)
    train, val, test = [frame[frame.split == s] for s in ["train","val","test"]]
    checkpoints, policies, extractor = {}, {}, None
    weights = Path(hf_hub_download(REPO,"model.safetensors",revision=REVISION))
    if sha256(weights) != "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081":
        raise ValueError("Foundation weights differ")
    keys = ["patchcore512"] + [f"dino_seed_{i}" for i in range(3)]
    def factory(key):
        nonlocal extractor
        if key == "patchcore512":
            return PatchcorePredictor(checkpoints[key],output/key/"_work/predict",batch=4,
                accelerator="gpu" if device=="cuda" else "cpu",pre_trained=False,image_size=512)
        if extractor is None:
            extractor = Extractor(weights,device)
        memory = torch.load(checkpoints[key],map_location=device,weights_only=True)
        def predict(files):
            scores = []
            for i in range(0,len(files),4):
                with torch.inference_mode():
                    values,_ = patch_scores(extractor(files[i:i+4]),memory)
                scores.extend(values.cpu().tolist())
            return scores
        return predict
    def score(key, subset, name):
        values = score_cached(subset,output,checkpoints[key],output/key/(name+"_cache.json"),
                              lambda:factory(key),sha256(output/"protocol.json"),32)
        scored = subset.assign(score=subset.frame_id.map(values))
        write_csv(output/key/(name+".csv"),scored)
        gc.collect()
        if device == "cuda": torch.cuda.empty_cache()
        return scored
    # No test predictions until all four memories and their validation thresholds are fixed.
    for key in keys:
        folder = output/key
        if key == "patchcore512":
            checkpoints[key] = build_patchcore(base,train,output,folder,512,6144,device,4)
        else:
            if extractor is None: extractor = Extractor(weights,device)
            memory = build_dino(extractor,train,output,folder,6144,int(key[-1]),4)
            del memory
            checkpoints[key] = folder/"memory.pt"
        policies[key] = fit_thresholds(score(key,val,"validation"))
    freeze(output/"frozen_policies.json",dict(thresholds=policies,
        checkpoints={k:sha256(p) for k,p in checkpoints.items()}))
    comparisons, classes, environments = [], [], []
    for key in keys:
        scored = score(key,test,"test")
        for rule, threshold in policies[key].items():
            comparisons.append(dict(model=key,rule=rule,**metrics(scored,threshold)))
            for label in sorted(scored.label.unique()):
                if label != 0:
                    group = scored[(scored.label==0)|(scored.label==label)]
                    classes.append(dict(model=key,rule=rule,label=int(label),**metrics(group,threshold)))
            for env, group in scored.groupby("env"):
                environments.append(dict(model=key,rule=rule,env=int(env),**metrics(group,threshold)))
        write_csv(output/"comparison.csv",pd.DataFrame(comparisons))
        write_csv(output/"per_class.csv",pd.DataFrame(classes))
        write_csv(output/"per_environment.csv",pd.DataFrame(environments))
    table = pd.DataFrame(comparisons)
    baseline = table[(table.model=="patchcore512") & (table.rule=="val95")].iloc[0]
    candidates = table[(table.model!="patchcore512") & (table.rule=="val99")]
    success = ((candidates.auroc>baseline.auroc)&(candidates.recall>baseline.recall)&
               (candidates.false_positive_rate<=baseline.false_positive_rate)).all()
    write_json(output/"run.json",dict(status="consistent_release_complete",primary_success=bool(success),
        protocol_sha256=sha256(output/"protocol.json"),independent_validation=False,deployment_ready=False))
    print(table.to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=parser.parse_args()
    frame=prepare(args.bundle,args.output)
    if not args.prepare_only: run(args.bundle,args.output,frame,args.device)


if __name__ == "__main__":
    main()
