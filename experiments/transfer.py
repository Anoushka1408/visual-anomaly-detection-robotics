"""Shared transfer validation and scoring, independent of model runners."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

from experiments.artifacts import sha256


def validate_transfer_manifest(manifest, dest):
    required = {"frame_id","scenario","split","source_frame_id","label","path","sha256"}
    if not required.issubset(manifest) or manifest.empty or manifest[list(required)].isna().any().any():
        raise ValueError("Missing transfer manifest data")
    if manifest.frame_id.duplicated().any() or manifest.duplicated(["scenario","split","source_frame_id"]).any():
        raise ValueError("Duplicate transfer identity")
    if set(manifest.split) != {"train","val","test"}:
        raise ValueError("Require train, val and test splits")
    source = manifest[manifest.split != "test"]
    if set(source.scenario) != {"Corridors"} or (source.label != 0).any():
        raise ValueError("Only normal Corridors images may fit memory or thresholds")
    if set(manifest[manifest.split=="test"].scenario) != {"Corridors","Factory","Tunnel"}:
        raise ValueError("Need all three original scenarios")
    for _, rows in manifest[manifest.split=="test"].groupby("scenario"):
        if set((rows.label != 0).astype(int)) != {0,1}:
            raise ValueError("Each target needs normal and anomalous frames")
    if (manifest.groupby("sha256").split.nunique()>1).any():
        raise ValueError("Identical image content spans experimental splits")
    for row in manifest.itertuples():
        path = (dest / row.path).resolve()
        if not path.is_relative_to(dest.resolve()) or not path.is_file() or sha256(path)!=row.sha256:
            raise ValueError(f"Unverified or out-of-root image: {row.path}")


def transfer_metrics(manifest):
    val = manifest[manifest.split == "val"]
    if val.empty or (val.label != 0).any() or set(val.scenario) != {"Corridors"}:
        raise ValueError("Threshold requires normal Corridors validation data")
    if not np.isfinite(manifest.score).all():
        raise ValueError("Nonfinite transfer scores")
    threshold = float(np.percentile(val.score,95))
    rows=[]
    for scenario, group in manifest[manifest.split=="test"].groupby("scenario"):
        y = (group.label != 0).to_numpy()
        flags = group.score.to_numpy() >= threshold
        rows.append(dict(scenario=scenario,threshold=threshold,frames=len(group),
            auroc=float(roc_auc_score(y,group.score)),accuracy=float(accuracy_score(y,flags)),
            recall=float(recall_score(y,flags)),false_positive_rate=float(flags[~y].mean())))
    result = pd.DataFrame(rows)
    baseline = float(result.loc[result.scenario=="Corridors","auroc"].iloc[0])
    result["auroc_change_vs_corridors"] = result.auroc-baseline
    return result


def cosine_scores(memory, features):
    memory, features = np.asarray(memory), np.asarray(features)
    if memory.ndim != 2 or features.ndim != 2 or memory.shape[1] != features.shape[1] or not len(memory):
        raise ValueError("Need compatible nonempty feature memory")
    for values in (memory,features):
        if not np.isfinite(values).all() or (np.linalg.norm(values,axis=1)==0).any():
            raise ValueError("Invalid embedding vectors")
    memory = memory / np.linalg.norm(memory,axis=1,keepdims=True)
    features = features / np.linalg.norm(features,axis=1,keepdims=True)
    return np.maximum(0, 1 - (features @ memory.T).max(axis=1))
