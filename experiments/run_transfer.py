"""Corridors-only PatchCore memory evaluated on original-release target scenarios."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

from experiments.artifacts import sha256, write_csv, write_json
from experiments.inference import PatchcorePredictor, make_loader
from experiments.scoring import score_cached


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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest",type=Path,default=Path("data/hazards_original_subset"))
    parser.add_argument("--output",type=Path,default=Path("results/scenario_transfer"))
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--coreset",type=float,default=.01)
    args=parser.parse_args()
    if args.batch<1 or not 0<args.coreset<=1:
        parser.error("Invalid batch or coreset ratio")
    manifest=pd.read_csv(args.dest/"manifest.csv")
    validate_transfer_manifest(manifest,args.dest)
    args.output.mkdir(parents=True,exist_ok=True)
    identity={"manifest_sha256":sha256(args.dest/"manifest.csv"),"seed":0,
        "coreset":args.coreset,"anomalib":version("anomalib"),"torch":version("torch"),
        "implementation_sha256":sha256(Path(__file__))}
    identity_path=args.output/"identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
        raise ValueError("Transfer experiment inputs changed; choose a new output directory")
    write_json(identity_path,identity)
    write_json(args.output/"run.json",{"status":"running","method":"patchcore_wrn50"})
    checkpoint=args.output/"_work/model.ckpt"
    if not checkpoint.exists():
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
        from lightning.pytorch import seed_everything
        seed_everything(0,workers=True)
        model=Patchcore(coreset_sampling_ratio=args.coreset,post_processor=False,evaluator=False,visualizer=False)
        engine=Engine(default_root_dir=str(args.output/"_work"),logger=False,enable_progress_bar=False)
        files=[args.dest/p for p in manifest[manifest.split=="train"].path]
        engine.fit(model=model,train_dataloaders=make_loader(files,args.batch,0))
        engine.trainer.save_checkpoint(str(checkpoint))
        del engine,model
    selected=manifest[manifest.split!="train"].copy()
    scores=score_cached(selected,args.dest,checkpoint,args.output/"scores_cache.json",
        lambda:PatchcorePredictor(checkpoint,args.output/"_work/inference",args.batch,0),
        version("anomalib"),128)
    selected["score"]=selected.frame_id.map(scores)
    write_csv(args.output/"scores.csv",selected)
    result=transfer_metrics(selected)
    write_csv(args.output/"comparison.csv",result)
    write_json(args.output/"run.json",{"status":"complete","method":"patchcore_wrn50",
        "checkpoint_sha256":sha256(checkpoint),"identity_sha256":sha256(identity_path),
        "scope":"Original-release sampled cross-scenario transfer; not a full published-baseline reproduction.",
        "threshold":"95th percentile of normal Corridors validation scores; unchanged in target scenarios.",
        "independence":"Recording identity not verified. Target labels are used for reporting, not tuning."})
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
