"""MVTec reference: clean-normal calibration, detection and crop-localization metrics.

Uses existing local data only. Each category gets its own normal-only memory bank.
"""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

from experiments.runtime import sha256, write_csv, write_json
from experiments.runtime import make_loader
from experiments.metrics import localization_metrics
from experiments.robustness import CONDITIONS, corrupt, window_seed


def category_manifest(root, category):
    directory = root / category
    normal = sorted((directory / "train/good").glob("*.png"))
    if len(normal) < 10:
        raise ValueError(f"{category}: insufficient local normal training images")
    rows = []
    for i, path in enumerate(normal):
        rows.append(dict(split="val" if i % 5 == 0 else "train", path=str(path.resolve()),
                         label=0, mask="", image_sha256=sha256(path), mask_sha256=""))
    for path in sorted((directory / "test").glob("*/*.png")):
        label = int(path.parent.name != "good")
        mask = directory / "ground_truth" / path.parent.name / (path.stem + "_mask.png")
        if label and not mask.is_file():
            raise ValueError(f"Missing mask: {mask}")
        rows.append(dict(split="test", path=str(path.resolve()), label=label,
            mask=str(mask.resolve()) if label else "", image_sha256=sha256(path),
            mask_sha256=sha256(mask) if label else ""))
    frame = pd.DataFrame(rows)
    if set(frame[frame.split == "test"].label) != {0,1}:
        raise ValueError(f"{category}: need normal and anomalous test images")
    return frame


def crop_mask(path):
    if not path:
        return np.zeros((224,224), np.uint8)
    with Image.open(path) as image:
        return (np.asarray(image.convert("L").resize((256,256), Image.Resampling.NEAREST)
                           .crop((16,16,240,240))) > 0).astype(np.uint8)



def review(archive, output, cache_root):
    """Audit the fixed p95/p99 policies; never choose thresholds using test labels."""
    import io
    import zipfile
    from experiments.metrics import binary_metrics
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"policies": [95, 99], "selection": "Fixed p99 candidate for every category; thresholds use normal validation only",
                "scope": "Retrospective three-category study; no new model or independent confirmation",
                "archive_sha256": sha256(archive), "source_sha256": sha256(Path(__file__))}
    target = output / "protocol.json"
    if target.exists() and json.loads(target.read_text()) != protocol:
        raise ValueError("Use a fresh review output")
    write_json(target, protocol)  # Freeze candidate before inspecting test outcomes.
    rows=[]; defects=[]; conditions=[]; sources={}; validation=[]
    with zipfile.ZipFile(archive) as z:
        def read(name):
            import hashlib
            raw=z.read(name);sources[name]=hashlib.sha256(raw).hexdigest();return raw
        for category in ["bottle", "cable", "carpet"]:
            prefix=f"mvtec_reference/{category}/"
            manifest=pd.read_csv(io.BytesIO(read(prefix+"manifest.csv"))).fillna("")
            run=json.loads(read(prefix+"run.json"))
            scores=pd.read_csv(io.BytesIO(read(prefix+"clean_scores.csv")))
            comparison=pd.read_csv(io.BytesIO(read(prefix+"comparison.csv")))
            clean=comparison[comparison.condition=="clean"].iloc[0]
            local=cache_root/category
            if sha256(local/"_work/model.ckpt")!=run["checkpoint_sha256"]:
                raise ValueError("Checkpoint differs from archived run")
            import hashlib
            raw_identity=read(prefix+"identity.json")
            if hashlib.sha256(raw_identity).hexdigest()!=run["identity_sha256"]:raise ValueError("Identity differs from archived run")
            identity=json.loads(raw_identity)
            pd.testing.assert_frame_equal(pd.DataFrame(identity["inputs"]).fillna("").reset_index(drop=True), manifest, check_dtype=False)
            val=manifest[manifest.split=="val"].reset_index(drop=True)
            arrays=[];cache_sources={}
            cache=local/"_work/predictions"/run["checkpoint_sha256"] / "validation"
            for start in range(0,len(val),32):
                file=cache/f"{start:06d}.npz"
                cache_sources[file.name]=sha256(file)
                with np.load(file,allow_pickle=False) as stored: arrays.extend(stored["scores"].tolist())
            values=np.asarray(arrays)
            if len(values)!=len(val) or not np.isfinite(values).all():raise ValueError("Invalid validation cache")
            if not np.isclose(np.percentile(values,95),clean.threshold,rtol=0,atol=1e-6):raise ValueError("Archived p95 does not reproduce")
            test=manifest[manifest.split=="test"].reset_index(drop=True)
            if list(test.image_sha256)!=list(scores.image_sha256) or list(test.label)!=list(scores.label):raise ValueError("Test identities differ")
            validation.extend(dict(category=category,image_sha256=r.image_sha256,score=float(v)) for r,v in zip(val.itertuples(),values))
            for percentile in protocol["policies"]:
                threshold=float(np.percentile(values,percentile));m=binary_metrics(scores.label,scores.score,threshold)
                rows.append(dict(category=category,policy=f"p{percentile}",threshold=threshold,train_images=int((manifest.split=="train").sum()),validation_images=len(val),test_images=len(test),pixel_auroc=float(clean.pixel_auroc),aupro=float(clean.aupro),**m))
                if percentile==95:
                    for key,archived in [("auroc","image_auroc"),("recall","recall"),("false_positive_rate","false_positive_rate")]:
                        if not np.isclose(m[key],clean[archived],atol=1e-10):raise ValueError("Metrics do not reproduce")
                frame=scores.copy();frame["defect"]=frame.path.str.replace("\\","/",regex=False).str.split("/").str[-2]
                for name,group in frame.groupby("defect"):
                    defects.append(dict(category=category,policy=f"p{percentile}",defect=name,images=len(group),flagged=int((group.score>=threshold).sum()),flag_rate=float((group.score>=threshold).mean())))
            for r in comparison.itertuples():conditions.append(dict(category=category,condition=r.condition,auroc=float(r.image_auroc),recall=float(r.recall),false_positive_rate=float(r.false_positive_rate),aupro=float(r.aupro)))
            sources[prefix+"validation_cache"]=cache_sources
    result=dict(protocol=protocol,categories=rows,defects=defects,conditions=conditions,sources=sources,
        limitations="Category-specific models; three of 15 categories; 256 resize / 224 center crop. Pixel AUROC and AUPRO are archived crop metrics, not newly computed. AUPRO integrates to FPR 0.30. No pooled raw-score AUROC. Corruption labels retain the original mask, including under occlusion.")
    write_csv(output/"validation_scores.csv",pd.DataFrame(validation))
    write_json(output/"review.json",result)
    write_csv(output/"comparison.csv",pd.DataFrame(rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/industrial/mvtec"))
    parser.add_argument("--output", type=Path, default=Path("results/_work/mvtec_reference"))
    parser.add_argument("--categories", nargs="+", default=["bottle","cable","carpet"])
    parser.add_argument("--conditions", nargs="*", choices=list(CONDITIONS), default=[])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Small pipeline check; no scientific comparison saved")
    parser.add_argument("--coreset", type=float, default=.01)
    parser.add_argument("--review", action="store_true", help="Review saved models and fixed validation policies without training")
    parser.add_argument("--archive", type=Path, default=Path("results/evidence.zip"))
    parser.add_argument("--cache-root", type=Path, default=Path("results/_work/previous/mvtec_reference"))
    args = parser.parse_args()
    if args.review:
        review(args.archive, args.output, args.cache_root)
        return
    if args.batch < 1 or not 0 < args.coreset <= 1:
        parser.error("Invalid batch or coreset ratio")
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from lightning.pytorch import seed_everything
    for category in args.categories:
        if Path(category).name != category or category in {".", ".."}:
            raise ValueError("Invalid category name")
        output = args.output / "smoke" / category if args.smoke else args.output / category
        output.mkdir(parents=True, exist_ok=True)
        manifest = category_manifest(args.root, category)
        if args.smoke:
            manifest = manifest.groupby(["split", "label"], sort=False).head(8).reset_index(drop=True)
        identity = {"smoke": args.smoke, "inputs": manifest.to_dict("records"), "seed": 0, "coreset": args.coreset,
            "anomalib": version("anomalib"), "torch": version("torch"),
            "implementation_sha256": sha256(Path(__file__)),
            "corruptions_sha256": sha256(Path(__file__).with_name("robustness.py")),
            "localization_sha256": sha256(Path(__file__).with_name("metrics.py")),
            "preprocessing": "resize 256 square, center crop 224, ImageNet normalization"}
        identity_path = output / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("MVTec inputs changed; choose a new output directory")
        write_json(identity_path, identity)
        write_csv(output / "manifest.csv", manifest)
        write_json(output / "run.json", {"status":"running", "conditions":["clean", *args.conditions]})
        seed_everything(0, workers=True)
        model = Patchcore(coreset_sampling_ratio=args.coreset, post_processor=False,
            evaluator=False, visualizer=False,
            pre_processor=Patchcore.configure_pre_processor(image_size=(256,256),center_crop_size=(224,224)))
        engine = Engine(default_root_dir=str(output / "_work"), logger=False, enable_progress_bar=False)
        checkpoint = output / "_work/model.ckpt"
        first = checkpoint.is_file()
        if not first:
            train_files = [Path(p) for p in manifest[manifest.split == "train"].path]
            engine.fit(model=model, train_dataloaders=make_loader(train_files,args.batch,0))
            engine.trainer.save_checkpoint(str(checkpoint))
        checkpoint_hash = sha256(checkpoint)
        def predict(files, tag):
            nonlocal first
            all_scores, all_maps = [], []
            cache_dir = output / "_work/predictions" / checkpoint_hash / tag
            cache_dir.mkdir(parents=True, exist_ok=True)
            for start in range(0,len(files),32):
                batch_files = files[start:start+32]
                cache = cache_dir / f"{start:06d}.npz"
                if cache.exists():
                    with np.load(cache,allow_pickle=False) as data:
                        scores,maps = data["scores"],data["maps"]
                else:
                    predictions = engine.predict(model=model,dataloaders=make_loader(batch_files,args.batch,0),
                                                  ckpt_path=str(checkpoint) if first else None)
                    first = False
                    by_path = {}
                    for batch in predictions:
                        for path, score, amap in zip(batch.image_path,batch.pred_score.reshape(-1),batch.anomaly_map):
                            by_path[str(Path(path).resolve())] = (float(score),amap.detach().cpu().numpy().squeeze())
                    scores = np.array([by_path[str(p.resolve())][0] for p in batch_files])
                    maps = np.stack([by_path[str(p.resolve())][1] for p in batch_files])
                    temporary = cache.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.savez_compressed(stream,scores=scores,maps=maps)
                    temporary.replace(cache)
                if len(scores) != len(batch_files) or maps.shape != (len(batch_files),224,224):
                    raise ValueError("Prediction cache shape mismatch")
                if not np.isfinite(scores).all() or not np.isfinite(maps).all():
                    raise ValueError("Nonfinite predictions")
                all_scores.extend(scores); all_maps.extend(maps)
            return np.asarray(all_scores),np.asarray(all_maps)
        val_files = [Path(p) for p in manifest[manifest.split == "val"].path]
        val_scores,_ = predict(val_files,"validation")
        threshold = float(np.percentile(val_scores,95))
        test = manifest[manifest.split == "test"].reset_index(drop=True)
        masks = np.stack([crop_mask(path) for path in test["mask"]])
        y = test.label.to_numpy()
        results = []
        for condition in ["clean", *args.conditions]:
            print(f"MVTec {category}: {condition}",flush=True)
            files = [Path(p) for p in test.path]
            generated = []
            if condition != "clean":
                for i,path in enumerate(files):
                    target = output / "_work/images" / f"{i:06d}.png"
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if not cv2.imwrite(str(target),corrupt(cv2.imread(str(path)),condition,window_seed(str(i),0))):
                        raise OSError(f"Cannot write {target}")
                    generated.append(target)
                files = generated
            scores,maps = predict(files,condition)
            for path in generated:
                if not path.resolve().is_relative_to((output / "_work/images").resolve()):
                    raise ValueError("Generated path escaped workspace")
                path.unlink()
            predictions = scores >= threshold
            results.append({"category":category,"condition":condition,"threshold":threshold,
                "test_images":len(test),"image_auroc":float(roc_auc_score(y,scores)),
                "accuracy":float(accuracy_score(y,predictions)),
                "recall":float(recall_score(y,predictions)),
                "false_positive_rate":float(predictions[y==0].mean()),
                **localization_metrics(masks,maps)})
            write_csv(output / f"{condition}_scores.csv",test.assign(score=scores))
            if not args.smoke:
                write_csv(output / "comparison.csv",pd.DataFrame(results))
        write_json(output / "run.json", {"status":"smoke_complete" if args.smoke else "complete", "checkpoint_sha256":checkpoint_hash,
            "identity_sha256":sha256(identity_path),"conditions":["clean",*args.conditions],
            "training_images":int((manifest.split=="train").sum()),"calibration_images":len(val_files),
            "scope":"Category reference; cropped pixel metrics, no native-resolution or full-benchmark claim.",
            "temporal":"Not applied: MVTec still images do not form a genuine video stream."})


if __name__ == "__main__":
    main()
