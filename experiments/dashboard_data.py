"""Build the small dashboard findings asset from preserved, measured CSVs."""
import io
import argparse
import json
import numpy as np
from pathlib import Path
import zipfile
import pandas as pd
from experiments.runtime import sha256, write_json, write_csv
from experiments.metrics import binary_metrics, normal_threshold

ROOT=Path(__file__).resolve().parents[1]


def training_growth_review(z):
    """Recompute the archived growth study; subsets are descriptive, not retuning."""
    import hashlib
    prefix = "training_growth/"
    def raw(name): return z.read(prefix + name)
    def frame(name): return pd.read_csv(io.BytesIO(raw(name)))
    run = json.loads(raw("run.json"))
    protocol = json.loads(raw("protocol.json"))
    policies = json.loads(raw("frozen_policies.json"))
    if run["status"] != "training_growth_complete": raise ValueError("Incomplete growth experiment")
    for name, key in [("protocol.json", "protocol_sha256"), ("frozen_policies.json", "frozen_policies_sha256")]:
        if hashlib.sha256(raw(name)).hexdigest() != run[key]: raise ValueError("Growth receipt mismatch")
    for name, key in [("training/training_expansion.csv", "training_sha256"), ("evaluation_manifest.csv", "evaluation_sha256")]:
        if hashlib.sha256(raw(name)).hexdigest() != protocol[key]: raise ValueError("Growth manifest mismatch")
    train, evaluation = frame("training/training_expansion.csv"), frame("evaluation_manifest.csv")
    if len(train) != 2400 or train.sha256.nunique() != 2400 or set(train.split) != {"train"} or (train.label != 0).any():
        raise ValueError("Invalid growth training set")
    if set(train.sha256) & set(evaluation.sha256): raise ValueError("Train/evaluation content overlap")
    identities = ["scenario", "split", "source_frame_id", "label", "sha256"]
    reference = pd.read_csv(io.BytesIO(z.read("resolution_comparison/512/scores.csv")))
    pd.testing.assert_frame_equal(evaluation[identities].reset_index(drop=True), reference[identities].reset_index(drop=True))
    reported = frame("comparison.csv").set_index("training_images")
    groups = {"All hazard classes": None, "Human-labelled frames excluded": [1,2,3,4,5,6,8],
              "Water": [1], "Hanging cable": [5], "Screws": [8], "Human": [7]}
    rows, subsets, predictions, test_frames = [], [], {}, {}
    for budget in [600, 1200, 2400]:
        if int((train.minimum_budget <= budget).sum()) != budget: raise ValueError("Non-nested training budgets")
        val, test = frame(f"{budget}/validation.csv"), frame(f"{budget}/test.csv")
        for part, split in [(val,"val"),(test,"test")]:
            pd.testing.assert_frame_equal(part[identities].reset_index(drop=True), evaluation[evaluation.split == split][identities].reset_index(drop=True))
        threshold = normal_threshold(val.score, 95)
        np.testing.assert_allclose(threshold, policies["thresholds"][str(budget)], rtol=0, atol=1e-8)
        fit = json.loads(raw(f"{budget}/fit.json"))
        if fit["checkpoint_sha256"] != run["checkpoint_sha256"][str(budget)] or fit["checkpoint_sha256"] != policies["checkpoints"][str(budget)]:
            raise ValueError("Checkpoint receipt mismatch")
        if fit["memory_vectors"] != 6144: raise ValueError("Memory budget changed")
        metrics = binary_metrics(test.label.ne(0).astype(int), test.score, threshold)
        for key, value in metrics.items():
            if key in reported.columns: np.testing.assert_allclose(value, reported.loc[budget,key], rtol=0, atol=1e-9)
        rows.append(dict(training_images=budget, threshold=threshold, memory_bytes=fit["memory_bytes"], **metrics))
        predictions[budget] = test.score.to_numpy() >= threshold
        test_frames[budget] = test
        for name, labels in groups.items():
            selected = test if labels is None else test[test.label.isin([0]+labels)]
            subsets.append(dict(name=name, training_images=budget, hazard_frames=int(selected.label.ne(0).sum()),
                normal_frames=int(selected.label.eq(0).sum()), **binary_metrics(selected.label.ne(0).astype(int), selected.score, threshold)))
    labels = test.label.to_numpy()
    paired = []
    for name, allowed in groups.items():
        mask = labels != 0 if allowed is None else np.isin(labels, allowed)
        paired.append(dict(name=name, recovered=int(np.sum(mask & ~predictions[600] & predictions[2400])),
            newly_missed=int(np.sum(mask & predictions[600] & ~predictions[2400]))))
    examples = []
    conditions = [
        ("Screws: recovered detection", (labels == 8) & ~predictions[600] & predictions[2400]),
        ("Water: recovered detection", (labels == 1) & ~predictions[600] & predictions[2400]),
        ("Hanging cable: persistent miss", (labels == 5) & ~predictions[600] & ~predictions[2400]),
        ("Normal scene: new false alarm", (labels == 0) & ~predictions[600] & predictions[2400])]
    for title, mask in conditions:
        candidates = test.loc[mask].sort_values(["score", "source_frame_id"])
        if candidates.empty: continue
        # Fixed descriptive choice: middle-ranked score within the stated outcome group.
        selected = candidates.iloc[len(candidates)//2]
        index = selected.name
        examples.append(dict(title=title, file=f"growth_test_{int(selected.source_frame_id):06d}.jpg",
            source_frame_id=int(selected.source_frame_id), member=selected.member, sha256=selected.sha256,
            expected="Normal" if selected.label == 0 else "Hazard",
            selection=f"Middle-ranked 2,400-image-model score among {len(candidates)} frames with this outcome; illustrative, not an independent sample.",
            outputs=[dict(training_images=b, score=float(test_frames[b].loc[index,"score"]),
                threshold=float(policies["thresholds"][str(b)]), flag="Anomaly" if predictions[b][index] else "Normal") for b in [600,1200,2400]]))
    return dict(models=rows, subsets=subsets, paired=paired, examples=examples, runtime=frame("runtime.csv").to_dict("records"),
        checkpoint_status="Expanded checkpoint binaries lost after Colab runtime deletion; verified predictions and receipts retained. Expanded models are not deployed.",
        scope="Retrospective single-seed study on previously examined frames. Subgroup analysis added after observing results; no threshold retuning. Human exclusion does not establish small-object performance. Robot area masks and independent recording validation are unavailable.")


def build(archive):
    with zipfile.ZipFile(archive) as z:
        sources=["resolution_comparison/comparison.csv","foundation_review/statistics.csv",
                 "foundation_review/class_comparison.csv","public_calibration/comparison.csv"]
        frames={n:pd.read_csv(io.BytesIO(z.read(n))) for n in sources}
        resolution=frames[sources[0]]
        models=[]
        fields=["auroc","accuracy","recall","false_positive_rate"]
        for size in [256,512]:
            row=resolution[resolution.method==f"matched_patchcore_{size}px"].iloc[0]
            models.append(dict(name=f"PatchCore {size}px",policy="Normal validation 95th percentile",seeds=1,
                               **{k:float(row[k]) for k in fields}))
        stats=frames[sources[1]].set_index("metric")
        models.append(dict(name="DINOv2",policy="Normal validation 95th percentile",seeds=3,
                           **{k:float(stats.loc[k,"mean"]) for k in fields},
                           ranges={k:[float(stats.loc[k,"min"]),float(stats.loc[k,"max"])] for k in fields}))
        cal=frames[sources[3]]
        dino=cal[(cal.model.str.startswith("dino"))&(cal.rule=="original_val99")]
        if len(dino)!=3:raise ValueError("Need every DINO seed")
        models.append(dict(name="DINOv2 (higher threshold)",policy="Normal validation 99th percentile",seeds=3,
                           **{k:float(dino[k].mean()) for k in fields}))
        labels={1:"Water",2:"Class 2 (label naming unresolved)",3:"Class 3 (label naming unresolved)",
                4:"Defects",5:"Hanging cable",6:"Floor",7:"Human",8:"Screws"}
        classes=[dict(name=labels[int(r.class_id)],patchcore=float(r.patchcore512_recall),
                      dino=float(r.recall_mean),dino_min=float(r.recall_min),dino_max=float(r.recall_max),
                      patchcore_auroc=float(r.patchcore512_auroc),dino_auroc=float(r.auroc_vs_normal_mean))
                 for r in frames[sources[2]].itertuples()]
        score_sources=["resolution_comparison/256/scores.csv","resolution_comparison/512/scores.csv"]+[f"foundation_comparison/seed_{i}/scores.csv" for i in range(3)]
        scored={name:pd.read_csv(io.BytesIO(z.read(name))) for name in score_sources}
        for index,model in enumerate(models):
            selected=score_sources[index:index+1] if index<2 else score_sources[2:]
            runs=[]
            for name in selected:
                frame=scored[name];val=frame[frame.split=="val"];test=frame[frame.split=="test"]
                if len(val)!=2040 or len(test)!=17971 or (val.label!=0).any():raise ValueError("Comparison population changed")
                threshold=normal_threshold(val.score,99 if index==3 else 95)
                runs.append(dict(threshold=threshold,**binary_metrics((test.label!=0).astype(int),test.score,threshold)))
            for metric in fields:np.testing.assert_allclose(model[metric],np.mean([r[metric] for r in runs]),atol=1e-10)
            model.update({k:float(np.mean([r[k] for r in runs])) for k in ["precision","f1","miss_rate","specificity","balanced_accuracy","average_precision","mcc"]})
            model["runs"]=runs
        ae_source="autoencoder_full_budget/scores.csv"
        ae=pd.read_csv(io.BytesIO(z.read(ae_source)))
        identity_keys=["scenario","split","source_frame_id","label"]
        pd.testing.assert_frame_equal(ae[identity_keys].sort_values(identity_keys).reset_index(drop=True),scored[score_sources[1]][identity_keys].sort_values(identity_keys).reset_index(drop=True))
        ae_val=ae[ae.split=="val"];ae_test=ae[ae.split=="test"]
        ae_threshold=normal_threshold(ae_val.score,95)
        baseline=dict(name="Adapted autoencoder",training_images=25844,image_size=64,
            scope="Author architecture; 2 million training presentations. Historical preprocessing/augmentation not fully reproduced. Different training budget, resolution and pretraining from memory models.",
            threshold=ae_threshold,**binary_metrics((ae_test.label!=0).astype(int),ae_test.score,ae_threshold))
        sources.append(ae_source)
        sources.extend(score_sources)
        sensitivity=None
        if "patchcore_sensitivity/comparison.csv" in z.namelist():
            sensitivity=pd.read_csv(io.BytesIO(z.read("patchcore_sensitivity/comparison.csv"))).to_dict("records")
            sources.extend(["patchcore_sensitivity/comparison.csv","patchcore_sensitivity/protocol.json"])
        study_sources=["scenario_comparison/comparison.csv","halt_f1_retrospective/pooled.csv","halt_f1_retrospective/comparison.csv","temporal_robustness/comparison.csv"]
        studies={n:pd.read_csv(io.BytesIO(z.read(n))) for n in study_sources}
        transfer=studies[study_sources[0]].to_dict("records")
        temporal=studies[study_sources[1]].to_dict("records")
        delays=studies[study_sources[2]][["test_fold","rule","median_halt_delay"]].to_dict("records")
        robust=studies[study_sources[3]]
        robustness=robust[(robust.method=="raw")|((robust.method=="mean")&(robust.window==5))].replace({np.nan:None}).to_dict("records")
        sources.extend(study_sources)
        v3=json.loads(z.read("consistent_release/verified_review.json")) if "consistent_release/verified_review.json" in z.namelist() else None
        if v3:sources.append("consistent_release/verified_review.json")
        growth=training_growth_review(z) if "training_growth/run.json" in z.namelist() else None
        if growth: sources.extend(n for n in z.namelist() if n.startswith("training_growth/") and n.endswith((".csv", ".json")))
        import hashlib
        source_hashes={n:hashlib.sha256(z.read(n)).hexdigest() for n in sources}
    return dict(schema=1,training_growth=growth,autoencoder=baseline,consistent_release=v3,test_frames=17971,normal_frames=9591,hazard_frames=8380,
                transfer=transfer,temporal=temporal,delays=delays,robustness=robustness,
                training_frames=600,validation_frames=2040,models=models,classes=classes,sensitivity=sensitivity,
                sources=source_hashes,archive_sha256=sha256(archive),
                scope="Original Corridors v1; retrospective evaluation on previously examined frames",
                pending="Expanded training evaluation complete; checkpoint rebuilding pending." if growth else "Larger 600/1200/2400-image training study pending. Matched v3.1 evaluation is complete; its all-seeds primary criterion was not met." if v3 else "Matched v3.1 GPU evaluation pending")


def sensitivity_study(archive, output):
    from experiments.run_foundation import freeze
    import hashlib
    with zipfile.ZipFile(archive) as z:
        raw=z.read("resolution_comparison/512/scores.csv")
    protocol=dict(model="Frozen matched PatchCore512",source="resolution_comparison/512/scores.csv",
        source_sha256=hashlib.sha256(raw).hexdigest(),candidate="Fixed normal-validation p90",control="Existing normal-validation p95",
        target="Increase hazard recall; report precision, false alarms, F1 and all confusion counts without hiding costs",
        threshold_selection="Use only normal validation scores; no grid search or test-selected threshold",
        limitations="Retrospective exposed test set; no independence or universal improvement claim; no live deployment",
        code_sha256=sha256(Path(__file__)))
    freeze(output/"protocol.json",protocol)
    frame=pd.read_csv(io.BytesIO(raw));val=frame[frame.split=="val"];test=frame[frame.split=="test"]
    if len(val)!=2040 or len(test)!=17971 or (val.label!=0).any():raise ValueError("Unexpected split")
    rows=[]
    for q in [95,90]:
        threshold=normal_threshold(val.score,q)
        rows.append(dict(policy=f"val{q}",threshold=threshold,**binary_metrics((test.label!=0).astype(int),test.score,threshold)))
    write_csv(output/"comparison.csv",pd.DataFrame(rows))
    write_json(output/"run.json",dict(status="retrospective_complete",protocol_sha256=sha256(output/"protocol.json"),deployment_ready=False))
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-output",type=Path)
    args=parser.parse_args()
    if args.sensitivity_output:sensitivity_study(ROOT/"results/evidence.zip",args.sensitivity_output)
    else:write_json(ROOT/"app/static/findings.json",build(ROOT/"results/evidence.zip"))


if __name__=="__main__":main()
