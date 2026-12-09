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
        sources.extend(score_sources)
        sensitivity=None
        if "patchcore_sensitivity/comparison.csv" in z.namelist():
            sensitivity=pd.read_csv(io.BytesIO(z.read("patchcore_sensitivity/comparison.csv"))).to_dict("records")
            sources.extend(["patchcore_sensitivity/comparison.csv","patchcore_sensitivity/protocol.json"])
        import hashlib
        source_hashes={n:hashlib.sha256(z.read(n)).hexdigest() for n in sources}
    return dict(schema=1,test_frames=17971,normal_frames=9591,hazard_frames=8380,
                training_frames=600,validation_frames=2040,models=models,classes=classes,sensitivity=sensitivity,
                sources=source_hashes,archive_sha256=sha256(archive),
                scope="Original Corridors v1; retrospective evaluation on previously examined frames",
                pending="Matched v3.1 experiment: GPU fitting and evaluation pending; no results yet")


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
