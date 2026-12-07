"""Build the small dashboard findings asset from preserved, measured CSVs."""
import io
from pathlib import Path
import zipfile
import pandas as pd
from experiments.runtime import sha256, write_json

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
        import hashlib
        source_hashes={n:hashlib.sha256(z.read(n)).hexdigest() for n in sources}
    return dict(schema=1,test_frames=17971,normal_frames=9591,hazard_frames=8380,
                training_frames=600,validation_frames=2040,models=models,classes=classes,
                sources=source_hashes,archive_sha256=sha256(archive),
                scope="Original Corridors v1; retrospective evaluation on previously examined frames",
                pending="Matched v3.1 experiment: GPU fitting and evaluation pending; no results yet")


def main():
    write_json(ROOT/"app/static/findings.json",build(ROOT/"results/evidence.zip"))


if __name__=="__main__":main()
