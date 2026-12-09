"""Prepare verified scenario evidence, figures."""
import argparse
import base64
import hashlib
import html
import io
import json
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pandas as pd
from experiments.runtime import sha256, write_csv, write_json
from experiments.dashboard_data import build

ROOT=Path(__file__).resolve().parents[1]
CHECKPOINT="2d8ec211df12afdbb81b3440e29a9dcaec53410429431ef86c970643441bdc74"


def explain(result):
    score=result["score"]; caution=result["thresholds"]["caution"]; halt=result["thresholds"]["halt"]
    state=result["state"]
    if min(abs(score-caution),abs(score-halt))<.001:
        raw="Score is at a rounding boundary; use the returned unrounded-rule state."
    elif state=="HALT":raw=f"Anomaly score {score:.3f} is at or above Halt {halt:.3f}."
    elif state=="CAUTION":raw=f"Anomaly score {score:.3f} is between Caution {caution:.3f} and Halt {halt:.3f}."
    else:raw=f"Anomaly score {score:.3f} is below Caution {caution:.3f}."
    flags=result["quality"]["flags"]
    quality=("Camera-quality flags: "+", ".join(flags)+". "+result["reason"]) if flags else "No camera-quality warning was triggered."
    effect=" Quality checks raised the final flag from "+result["fsm_state"]+" to "+result["final_state"]+"." if result["final_state"]!=result["fsm_state"] else " Quality checks did not change the final flag."
    return raw+" "+quality+effect+" Single-image inference: no temporal smoothing or persistence changed this decision."


def scientific_figures(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data=build(ROOT/"results/evidence.zip")
    models=pd.DataFrame([{k:v for k,v in m.items() if k!="ranges"} for m in data["models"]])
    models["test_frames"]=data["test_frames"]
    models["dataset"]="Original Corridors v1"
    write_csv(output/"model_comparison.csv",models)
    write_csv(output/"class_comparison.csv",pd.DataFrame(data["classes"]))
    names=["PatchCore 256px / p95","PatchCore 512px / p95","DINOv2 mean / p95","DINOv2 mean / p99"]
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,key,title in zip(axes,["recall","false_positive_rate"],["Hazard recall (higher is better)","Normal false-positive rate (lower is better)"]):
        values=models[key].to_numpy()*100
        bars=ax.barh(names,values,color=["#96a9b5","#176c69","#6468bd","#b97b36"])
        ax.bar_label(bars,fmt="%.1f%%",padding=4);ax.set_xlim(0,110);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel("Percent of the relevant test class")
    fig.suptitle("Same 17,971 original Corridors frames; validation-defined policies\nDINOv2: 3-seed mean. Retrospective; different model architectures and scores.",fontsize=11)
    fig.savefig(output/"model_tradeoffs.png",dpi=170);plt.close(fig)
    selected=[next(c for c in data["classes"] if c["name"]==n) for n in ["Human","Hanging cable","Water","Screws"]]
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained");x=np.arange(len(selected))
    a=ax.bar(x-.18,[c["patchcore"]*100 for c in selected],.36,label="PatchCore 512px",color="#176c69")
    b=ax.bar(x+.18,[c["dino"]*100 for c in selected],.36,label="DINOv2 mean (3 seeds)",color="#6468bd")
    ax.bar_label(a,fmt="%.1f",padding=3);ax.bar_label(b,fmt="%.1f",padding=3)
    ax.set_xticks(x,[c["name"] for c in selected]);ax.set_ylim(0,112);ax.set_ylabel("Hazard recall (%)");ax.legend(loc="lower right")
    ax.set_title("Selected class gains and losses at each model's validation p95\nNormal FPR differs: PatchCore 4.51%; DINOv2 mean 13.66%",fontsize=11)
    fig.savefig(output/"class_tradeoffs.png",dpi=170);plt.close(fig)
    with zipfile.ZipFile(ROOT/"results/evidence.zip") as z:
        raw=z.read("halt_f1_retrospective/comparison.csv")
        f=pd.read_csv(io.BytesIO(raw))
    totals=f.groupby("rule")[["tp","fp","fn","tn","false_halt_episodes","frames"]].sum()
    totals["recall"]=totals.tp/(totals.tp+totals.fn)
    totals["f1"]=2*totals.tp/(2*totals.tp+totals.fp+totals.fn)
    write_csv(output/"temporal_comparison.csv",totals.reset_index())
    write_csv(output/"temporal_fold_details.csv",f)
    data["sources"]["halt_f1_retrospective/comparison.csv"]=hashlib.sha256(raw).hexdigest()
    write_json(output/"research_provenance.json",data)
    return data


def scenarios(robot_root,checkpoint,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from fastapi.testclient import TestClient
    if sha256(checkpoint)!=CHECKPOINT:raise ValueError("Wrong checkpoint for the historical demo policy")
    os.environ.pop("MOCK",None);os.environ["PATCHCORE_CKPT"]=str(checkpoint.resolve())
    from app.main import app,CONFIG
    source=ROOT/"app/static/images"
    provenance=json.loads((source.parent/"example_provenance.json").read_text())
    descriptions={"01_normal.jpg":("Normal corridor","Dataset-labelled normal corridor; a reference scene, not proof of safety."),
                  "02_hazard_high_score.jpg":("Floor covering","A patterned floor covering; the dataset labels this as an anomaly. The program does not recognise it by name."),
                  "03_hazard_low_score.jpg":("Small debris: failure case","Small debris is visible farther along the corridor; previously selected as a missed anomaly.")}
    items=[]
    for r in provenance["images"]:
        if r["file"] not in descriptions: continue
        raw=(source/r["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r["sha256"]
        title,description=descriptions[r["file"]]
        items.append(dict(r,title=title,description=description,raw=raw,controlled=False))
    manifest=pd.read_csv(robot_root/"manifest.csv")
    person=manifest[(manifest.split=="test")&(manifest.label==8)].sort_values("frame_id").iloc[0]
    person_path=robot_root/Path(person.path.replace("\\","/"))
    items.insert(2,dict(file="04_human.jpg",split="test",frame_id=int(person.frame_id),label=8,class_name="human",
        selection="First human-labelled test frame in the existing local manifest; not selected by this run's score",
        title="Person in the camera path",description="A person's legs are visible in front of the camera. Dark clothing can also trigger the quality heuristic; that warning does not prove a camera fault.",raw=person_path.read_bytes(),controlled=False))
    normal=cv2.imdecode(np.frombuffer(items[0]["raw"],np.uint8),cv2.IMREAD_COLOR)
    degraded=np.rint(normal*.65).astype(np.uint8)
    ok,encoded=cv2.imencode(".png",degraded);assert ok
    items.append(dict(file="05_darkened_control.png",split="controlled",frame_id=items[0]["frame_id"],label=0,class_name="normal scene / artificial darkening",
        selection="Fixed 0.65 brightness multiplier applied to scenario 1; optional camera-quality control, not a new hazard sample",
        title="Darkened normal scene (control)",description="Artificial image-quality change. This is separate from the four real dataset scenarios.",raw=encoded.tobytes(),controlled=True))
    cmap=LinearSegmentedColormap.from_list("app_heat",[(0,"#141478"),(.35,"#00a0c8"),(.55,"#3cc850"),(.75,"#fadc28"),(1,"#e6281e")])
    records=[];cards=[]
    with TestClient(app) as client:
        health=client.get("/health").json();assert health["mock"] is False
        for i,item in enumerate(items,1):
            folder=output/f"scenario_{i:02d}";folder.mkdir(parents=True,exist_ok=True)
            raw=item.pop("raw");(folder/item["file"]).write_bytes(raw)
            response=client.post("/predict",files={"file":(item["file"],raw,"image/png" if item["controlled"] else "image/jpeg")})
            response.raise_for_status();result=response.json()
            assert result["detector"]=="patchcore"
            if result["fsm_state"]!=result["state"] or result["temporal_state"]!=result["state"]:raise ValueError("Unexpected single-frame state")
            rationale=explain(result)
            outcome=("Controlled quality test; not a hazard-detection accuracy sample" if item["controlled"] else
                "Hazard flagged" if item["label"]!=0 and result["state"]!="NORMAL" else
                "Missed labelled hazard" if item["label"]!=0 else
                "Normal image accepted" if result["final_state"]=="NORMAL" else "Normal image warned")
            record=dict(item,image_sha256=hashlib.sha256(raw).hexdigest(),result=result,explanation=rationale,outcome=outcome)
            write_json(folder/"evidence.json",record)
            records.append(record)
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            crop=cv2.imdecode(np.frombuffer(base64.b64decode(result["crop_png"]),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            heat=cv2.imdecode(np.frombuffer(base64.b64decode(result["heatmap_png"]),np.uint8),cv2.IMREAD_GRAYSCALE)
            fig,axes=plt.subplots(1,2,figsize=(9,5),layout="constrained")
            axes[0].imshow(image);axes[0].set_title("Dataset image" if not item["controlled"] else "Artificially darkened image")
            axes[1].imshow(crop);axes[1].imshow(heat,cmap=cmap,alpha=.55,vmin=0,vmax=255,extent=(0,crop.shape[1],crop.shape[0],0));axes[1].set_title("Model heatmap (heuristic localisation)")
            for ax in axes:ax.axis("off")
            fig.suptitle(f"{i}. {item['title']} | Final flag: {result['final_state']}\nDataset label: {item['class_name']} | Score: {result['score']:.3f} | {outcome}",fontsize=11)
            fig.savefig(folder/"scene.png",dpi=150);plt.close(fig)
            escape=html.escape
            cards.append(f"<article><h2>{i}. {escape(item['title'])}</h2><img src='scenario_{i:02d}/scene.png' alt='{escape(item['title'])}'><p><strong>{escape(outcome)}</strong></p><ul><li>{escape(item['description'])}</li><li>{escape(rationale)}</li><li>Label: {escape(item['class_name'])}; split: {item['split']}; frame ID: {item['frame_id']}.</li><li>Selection: {escape(item['selection'])}</li></ul><a href='scenario_{i:02d}/evidence.json'>Full measured response and provenance</a></article>")
            print(item["title"],result["score"],result["state"],result["final_state"],result["quality"]["flags"],flush=True)
    rows=[dict(scenario=i+1,title=r["title"],dataset_label=r["class_name"],split=r["split"],frame_id=r["frame_id"],score=r["result"]["score"],
        caution=r["result"]["thresholds"]["caution"],halt=r["result"]["thresholds"]["halt"],raw_state=r["result"]["state"],
        final_flag=r["result"]["final_state"],quality_flags=", ".join(r["result"]["quality"]["flags"]),outcome=r["outcome"],reason=r["explanation"],
        image_sha256=r["image_sha256"]) for i,r in enumerate(records)]
    write_csv(output/"scenarios.csv",pd.DataFrame(rows))
    write_json(output/"scenario_protocol.json",dict(checkpoint_sha256=sha256(checkpoint),config=CONFIG,
        code={p.name:sha256(p) for p in (ROOT/"app").glob("*.py")},generator_sha256=sha256(Path(__file__)),
        source="https://zenodo.org/records/7859211",license="CC BY 4.0",attribution="Hazards&Robots, Mantegazza et al., IDSIA and collaborators",
        source_manifest_sha256=sha256(robot_root/"manifest.csv"),
        scope="Four deliberately chosen illustrative dataset scenes plus a separate synthetic quality control; not a test-set accuracy estimate",
        limitations=["Historical thresholds used exposed data","No pixel-ground-truth localisation accuracy","Not semantic hazard classification","No robot control or independent safety validation"]))
    page="<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>Verified scenario review</title><style>body{font:16px system-ui;max-width:1000px;margin:32px auto;padding:0 20px;background:#f4f6f7;color:#18323a}article{background:white;padding:24px;margin:24px 0;border-radius:12px}img{width:100%;height:auto}li,p{line-height:1.6}a{color:#176c69}</style><h1>Verified scenario review</h1><p>Preparation evidence, not the final report. Historical PatchCore demo; four real scenes plus one labelled artificial control. Each flag was produced by the real API. These selected examples do not estimate accuracy.</p><p>Dataset: Hazards&amp;Robots v3.1, CC BY 4.0, Mantegazza et al. / IDSIA and collaborators. Scenario images are copied unmodified except the explicit darkened control; heatmaps are visualisations.</p>"+"".join(cards)
    (output/"scenarios.html").write_text(page,encoding="utf-8")


def research_scenarios(robot_root, checkpoint, output):
    """Four explicit illustrations of the SAME model/test population as the main chart."""
    from app.detectors import PatchcoreDetector
    from app.rendering import render_frame, anomalous_region
    with zipfile.ZipFile(ROOT/"results/evidence.zip") as z:
        scores=pd.read_csv(io.BytesIO(z.read("resolution_comparison/512/scores.csv")))
        fit=json.loads(z.read("resolution_comparison/512/fit.json"))
    if sha256(checkpoint)!=fit["checkpoint_sha256"]:raise ValueError("Need measured PatchCore512 checkpoint")
    manifest=pd.read_csv(robot_root/"manifest.csv")
    threshold=float(np.percentile(scores.loc[scores.split=="val","score"],95))
    choices=[(0,"Normal corridor",0,"First available normal test frame"),
             (4,"Surface defect",8825,"First available defect-labelled test frame"),
             (7,"Person in the corridor",14900,"First available human-labelled test frame"),
             (1,"Water: missed anomaly",900,"Middle available water-labelled frame; selected failure illustration")]
    detector=PatchcoreDetector(checkpoint,output/"_work",image_size=512,accelerator="cpu",pre_trained=False)
    cases=[]
    for label,title,fid,selection in choices:
        matches=manifest[(manifest.scenario=="Corridors")&(manifest.split=="test")&(manifest.source_frame_id==fid)]
        if len(matches)!=1 or int(matches.iloc[0].label)!=label:raise ValueError("Scenario identity differs")
        row=matches.iloc[0];path=robot_root/row.path
        ref=scores[(scores.split=="test")&(scores.source_frame_id==fid)]
        if len(ref)!=1 or sha256(path)!=ref.iloc[0].sha256:raise ValueError("Test image differs from measured comparison")
        image=cv2.imread(str(path));score,amap=detector.run(image)
        np.testing.assert_allclose(score,float(ref.iloc[0].score),rtol=1e-4,atol=.002)
        crop,heat,aligned=render_frame(image,amap,threshold*1.25)
        flagged=bool(score>=threshold);truth=bool(label!=0)
        name=f"{fid:06d}.jpg";(output/name).write_bytes(path.read_bytes())
        cases.append(dict(title=title,source_frame_id=fid,label=label,source_image=name,image_sha256=sha256(path),
            selection=selection,score=float(score),reference_score=float(ref.iloc[0].score),threshold=threshold,
            flag="ANOMALY" if flagged else "NORMAL",expected="ANOMALY" if truth else "NORMAL",
            outcome="Correct detection" if flagged and truth else "Correct normal decision" if not flagged and not truth else "Missed labelled anomaly" if truth else "False alarm",
            crop_png=crop,heatmap_png=heat,region=anomalous_region(aligned) if flagged else None))
        print(title,round(score,3),cases[-1]["flag"],cases[-1]["outcome"],flush=True)
    write_json(output/"scenarios.json",dict(model="Matched PatchCore 512px",dataset="Original Corridors v1",
        threshold=threshold,policy="95th percentile of the same 2040 normal validation scores used in the main comparison",
        semantics="ANOMALY means score >= threshold. These research decisions do not apply the historical demo's quality guard, smoothing or HALT policy.",
        scope="Four explicitly selected illustrative scenes; not an accuracy estimate or independent validation",
        source="https://zenodo.org/records/7035788",license="CC BY 4.0",attribution="Hazards&Robots, Mantegazza et al., IDSIA and collaborators",
        checkpoint_sha256=sha256(checkpoint),generator_sha256=sha256(Path(__file__)),cases=cases))



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-scenes",action="store_true")
    parser.add_argument("--robot-root",type=Path)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"results/_work/presentation")
    args=parser.parse_args()
    if args.robot_root is None or args.checkpoint is None:parser.error("--robot-root and --checkpoint are required for new inference")
    if args.output.exists() and any(args.output.iterdir()):parser.error("Use a fresh output directory to preserve previous measured evidence")
    args.output.mkdir(parents=True,exist_ok=True)
    if args.research_scenes:
        research_scenarios(args.robot_root,args.checkpoint,args.output)
        return
    scenarios(args.robot_root,args.checkpoint,args.output)
    scientific_figures(args.output)
    import shutil
    shutil.copyfile(Path(__file__),args.output/"generator.py")
    with (args.output/"scenarios.html").open("a",encoding="utf-8") as page:
        page.write("<article><h2>Research comparisons: a separate evaluation</h2><p>The charts below use the original v1 test set, not the four v3.1 demonstration scenes. The resolution study is the primary controlled result; DINOv2 is a system comparison with false-alarm and class-specific trade-offs.</p><img src='model_tradeoffs.png' alt='Detection and false-positive comparison'><img src='class_tradeoffs.png' alt='Selected class gains and losses'><p>Tables: model_comparison.csv, class_comparison.csv. Separate temporal results: temporal_comparison.csv and temporal_fold_details.csv. Source hashes: research_provenance.json.</p></article>")
    print("Scenario evidence and reproducible research tables/figures prepared. No final report was written.")


if __name__=="__main__":main()
