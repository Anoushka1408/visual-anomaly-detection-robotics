import hashlib
import json
from pathlib import Path
from experiments.dashboard_data import build

ROOT=Path(__file__).resolve().parents[1]


def test_displayed_findings_match_preserved_evidence_and_include_losses():
    data=build(ROOT/"results/evidence.zip")
    # Pandas/NumPy versions may parse the final decimal bit differently.
    # Keep identities, strings and counts exact; allow only numerical roundoff.
    def compare(saved, rebuilt):
        if isinstance(saved, dict):
            assert saved.keys()==rebuilt.keys()
            for key in saved: compare(saved[key], rebuilt[key])
        elif isinstance(saved, list):
            assert len(saved)==len(rebuilt)
            for a,b in zip(saved, rebuilt): compare(a,b)
        elif isinstance(saved, float):
            import math
            assert math.isclose(saved, rebuilt, rel_tol=1e-12, abs_tol=1e-12)
        else: assert saved==rebuilt
    compare(json.loads((ROOT/"app/static/findings.json").read_text()), data)
    low,pc,dino,higher=data["models"]
    assert round((pc["recall"]-low["recall"])*data["hazard_frames"])==730
    assert round((low["false_positive_rate"]-pc["false_positive_rate"])*data["normal_frames"])==182
    assert dino["false_positive_rate"]>pc["false_positive_rate"]
    assert higher["recall"]<dino["recall"]
    water=next(c for c in data["classes"] if c["name"]=="Water")
    assert water["dino"]<water["patchcore"]
    assert "pending" in data["pending"]


def test_example_files_match_attributed_provenance():
    folder=ROOT/"app/static/images"
    record=json.loads((folder.parent/"example_provenance.json").read_text())
    assert record["license"]=="CC BY 4.0"
    for row in record["images"]:
        assert hashlib.sha256((folder/row["file"]).read_bytes()).hexdigest()==row["sha256"]


def test_binary_metrics_have_correct_confusion_denominators():
    from experiments.metrics import binary_metrics
    result=binary_metrics([0,0,1,1],[.1,.9,.8,.2],.5)
    assert [result[k] for k in ["tp","fp","fn","tn"]]==[1,1,1,1]
    for key in ["precision","recall","f1","miss_rate","specificity","balanced_accuracy"]:
        assert result[key]==.5
    none=binary_metrics([0,0,1,1],[.1,.9,.8,.2],.95)
    assert none["precision"]==0 and none["recall"]==0 and none["f1"]==0
    assert none["tn"]==2 and none["fn"]==2


def test_sensitivity_candidate_retains_costs_and_ranking():
    data=build(ROOT/"results/evidence.zip")
    control,candidate=data["sensitivity"]
    assert candidate["tp"]-control["tp"]==517
    assert candidate["fp"]-control["fp"]==462
    assert candidate["f1"]>control["f1"]
    assert candidate["precision"]<control["precision"]
    assert candidate["auroc"]==control["auroc"]
    assert candidate["average_precision"]==control["average_precision"]


def test_industrial_review_reproduces_from_archived_validation_and_test_scores():
    import io, zipfile
    import numpy as np
    import pandas as pd
    from experiments.metrics import binary_metrics
    data=json.loads((ROOT/"app/static/mvtec_findings.json").read_text())
    with zipfile.ZipFile(ROOT/"results/evidence.zip") as z:
        assert data==json.loads(z.read("mvtec_policy_review/review.json"))
        val=pd.read_csv(io.BytesIO(z.read("mvtec_policy_review/validation_scores.csv")))
        for row in data["categories"]:
            test=pd.read_csv(io.BytesIO(z.read(f"mvtec_reference/{row['category']}/clean_scores.csv")))
            v=val[val.category==row["category"]]
            threshold=float(np.percentile(v.score,int(row["policy"][1:])))
            assert np.isclose(threshold,row["threshold"],rtol=0,atol=1e-10)
            metrics=binary_metrics(test.label,test.score,threshold)
            for k,value in metrics.items():assert np.isclose(value,row[k],rtol=0,atol=1e-10)
            assert row["tp"]+row["fp"]+row["fn"]+row["tn"]==row["test_images"]
        carpet=[r for r in data["categories"] if r["category"]=="carpet"]
        assert carpet[1]["fp"]==carpet[0]["fp"]-3
        assert carpet[1]["fn"]==carpet[0]["fn"]+1
        cable=[r for r in data["categories"] if r["category"]=="cable"]
        assert cable[1]["f1"]<cable[0]["f1"]


def test_study_populations_and_temporal_totals_match_archived_rows():
    import io, zipfile
    import pandas as pd
    data=build(ROOT/"results/evidence.zip")
    with zipfile.ZipFile(ROOT/"results/evidence.zip") as z:
        transfer=pd.read_csv(io.BytesIO(z.read("scenario_comparison/comparison.csv")))
        assert data["transfer"]==transfer.to_dict("records")
        target=[r for r in data["transfer"] if r["scenario"]!="Corridors"]
        assert len(target)==4 and all(r["false_positive_rate"]==1 for r in target)
        folds=pd.read_csv(io.BytesIO(z.read("halt_f1_retrospective/comparison.csv")))
        for row in data["temporal"]:
            part=folds[folds.rule==row["rule"]]
            for k in ["tp","fp","fn","tn","false_halt_episodes"]:assert row[k]==int(part[k].sum())
            assert row["frames"]==2700
            assert abs(row["halt_f1"]-2*row["tp"]/(2*row["tp"]+row["fp"]+row["fn"]))<1e-10
        assert len(data["delays"])==4
        assert {r["method"] for r in data["robustness"]}=={"raw","mean"}
        assert len({r["condition"] for r in data["robustness"]})==9


def test_autoencoder_baseline_is_recomputed_not_a_published_number():
    import io,zipfile
    import pandas as pd
    import numpy as np
    from experiments.metrics import binary_metrics
    data=build(ROOT/"results/evidence.zip")
    with zipfile.ZipFile(ROOT/"results/evidence.zip") as z:
        frame=pd.read_csv(io.BytesIO(z.read("autoencoder_full_budget/scores.csv")))
    val=frame[frame.split=="val"];test=frame[frame.split=="test"]
    metrics=binary_metrics((test.label!=0).astype(int),test.score,float(np.percentile(val.score,95)))
    for key,value in metrics.items():assert np.isclose(value,data["autoencoder"][key],atol=1e-10)
    assert data["autoencoder"]["training_images"]==25844
    assert "not fully reproduced" in data["autoencoder"]["scope"]


def test_training_growth_verified_metrics_and_nonhuman_subgroups():
    data=build(ROOT/"results/evidence.zip")["training_growth"]
    baseline, middle, expanded=data["models"]
    assert baseline["fn"]==1845 and expanded["fn"]==1191
    assert expanded["fp"]-baseline["fp"]==187
    assert baseline["auroc"]<middle["auroc"]<expanded["auroc"]
    assert all(r["memory_bytes"]==37748736 for r in data["models"])
    for group in data["paired"]:
        rows=[r for r in data["subsets"] if r["name"]==group["name"]]
        assert group["recovered"]-group["newly_missed"]==rows[-1]["tp"]-rows[0]["tp"]
    nonhuman=[r for r in data["subsets"] if r["name"]=="Human-labelled frames excluded"]
    assert all(r["hazard_frames"]==7184 for r in nonhuman)
    assert nonhuman[-1]["recall"]>nonhuman[0]["recall"]
    assert "not deployed" in data["checkpoint_status"]


def test_growth_scenarios_match_verified_source_images_and_keep_failures():
    data=build(ROOT/"results/evidence.zip")["training_growth"]
    assert len(data["examples"])==4
    for example in data["examples"]:
        raw=(ROOT/"app/static/images"/example["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==example["sha256"]
        for output in example["outputs"]:
            assert (output["flag"]=="Anomaly")== (output["score"]>=output["threshold"])
    miss=data["examples"][2]
    assert miss["expected"]=="Hazard" and all(r["flag"]=="Normal" for r in miss["outputs"] if r["training_images"] in [600,2400])
    false_alarm=data["examples"][3]
    assert false_alarm["expected"]=="Normal" and false_alarm["outputs"][-1]["flag"]=="Anomaly"


def test_growth_review_rejects_modified_reported_metric():
    import io, zipfile
    import pandas as pd
    import pytest
    from experiments.dashboard_data import training_growth_review
    with zipfile.ZipFile(ROOT/"results/evidence.zip") as archive:
        class ModifiedArchive:
            def read(self,name):
                raw=archive.read(name)
                if name=="training_growth/comparison.csv":
                    frame=pd.read_csv(io.BytesIO(raw)); frame.loc[0,"f1"] = .99
                    return frame.to_csv(index=False).encode()
                return raw
        with pytest.raises(AssertionError): training_growth_review(ModifiedArchive())
