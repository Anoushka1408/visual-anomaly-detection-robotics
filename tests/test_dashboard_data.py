import hashlib
import json
from pathlib import Path
from experiments.dashboard_data import build

ROOT=Path(__file__).resolve().parents[1]


def test_displayed_findings_match_preserved_evidence_and_include_losses():
    data=build(ROOT/"results/evidence.zip")
    assert json.loads((ROOT/"app/static/findings.json").read_text())==data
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
