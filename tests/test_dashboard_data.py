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
    folder=ROOT/"app/static/examples"
    record=json.loads((folder/"provenance.json").read_text())
    assert record["license"]=="CC BY 4.0"
    for row in record["images"]:
        assert hashlib.sha256((folder/row["file"]).read_bytes()).hexdigest()==row["sha256"]
