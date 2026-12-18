from experiments.presentation import explain


def response(raw, final, flags):
    return dict(
        score=44.812,
        state=raw,
        fsm_state=raw,
        final_state=final,
        thresholds=dict(caution=56.061, halt=60.552),
        quality=dict(flags=flags),
        reason="Camera image looks degraded" if flags else "",
    )


def test_quality_warning_is_not_described_as_anomaly_detection():
    text = explain(response("NORMAL", "CAUTION", ["too dark"]))
    assert "below Caution" in text
    assert "raised the final flag from NORMAL to CAUTION" in text
    assert "no temporal smoothing or persistence" in text


def test_clear_image_has_no_invented_quality_or_temporal_reason():
    text = explain(response("NORMAL", "NORMAL", []))
    assert "No camera-quality warning" in text
    assert "did not change the final flag" in text


def test_research_scenes_use_the_chart_checkpoint_and_threshold():
    import hashlib, io, json, zipfile
    from pathlib import Path
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    folder = root / "app/static/images"
    data = json.loads((folder.parent / "research_scenarios.json").read_text())
    with zipfile.ZipFile(root / "results/evidence.zip") as z:
        f = pd.read_csv(io.BytesIO(z.read("training_growth/2400/validation.csv")))
        f = pd.concat(
            [f, pd.read_csv(z.open("training_growth/2400/test.csv"))], ignore_index=True
        )
        fit = json.loads(z.read("training_growth/2400/fit.json"))
    assert data["checkpoint_sha256"] == fit["checkpoint_sha256"]
    assert data["threshold"] == float(
        np.percentile(f.loc[f.split == "val", "score"], 95)
    )
    assert len(data["cases"]) == 4
    assert any(c["outcome"] == "Missed labelled anomaly" for c in data["cases"])
    for c in data["cases"]:
        row = f[(f.split == "test") & (f.source_frame_id == c["source_frame_id"])].iloc[
            0
        ]
        assert (
            hashlib.sha256((folder / c["source_image"]).read_bytes()).hexdigest()
            == row.sha256
        )
        assert c["label"] == row.label
        np.testing.assert_allclose(c["score"], row.score, rtol=1e-4, atol=0.002)
        assert c["flag"] == ("ANOMALY" if c["score"] >= data["threshold"] else "NORMAL")
