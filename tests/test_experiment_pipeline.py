import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from experiments.downloads import fetch_from_zip
from experiments.sequences import plan_sequences
from experiments.runtime import score_cached
from experiments.sequences import validate_sequences


def metadata(tmp_path):
    labels = np.zeros(160, dtype=int)
    labels[26:36] = 1
    labels[48:58] = 2  # environment boundary at 50: never a valid continuous window
    labels[80:90] = 1
    pd.DataFrame({"frame_id": range(160), "label": labels}).to_csv(
        tmp_path / "test_frames_labels.csv", index=False
    )
    pd.DataFrame({"frame_id": range(160), "env": [0] * 50 + [1] * 110}).to_csv(
        tmp_path / "test_set_frames_envs.csv", index=False
    )
    (tmp_path / "envs_mapping.txt").write_text(json.dumps({"A": 0, "B": 1}))
    return tmp_path


def test_plan_reproducible_complete_nonoverlapping_and_no_boundaries(tmp_path):
    path = metadata(tmp_path)
    args = dict(windows=3, normal_windows=3, pre=6, post=12, min_hazard=6, step=3)
    a, b = plan_sequences(path, **args), plan_sequences(path, **args)
    pd.testing.assert_frame_equal(a, b)
    validate_sequences(a, 3)
    assert a.frame_id.is_unique
    intervals = sorted(
        (int(w.frame_id.min()), int(w.frame_id.max())) for _, w in a.groupby("window")
    )
    assert all(left[1] < right[0] for left, right in zip(intervals, intervals[1:]))
    assert (a.groupby("window").env.nunique() == 1).all()
    assert len(a[a.kind == "hazard"].window.unique()) == 2


def test_metadata_alignment_checked_by_id_not_length(tmp_path):
    metadata(tmp_path)
    p = tmp_path / "test_set_frames_envs.csv"
    env = pd.read_csv(p)
    env.loc[0, "frame_id"] = 101
    env.to_csv(p, index=False)
    with pytest.raises(ValueError, match="matching"):
        plan_sequences(tmp_path, pre=6, post=12, min_hazard=6)


def cache_inputs(tmp_path):
    ckpt = tmp_path / "model.ckpt"
    ckpt.write_bytes(b"checkpoint")
    for fid in range(4):
        (tmp_path / f"{fid}.jpg").write_bytes(str(fid).encode())
    man = pd.DataFrame({"frame_id": range(4), "path": [f"{i}.jpg" for i in range(4)]})
    return man, ckpt, tmp_path / "cache.json"


def test_resume_only_scores_unfinished_chunks(tmp_path):
    man, ckpt, cache = cache_inputs(tmp_path)
    calls = []

    def failing(paths):
        calls.append([p.name for p in paths])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return [float(p.stem) for p in paths]

    with pytest.raises(RuntimeError, match="interrupted"):
        score_cached(man, tmp_path, ckpt, cache, lambda: failing, "test", 2)
    assert len(json.loads(cache.read_text())["scores"]) == 2
    resumed = []

    def predict(paths):
        resumed.extend(p.name for p in paths)
        return [float(p.stem) for p in paths]

    assert score_cached(man, tmp_path, ckpt, cache, lambda: predict, "test", 2) == {
        0: 0,
        1: 1,
        2: 2,
        3: 3,
    }
    assert resumed == ["2.jpg", "3.jpg"]

    def never_load():
        pytest.fail("Complete cache must not load the model")

    score_cached(man, tmp_path, ckpt, cache, never_load, "test")


@pytest.mark.parametrize("changed", ["image", "checkpoint", "version"])
def test_cache_rejects_changed_inputs(tmp_path, changed):
    man, ckpt, cache = cache_inputs(tmp_path)
    factory = lambda: lambda paths: [0.0] * len(paths)
    score_cached(man, tmp_path, ckpt, cache, factory, "v1")
    if changed == "image":
        (tmp_path / "0.jpg").write_bytes(b"changed")
    elif changed == "checkpoint":
        ckpt.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different inputs"):
        score_cached(
            man, tmp_path, ckpt, cache, factory, "v2" if changed == "version" else "v1"
        )


def test_download_reuses_existing_files_without_opening_archive(tmp_path):
    dest = tmp_path / "images"
    dest.mkdir()
    image = dest / "000001.jpg"
    image.write_bytes(b"already cached")
    assert fetch_from_zip(tmp_path / "missing.zip", [1], dest, "test") == {1: image}


def test_download_missing_member_preserves_existing_files(tmp_path):
    archive = tmp_path / "frames.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("1_0_0.jpg", b"image data")
    dest = tmp_path / "images"
    got = fetch_from_zip(archive, [1, 2], dest, "test")
    assert set(got) == {1}
    assert got[1].read_bytes() == b"image data"
    assert not list(dest.glob("*.tmp"))


def test_fsm_crossfit_uses_complete_disjoint_windows(tmp_path):
    from experiments.fsm import evaluate_fsm

    metadata(tmp_path)
    man = plan_sequences(
        tmp_path, windows=3, normal_windows=3, pre=6, post=12, min_hazard=6
    )
    man["score"] = np.where(man.label == 0, 40.0, 70.0)
    grid, held = evaluate_fsm(man, 56.0, 60.0)
    assert len(grid) == 80 and len(held) == 4
    assert set(held.rule) == {"per-frame", "cross-fitted"}
    assert (held.halt_detect == 1).all()
    assert (held.false_halt_episodes == 0).all()


def test_infeasible_delay_cap_is_reported_as_fallback():
    from experiments.fsm import choose

    grid = pd.DataFrame(
        [
            dict(
                caution_frames=1,
                halt_frames=1,
                release_frames=1,
                halt_detect=1.0,
                median_halt_delay=24.0,
            )
        ]
    )
    chosen = choose(grid, delay_cap=20, max_loss=0.1)
    assert not chosen.selection_feasible
    assert chosen.halt_frames == 1


def test_halt_f1_crossfit_fits_only_opposite_fold(tmp_path):
    from experiments.fsm import halt_f1_crossfit

    metadata(tmp_path)
    man = plan_sequences(
        tmp_path, windows=3, normal_windows=3, pre=6, post=12, min_hazard=6
    )
    man["score"] = np.where(man.label == 0, 40.0, 70.0)
    results, predictions, fitted, assignment = halt_f1_crossfit(man)
    assert len(results) == 4 and len(predictions) == 2 * len(man)
    assert (results.halt_f1 == 1).all()
    for model in fitted:
        assert set(model["calibration_windows"]).isdisjoint(model["evaluation_windows"])
        assert model["caution"] == 40.0 and model["halt"] == 70.0
    # Change only fold 0 scores; its own fitted thresholds/settings must not change.
    changed = man.copy()
    held_names = set(assignment.loc[assignment.test_fold == 0, "window"])
    changed.loc[changed.window.isin(held_names), "score"] += 100
    _, _, refitted, _ = halt_f1_crossfit(changed)
    assert refitted[0] == fitted[0]
    for _, rows in predictions.groupby("rule"):
        assert not rows.frame_id.duplicated().any()
