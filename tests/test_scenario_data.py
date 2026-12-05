import pandas as pd
import pytest
from experiments.scenario_data import plan_scenario


def names(scenario):
    return [f"{scenario} v1.0/{scale}_frames/{split}/{i:06d}_512_512.jpg"
            for scale in ["s1", "s8"] for split in ["train_set", "validation_set", "test_set"] for i in range(10)]


def labels():
    return pd.DataFrame({"frame_id": range(10), "label": [0]*5+[1]*5})


def test_source_splits_and_scale_are_explicit():
    result = plan_scenario(names("Corridors"), labels(), "Corridors", 3, 2, 2)
    assert result.groupby("split").size().to_dict() == {"test":5,"train":3,"val":2}
    assert result.member.str.contains("/s1_frames/").all()
    assert not result.path.duplicated().any()
    assert result[result.split == "test"].label.tolist() == [0,0,0,1,1]


def test_target_never_contributes_training_or_validation():
    result = plan_scenario(names("Tunnel"), labels(), "Tunnel")
    assert set(result.split) == {"test"}


def test_misaligned_labels_rejected():
    with pytest.raises(ValueError, match="match"):
        plan_scenario(names("Factory"), labels().iloc[:-1], "Factory")


def test_full_corridors_scale_selection():
    from types import SimpleNamespace
    from experiments.scenario_data import s8_plan
    infos = [SimpleNamespace(filename=f"Corridors v1.0/s{scale}_frames/{split}/000000_{512//scale}_{512//scale}.jpg")
             for scale in [1, 8] for split in ["train_set", "validation_set", "test_set"]]
    table = pd.DataFrame({"frame_id": [0], "label": [1]})
    for scale in [1, 8]:
        planned = s8_plan(infos, table, scale=scale)
        assert len(planned) == 3
        assert planned.member.str.contains(f"/s{scale}_frames/").all()
