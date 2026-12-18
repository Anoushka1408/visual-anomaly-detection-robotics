"""Foundation-memory maths and resume integrity; no pretrained downloads."""

import json

import pytest

from experiments.run_foundation import freeze


def test_frozen_protocol_rejects_changes(tmp_path):
    path = tmp_path / "protocol.json"
    freeze(path, {"seed": 0})
    freeze(path, {"seed": 0})
    with pytest.raises(ValueError, match="identity changed"):
        freeze(path, {"seed": 1})
    assert json.loads(path.read_text()) == {"seed": 0}


def test_patch_scores_nearest_memory_and_worst_patch_aggregation():
    torch = pytest.importorskip("torch")
    from experiments.run_foundation import patch_scores

    memory = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
    query = torch.tensor([[[7.0, 0.0], [0.0, 8.0], [-1.0, 0.0]]])
    score, maps = patch_scores(query, memory, chunk=1)
    assert maps.tolist()[0] == pytest.approx([0.0, 0.0, 1.0])
    assert score.item() == pytest.approx(1.0)
    average, _ = patch_scores(query, memory, fraction=1, chunk=2)
    assert average.item() == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="zero feature"):
        patch_scores(torch.zeros_like(query), memory)
