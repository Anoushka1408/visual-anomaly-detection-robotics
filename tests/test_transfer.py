import pandas as pd
import pytest
from experiments.run_transfer import transfer_metrics


def test_threshold_uses_only_source_normal_validation():
    rows=[dict(scenario="Corridors",split="val",label=0,score=s) for s in [1.,2.,3.]]
    for scenario in ["Corridors","Factory","Tunnel"]:
        rows.extend([dict(scenario=scenario,split="test",label=0,score=1.),
                     dict(scenario=scenario,split="test",label=1,score=5.)])
    frame=pd.DataFrame(rows)
    result=transfer_metrics(frame)
    assert result.threshold.tolist()==pytest.approx([2.9]*3)
    assert (result.auroc==1).all() and (result.auroc_change_vs_corridors==0).all()
    frame.loc[frame.scenario=="Factory","score"]=100.
    changed=transfer_metrics(frame)
    assert changed.threshold.tolist()==pytest.approx([2.9]*3)
    assert changed.loc[changed.scenario=="Factory","false_positive_rate"].iloc[0]==1


def test_target_calibration_rejected():
    with pytest.raises(ValueError,match="Corridors"):
        transfer_metrics(pd.DataFrame([dict(scenario="Factory",split="val",label=0,score=1.)]))


def test_cosine_memory_is_scale_invariant_and_uses_nearest_normal():
    import numpy as np
    from experiments.run_transfer_clip import cosine_scores
    memory=np.array([[1.,0.],[0.,2.]])
    query=np.array([[7.,0.],[-1.,0.]])
    np.testing.assert_allclose(cosine_scores(memory,query),[0.,1.])
    with pytest.raises(ValueError,match="Invalid"):
        cosine_scores(memory,np.zeros((1,2)))
