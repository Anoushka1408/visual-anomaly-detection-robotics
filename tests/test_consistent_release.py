import numpy as np
import pandas as pd
import pytest
from experiments.run_consistent_release import plan, remove_duplicates, fit_thresholds, metrics


def test_planner_keeps_official_splits_and_covers_classes(tmp_path):
    for name in ["training_set","validation_set","test_set"]:
        f=pd.DataFrame({"frame_id":range(1800),"env":np.repeat([0,1,2],600)})
        f.to_csv(tmp_path/(name+"_frames_envs.csv"),index=False)
    f[["frame_id"]].assign(label=np.tile(np.repeat([0,1],300),3)).to_csv(tmp_path/"test_frames_labels.csv",index=False)
    a=plan(tmp_path)
    assert len(a[a.split=="train"])==600
    assert len(a[a.split=="val"])==1800
    assert len(a[a.split=="test"])==1200
    assert a.frame_id.is_unique and a.path.is_unique
    assert not a.duplicated(["split","source_frame_id"]).any()
    pd.testing.assert_frame_equal(a,plan(tmp_path))


def test_thresholds_refuse_test_or_anomaly_rows():
    f=pd.DataFrame(dict(split=["val"]*300,label=[0]*300,score=np.arange(300)))
    assert fit_thresholds(f)=={"val95":float(np.percentile(f.score,95)),"val99":float(np.percentile(f.score,99))}
    for column,value in [("split","test"),("label",1)]:
        with pytest.raises(ValueError):fit_thresholds(f.assign(**{column:value}))


def test_duplicate_removal_never_moves_test_to_training():
    f=pd.DataFrame(dict(split=["train"]*3+["val"]*303+["test"]*3,
        env=[0,1,2]+list(np.repeat([0,1,2],101))+[0,1,2],label=[0]*309,
        sha256=[str(i) for i in range(309)]))
    f.loc[3,"sha256"]=f.loc[0,"sha256"]
    clean,removed=remove_duplicates(f)
    assert removed.index.tolist()==[3]
    assert len(clean[clean.split=="train"])==3
    f.loc[1,"sha256"]=f.loc[0,"sha256"]
    with pytest.raises(ValueError,match="Duplicate training"):remove_duplicates(f)


def test_fixed_threshold_metrics_count_errors():
    f=pd.DataFrame(dict(label=[0,0,1,1],score=[0.,2.,1.,3.]))
    m=metrics(f,2.)
    assert (m["tp"],m["fp"],m["fn"],m["tn"])==(1,1,1,1)
    assert m["balanced_accuracy"]==.5


def test_planner_excludes_known_missing_validation_image(tmp_path):
    for name in ["training_set","validation_set","test_set"]:
        f=pd.DataFrame({"frame_id":range(3000),"env":np.repeat([0,1,2],1000)})
        f.to_csv(tmp_path/(name+"_frames_envs.csv"),index=False)
    f[["frame_id"]].assign(label=1).to_csv(tmp_path/"test_frames_labels.csv",index=False)
    a=plan(tmp_path)
    val=a[a.split=="val"]
    assert len(val)==2999
    assert 2777 not in set(val.source_frame_id)
    assert 2776 in set(val.source_frame_id) and 2778 in set(val.source_frame_id)
