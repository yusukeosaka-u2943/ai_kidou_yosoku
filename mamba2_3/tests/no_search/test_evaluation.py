"""Five tiny evaluation helper units; never call the evaluation stage/job."""
import json
import numpy as np
import pytest
import torch
from orbit_policy import SCHEMA
from orbit_policy import native
from orbit_policy.contracts import PROJECT_ROOT
from orbit_policy.evaluation import compare_trajectories
from orbit_policy.io import fingerprint,save_episode,atomic_npz
from orbit_policy.metrics import metric_values,pool_metrics,StreamingMetrics,improvements
from orbit_policy.rollout import policy_rollout
from orbit_policy.verify_saved import verify_episode,verify_metric_csv
from orbit_policy.evaluate_no_search import saved_case_result


@pytest.fixture(autouse=True)
def forbid_stage_and_native(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError("real job/native entry forbidden")
    import orbit_policy.evaluate_no_search as evaluation_stage
    monkeypatch.setattr(evaluation_stage,"evaluate",forbidden)
    monkeypatch.setattr(evaluation_stage,"open_session",forbidden)
    monkeypatch.setattr(native,"open_session",forbidden)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)


def state_rows():
    base=np.array([7e6,0.,0.,0.,7500.,0.])
    return np.stack([base+np.array([10.*t,0.,0.,0.,0.,0.]) for t in range(3)])


class TwoIntervalFake:
    def __init__(self):
        self.initial_state=state_rows()[0].copy();self.calls=[]
        self.manifests=[{"backend":"analytic_mock_TEST_ONLY","case":"two-interval"}]
    def feature_observation(self,t,state):
        return dict(t=t,raw_density=1e-12,atmosphere=(23.999,100.,3.,4.),audit={"mock":True})
    def propagate(self,t0,t1,state,S):
        self.calls.append((t0,t1,state.copy(),S))
        out=state.copy();out[0]+=S;return out


def test_two_interval_rollout_uses_own_state_and_resume(tmp_path):
    assert tmp_path.resolve().is_relative_to(PROJECT_ROOT/"_checks"/"tmp")
    sim=TwoIntervalFake();case=dict(id="tiny",split="test",patch={})
    config=dict(duration_sec=2,warmup_sec=0,history_points=60,initial_scale=1.,rho_ref=1e-12,
        execution=dict(checkpoint_every_sec=1,max_abs_scale=None))
    history=[]
    def policy(rows):
        history.append(rows.copy());return 2. if len(history)==1 else 3.
    checkpoint=tmp_path/"resume.json"
    first=policy_rollout(config,case,state_rows(),sim,policy=policy,
        model_identity="fixed-tiny",checkpoint_path=checkpoint,stop_after_sec=1,generation=2)
    assert not first["complete"] and len(sim.calls)==1
    resumed=policy_rollout(config,case,state_rows(),sim,policy=policy,
        model_identity="fixed-tiny",checkpoint_path=checkpoint,generation=2)
    assert resumed["complete"] and resumed["generation"]==2
    assert resumed["applied_S"].tolist()==[2.,3.]
    assert resumed["decision_times"].tolist()==[0,1]
    assert resumed["times"].tolist()==[0,1,2]
    assert resumed["reference_times"].tolist()==[0,1,2]
    assert resumed["features"].shape==(3,19)
    assert all(rows.shape==(60,19) for rows in history)
    assert np.array_equal(history[0][0],history[0][-1])
    assert sim.calls[1][2][0]==7e6+2. and sim.calls[1][2][0]!=state_rows()[1,0]
    assert resumed["states"][-1,0]==7e6+5.
    assert resumed["features"][1:,13].tolist()==[2.,3.]
    assert not {"actions","teacher_S","candidates"}.intersection(resumed)


def test_streamed_metrics_weighted_endpoints_and_failed_case():
    ref=state_rows();pred=ref.copy();pred[1:,0]+=[1.,3.]
    a=metric_values(pred,ref);a.update(complete=True)
    b=metric_values(ref[:2]+np.array([10.,0.,0.,0.,0.,0.]),ref[:2]);b.update(complete=True)
    pooled=pool_metrics((row for row in (a,b)),expected_cases=3)
    assert pooled["n_points"]==3
    assert pooled["rmse_3d_m"]==pytest.approx(np.sqrt(110./3.))
    assert pooled["failure_rate"]==pytest.approx(1./3.)
    assert pooled["available_prefix_metric_only"]
    assert not improvements(pooled,pooled)["improvement_comparable"]
    stream=StreamingMetrics();stream.add(a,"a");stream.add(b,"b")
    assert stream.finish(2)["rmse_R_m"]==pytest.approx(np.sqrt(110./3.))
    assert stream.finish(2)["rmse_T_m"]==pytest.approx(0.)
    reverse=StreamingMetrics();reverse.add(b,"b");reverse.add(a,"a")
    assert reverse.finish(2)["evaluation_times_fingerprint"]==stream.finish(2)["evaluation_times_fingerprint"]


def artificial_episode():
    ref=state_rows();pred=ref.copy();pred[1:,0]+=[2.,4.]
    feature=np.zeros((3,19));feature[0,13]=1.;feature[1:,13]=[2.,-3.]
    return dict(schema=SCHEMA,id="tiny",case_id="tiny",case=dict(id="tiny",split="test",patch={}),
        split="test",generation=0,collection_kind="self_rollout",model_identity="fixed-fixture",
        native_identity="fake",complete=True,duration_sec=2,
        times=np.arange(3),decision_times=np.arange(2),reference_times=np.arange(3),
        states=pred,reference=ref,features=feature,applied_S=np.array([2.,-3.]))


def test_saved_episode_verifies_without_labels_or_candidates(tmp_path):
    episode=artificial_episode();episode["states"][0]=episode["reference"][0]
    path=tmp_path/"plain.npz";save_episode(path,episode)
    result=verify_episode(path,2)
    assert result["intervals"]==2 and result["state_points"]==3
    assert not list(tmp_path.glob("*candidate*"))
    old=tmp_path/"old.npz";atomic_npz(old,metadata_json=np.array(json.dumps({"schema":"old"})))
    with pytest.raises(ValueError,match="schema"):verify_episode(old)
    with pytest.raises(ValueError,match="duration"):verify_episode(path,120)


def test_csv_metrics_rtn_and_incomplete_improvement(tmp_path):
    candidate=artificial_episode();baseline=artificial_episode()
    baseline["applied_S"]=np.ones(2)
    baseline["states"][1:,0]=baseline["reference"][1:,0]+[4.,8.]
    config=dict(duration_sec=2,warmup_sec=0)
    scores=compare_trajectories(config,candidate["reference"],dict(uncorrected_dtm=baseline,mamba2=candidate),tmp_path/"scores")
    actual=verify_metric_csv(tmp_path/"scores/mamba2.csv",scores["mamba2"],2)
    assert actual["rmse_3d_m"]==pytest.approx(np.sqrt(10.))
    assert scores["mamba2"]["rmse_3d_improvement_percent"]==pytest.approx(50.)
    with pytest.raises(ValueError,match="only"):
        compare_trajectories(config,candidate["reference"],{"search_teacher":candidate},tmp_path/"bad")
    score=dict(scores["mamba2"],available_prefix_metric_only=True)
    assert not improvements(scores["uncorrected_dtm"],score)["improvement_comparable"]


def test_saved_case_result_rejects_old_schema_and_artifact_change(tmp_path):
    from orbit_policy.io import write_json,sha256
    artifact=tmp_path/"artifact.txt";artifact.write_text("tiny")
    payload=dict(schema=SCHEMA,identity="fixed",status="complete",artifacts={artifact.name:sha256(artifact)})
    payload["checksum"]=fingerprint(payload);path=tmp_path/"case_result.json";write_json(path,payload)
    assert saved_case_result(path,"fixed")["status"]=="complete"
    artifact.write_text("changed")
    with pytest.raises(ValueError,match="artifact"):saved_case_result(path,"fixed")
    write_json(path,{"schema":"old"})
    with pytest.raises(ValueError,match="schema"):saved_case_result(path)


def test_initial_baseline_resource_identity_and_s1_only(tmp_path):
    from orbit_policy.evaluate_no_search import validate_initial_episode
    from orbit_policy.io import sha256
    episode=artificial_episode();episode.update(collection_kind="initial_S1",model_identity=None,
        collection_resource_identity="locked-fixture")
    episode["applied_S"]=np.ones(2);episode["features"][1:,13]=1.
    path=tmp_path/"initial.npz";save_episode(path,episode)
    record=dict(status="complete",path=str(path),sha256=sha256(path))
    config=dict(duration_sec=2,collection_resource_identity="locked-fixture")
    assert validate_initial_episode(config,episode["case"],record)["collection_kind"]=="initial_S1"
    config["collection_resource_identity"]="different-fixture"
    with pytest.raises(ValueError,match="resources"):
        validate_initial_episode(config,episode["case"],record)
