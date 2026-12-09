"""Tiny mathematical/protocol helpers only. Never open native or stage jobs."""
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import ast
import json
import math

import numpy as np
import pytest

from orbit_policy import native, search, teacher

@pytest.fixture(autouse=True)
def no_process_or_jobs(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("FORBIDDEN native/build/model/stage in Brent protocol unit")
    import subprocess
    for name in ("Popen", "run", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, forbidden)
    monkeypatch.setattr(native, "open_session", forbidden)
    for module, names in (("collection", ["collect_case","collect_cases","generate_reference","generate_episode"]),
                           ("ml", ["_fit","train_policies"]),
                           ("evaluation", ["evaluate","validate_policy"]),
                           ("rollout", ["policy_rollout"])):
        import importlib
        obj=importlib.import_module("orbit_policy."+module)
        for name in names:
            monkeypatch.setattr(obj, name, forbidden)

def config(**changes):
    return dict(algorithm=search.ALGORITHM, candidate_budget=41, max_expansions=8,
                initial_step=1.,expansion_factor=2.,scale_tol=1e-6,
                horizon_sec=50,sample_interval_sec=1,min_local_evaluations=3,**changes)

@pytest.mark.parametrize("optimum",[-7.25, 6.125])
def test_brent_expands_both_signs_beyond_old_fixed_range(optimum):
    visited=[]
    def objective(s):
        visited.append(s)
        return (s-optimum)**2, {"S":s}, {"artificial":True}
    s, payload, record=search.scalar_search(objective,config(),current_S=0.)
    assert abs(s-optimum)<1e-4 and payload["S"]==s
    assert record["algorithm"]=="brent_unbounded_v1" and record["converged"]
    assert record["attempts"]==len(visited)==len(set(visited))<=41
    assert any(row["kind"]=="parabolic" for row in record["brent_steps"])
    assert min(visited)<0<max(visited)
    assert record["admissible_domain"]=="all finite real signed S"

def test_brent_budget_caches_duplicate_anchors_and_proposals():
    visited=[]
    def objective(s):
        visited.append(s);return (s-100.)**2,s,{}
    cfg=config();cfg["candidate_budget"]=5
    _,_,record=search.scalar_search(objective,cfg,proposal_values=[0.,1.,1.])
    assert len(visited)<=5 and len(visited)==len(set(visited))==record["attempts"]
    assert not record["converged"] and record["stop_reason"]=="candidate_budget"

def test_flat_response_is_not_an_identified_teacher():
    s,payload,record=search.scalar_search(lambda s:(12.,s,{}),config())
    assert math.isnan(s) and not record["valid"] and record["status"]=="unidentifiable"
    assert record["optimality"].startswith("numerical best")

def test_failures_consume_budget_and_are_not_zero_objectives():
    def objective(s):
        if s<0:raise FloatingPointError("artificial invalid branch")
        return (s-2.5)**2,s,{}
    s,_,record=search.scalar_search(objective,config())
    assert math.isfinite(s) and record["failures"]>0
    failed=[r for r in record["candidates"] if r["failed"]]
    assert all(r["objective"] is None and r["error_type"]=="FloatingPointError" for r in failed)

def test_all_failed_search_explicitly_returns_invalid_not_a_fabricated_S():
    def objective(s):raise ValueError("artificial all failed")
    s,payload,record=search.scalar_search(objective,config())
    assert math.isnan(s) and payload is None and record["status"]=="failed"
    assert record["failures"]==record["attempts"]<=41

def test_nonfinite_proposal_and_fixed_bounds_are_rejected_before_trials():
    def forbidden(s):pytest.fail("must fail before an objective is called")
    with pytest.raises(ValueError,match="nonfinite"):search.scalar_search(forbidden,config(),proposal_values=[float("inf")])
    bad=config();bad["bounds"]=[-2,3]
    with pytest.raises(ValueError,match="fixed"):search.scalar_search(forbidden,bad)

def test_algorithm_cannot_silently_fall_back_to_old_search():
    bad=config();bad["algorithm"]="golden_old"
    with pytest.raises(ValueError,match="Brent|brent"):search.scalar_search(lambda s:(s*s,None,{}),bad)

def test_interval_does_not_fall_back_to_per_second_IPC():
    sim=SimpleNamespace(total_seconds=6000,supports_sampled=False,
                        propagate=lambda *a:pytest.fail("per-second fallback forbidden"))
    with pytest.raises(RuntimeError,match="no per-second"):
        native.propagate_interval(sim,0,50,np.ones(6),-5.)

def test_exact50_interval_uses_one_call_and_copies_the_supplied_state():
    original=np.arange(6,dtype=float)+1
    starts=[]
    def block(t0,t1,state,s):
        starts.append((t0,t1,state.copy(),s))
        state[:]=-999.
        return np.ones((50,6),dtype=float)*s
    sim=SimpleNamespace(total_seconds=6000,supports_sampled=True,propagate_sampled=block)
    got=native.propagate_interval(sim,50,100,original,0.)
    assert got.shape==(50,6) and len(starts)==1 and starts[0][3]==0.
    np.testing.assert_array_equal(original,np.arange(6,dtype=float)+1)
    with pytest.raises(ValueError,match="exactly fifty"):native.propagate_interval(sim,0,49,original,1.)

def test_teacher_objective_uses_all50_not_only_the_terminal_error_and_restores_audit():
    original=np.array([7e6,0,0,0,0,0],dtype=float)
    starts=[]
    sim=SimpleNamespace(total_seconds=6000,supports_sampled=True,last_audit={"before":True})
    def block(t0,t1,state,s):
        starts.append((t0,t1,state.copy(),s))
        rows=np.tile(state,(50,1));rows[:,0]+=2.
        rows[0,0]=state[0]+s
        state[:]=999.;sim.last_audit={"candidate":s}
        return rows
    sim.propagate_sampled=block
    def reference(t):
        state=original.copy()
        if t==1:state[0]+=1.
        return state
    s,endpoint,record=search.teacher_step(sim,0,original,0.,reference,config())
    assert abs(s-1.)<1e-4 and record["propagation_protocol"]=="constant-S-sampled-reset-v2"
    assert record["selected_objective"]==pytest.approx(49.*4./50.)
    assert record["selected_objective"]!=record["candidates"][0]["terminal_position_error_m"]**2
    assert sim.last_audit=={"before":True} and len(starts)==record["attempts"]
    assert all(t0==0 and t1==50 and np.array_equal(state,original) for t0,t1,state,_ in starts)
    np.testing.assert_array_equal(endpoint,original+np.array([2.,0,0,0,0,0]))

def test_teacher_label_is_train_only_before_entering_search(monkeypatch):
    monkeypatch.setattr(teacher,"teacher_step",lambda *a,**k:pytest.fail("validation/test must not search"))
    for split in ("validation","test"):
        with pytest.raises(ValueError,match="forbidden"):
            teacher.label_interval({},dict(split=split),None,0,np.ones(6),1.,lambda t:None)

class CountedStream(StringIO):
    def __init__(self):super().__init__();self.flush_count=0
    def flush(self):self.flush_count+=1;super().flush()

def fake_transport(scale=-4.,bad_time=False):
    s=native.NativeSession.__new__(native.NativeSession)
    initial=np.array([7e6,0,0,0,0,0],dtype=float)
    rows=[np.r_[j,(initial+np.array([j*scale,0,0,0,0,0]))/1000.] for j in range(1,51)]
    if bad_time:rows[7][0]=99.
    final=np.r_[50.,rows[-1][1:7],2.,2.*scale,scale]
    stream=CountedStream();prefixes=[]
    def receive(prefix,count):
        prefixes.append((prefix,count))
        if prefix=="HISTORY_MLP_SAMPLE":return rows.pop(0)
        if prefix=="HISTORY_MLP_RESULT":return final
        raise AssertionError(prefix)
    sim=SimpleNamespace(process=SimpleNamespace(stdin=stream),_receive=receive,last_audit={})
    s.sim=sim;s.total_seconds=6000;s.model="DTM2020";s.supports_sampled=True
    s.calls=s.sampled_calls=s.sampled_points=0;s.request_seconds=0.
    errors=[];s.close=lambda error=None:errors.append(error)
    return s,stream,prefixes,initial,errors

def test_sampled_transport_checks50_rows_endpoint_signedS_and_single_flush():
    s,stream,prefixes,initial,errors=fake_transport()
    got=s.propagate_sampled(0,50,initial,-4.)
    assert got.shape==(50,6) and not errors
    assert stream.getvalue().startswith("BLOCK ") and stream.getvalue().count("\n")==1 and stream.flush_count==1
    assert len(prefixes)==51 and s.sampled_calls==1 and s.sampled_points==50
    assert s.last_interval_audit["held_absolute_S"]==-4. and s.last_interval_audit["python_requests"]==1
    assert s.last_audit["effective_density"]==-8.

def test_sampled_transport_fails_on_wrong_time_without_fallback():
    s,stream,_,initial,errors=fake_transport(bad_time=True)
    with pytest.raises(RuntimeError,match="sample time"):s.propagate_sampled(0,50,initial,-4.)
    assert len(errors)==1 and stream.getvalue().count("\n")==1

def test_fortran_source_has_fresh_solver_per_second_and_capability_marker():
    root=Path(__file__).resolve().parents[2]
    text=(root/"history_mlp/native/history_mlp_server.f90").read_text()
    helper=text.split("subroutine advance_fresh",1)[1].split("end subroutine advance_fresh",1)[0]
    assert "type(dop853_class) :: solver" in helper
    assert "call solver%initialize" in helper and "call solver%destroy()" in helper
    assert "rtol = 1.0e-10_wp" in helper and "atol = 1.0e-10_wp" in helper
    assert "do step = 1, count" in text and "call advance_fresh(state, sample_t-1._wp, sample_t)" in text
    assert "'HISTORY_MLP_BLOCK_READY', 2, 1, 50" in text
    assert text.index("call rhs_GCRF_TCG(solver, t1, state, derivative)")<text.index("call solver%destroy()")
    builder=(root/"history_mlp/native/build_native.py").read_text()
    assert '"dense_protocol": "constant-S-sampled-reset-v2"' in builder
    assert '"branch_reset": "fresh-dop853-per-second-v1"' in builder

@pytest.mark.parametrize("capability,accepted",[(np.array([2.,1.,50.]),True),(np.array([1.,1.,50.]),False)])
def test_runtime_capability_handshake_is_verified_before_accepting_session(tmp_path,monkeypatch,capability,accepted):
    root=tmp_path/"artificial_transport";root.mkdir()
    received=[];errors=[]
    s=native.NativeSession.__new__(native.NativeSession)
    s.args=(dict(required_force_flags={}),);s.transport_provenance={"interval_protocol":"constant-S-sampled-reset-v2"}
    s._build_manifest_bytes=b'{"artificial":true}';s.manifests=[{}]
    def receive(prefix,count):
        received.append((prefix,count));return capability
    def fake_open(self):
        self.sim=SimpleNamespace(work=root,_receive=receive)
    monkeypatch.setattr(native._ExistingSession,"_open",fake_open)
    s.close=lambda error=None:errors.append(error)
    if accepted:
        s._open()
        assert (root/"manifest.json").is_file() and not errors
    else:
        with pytest.raises(RuntimeError,match="capability"):s._open()
        assert errors and not (root/"manifest.json").exists()
    assert received==[("HISTORY_MLP_BLOCK_READY",3)]

def test_build_cli_help_is_inert(capsys):
    import importlib.util
    root=Path(__file__).resolve().parents[2]
    spec=importlib.util.spec_from_file_location("isolated_native_build_cli",root/"scripts/build_native_50s.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with pytest.raises(SystemExit) as result:module.main(["--help"])
    assert result.value.code==0 and "--execute" in capsys.readouterr().out
