"""Independent scalar/array/helper checks only: no simulation or training stage."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import ast,hashlib,importlib,json
import numpy as np
import pytest
import torch
from orbit_policy.contracts import PROJECT_ROOT
from orbit_policy.config import load_config
from orbit_policy.position_response import response_from_record,pchip_position_mse,PositionResponseError,RESPONSE_KEYS
from orbit_policy.losses import mixed_alpha,mixed_position_teacher_loss

@pytest.fixture(autouse=True)
def no_pipeline(monkeypatch):
    def forbidden(*a,**k):raise AssertionError('independent helper forbids stage/model/native/E2E')
    for module,names in [('collection',['collect_case','collect_cases','generate_reference','generate_episode']),('ml',['_fit','train_policies']),('rollout',['policy_rollout']),('evaluation',['evaluate','validate_policy'])]:
        obj=importlib.import_module('orbit_policy.'+module)
        for name in names:monkeypatch.setattr(obj,name,forbidden)


def observed_batch(candidates,budget=8):
    row=response_from_record(dict(candidates=candidates),budget)
    return {k:torch.as_tensor(v).unsqueeze(0) for k,v in row.items()}


def loss_config():
    return load_config(PROJECT_ROOT/'configs/mock_unit.json')['loss']


def test_independent_alpha_midpoint_detach_and_extreme_finite():
    e=torch.tensor([0.,1000.,1e300],dtype=torch.float64,requires_grad=True)
    alpha=mixed_alpha(e)
    assert alpha.tolist()==[0.,0.5,1.] and not alpha.requires_grad


def test_independent_position_term_has_analytic_gradient_without_teacher_gradient():
    batch=observed_batch([dict(S=-10.,objective=1.),dict(S=0.,objective=101.),dict(S=10.,objective=201.)])
    batch['position_response_S'].requires_grad_();batch['position_response_J_m2'].requires_grad_()
    prediction=torch.tensor([2.],dtype=torch.float64,requires_grad=True)
    target=torch.tensor([2.],dtype=torch.float64,requires_grad=True)
    e=torch.tensor([1000.],dtype=torch.float64,requires_grad=True)
    value=mixed_position_teacher_loss(prediction,target,e,batch,loss_config())
    value.backward()
    assert value.item()==pytest.approx(0.5*121./1e6)
    assert prediction.grad.item()==pytest.approx(0.5*10./1e6)
    assert target.grad is None and e.grad is None
    assert batch['position_response_S'].grad is None and batch['position_response_J_m2'].grad is None


def test_independent_teacher_term_alpha_zero_allows_unrestricted_absolute_S():
    batch=observed_batch([dict(S=-1.,objective=1.),dict(S=1.,objective=1.)])
    prediction=torch.tensor([-100.],dtype=torch.float64,requires_grad=True)
    value=mixed_position_teacher_loss(prediction,torch.tensor([2.]),torch.tensor([0.]),batch,loss_config())
    value.backward()
    assert value.item()==pytest.approx(102.**2)
    assert prediction.grad.item()==pytest.approx(-204.)
    assert prediction.item()==-100.


def test_independent_failed_gap_does_not_influence_neighbor_component():
    batch=observed_batch([dict(S=-2.,objective=4.),dict(S=-1.,objective=1.),dict(S=0.,failed=True),dict(S=1.,objective=1.),dict(S=2.,objective=4.)])
    q=torch.tensor([1.5],dtype=torch.float64,requires_grad=True)
    value=pchip_position_mse(q,batch);value.backward()
    assert value.item()==pytest.approx(2.5) and q.grad.item()==pytest.approx(3.)
    with pytest.raises(PositionResponseError,match='gap'):
        pchip_position_mse(torch.tensor([0.],dtype=torch.float64),batch)
    with pytest.raises(PositionResponseError,match='outside'):
        pchip_position_mse(torch.tensor([10.],dtype=torch.float64),batch)


def test_independent_brent_negative_minimum_outside_old_fixed_range():
    from orbit_policy.search import scalar_search
    c=load_config(PROJECT_ROOT/'configs/mock_unit.json')['search']
    seen=[]
    def evaluate(value):
        seen.append(value);return (value+30.)**2,None,dict(artificial=True)
    s,_,record=scalar_search(evaluate,c,current_S=0.)
    assert s==pytest.approx(-30.,abs=0.05) and min(seen)<-3.
    assert len(seen)==len(set(seen))<=c['candidate_budget']
    assert record['algorithm']=='brent_unbounded_v1' and record['brent_steps']
    assert 'no global-optimum claim' in record['optimality']


def test_independent_teacher_uses_all_fifty_offsets_and_same_start(monkeypatch):
    from orbit_policy import native
    from orbit_policy.search import teacher_step
    state=np.array([7e6,0.,0.,0.,7500.,0.],dtype=float);original=state.copy();starts=[]
    def artificial_interval(sim,t0,t1,current,S,sample_interval_sec=1):
        starts.append((t0,t1,current.copy(),S))
        current[:]=123. # never change caller state or the next trial
        rows=np.repeat(original[None],50,axis=0);rows[:,0]+=(S-1.)*np.arange(1,51)
        return rows
    monkeypatch.setattr(native,'propagate_interval',artificial_interval)
    c=load_config(PROJECT_ROOT/'configs/mock_unit.json')['search']
    sim=SimpleNamespace(total_seconds=6000,supports_sampled=True,last_audit={'before':True})
    _,_,record=teacher_step(sim,0,state,0.,lambda t:original.copy(),c,end_time=6000)
    zero=next(row for row in record['candidates'] if row['S']==0.)
    assert zero['objective']==pytest.approx(float(np.mean(np.arange(1,51,dtype=float)**2)))
    assert zero['objective']!=2500.
    assert all(a==0 and b==50 and np.array_equal(s,original) for a,b,s,_ in starts)
    np.testing.assert_array_equal(state,original)
    assert sim.last_audit=={'before':True}


def test_independent_missing_BLOCK_capability_cannot_fallback():
    from orbit_policy.native import propagate_interval
    def forbidden(*a,**k):pytest.fail('per-second propagation fallback is forbidden')
    sim=SimpleNamespace(total_seconds=100,supports_sampled=False,propagate=forbidden)
    with pytest.raises((ValueError,RuntimeError),match='BLOCK|sampled'):
        propagate_interval(sim,0,50,np.array([7e6,0.,0.,0.,7500.,0.]),1.)


@pytest.mark.parametrize('key',['loss_contract','teacher_search_contract','propagation_contract'])
def test_independent_checkpoint_contract_mutation_is_rejected(key):
    from orbit_policy.ml import _checkpoint_base,_validate_resume_checkpoint
    config=load_config(PROJECT_ROOT/'configs/mock_unit.json')
    base=_checkpoint_base(dict(kind='artificial-inert'),{'fingerprint':'artificial'},'data',config)
    saved=deepcopy(base);saved.update(state_dict={'inert':torch.tensor([0.])},optimizer_state_dict={},rng_state={},sampler_rng_state=torch.zeros(1,dtype=torch.uint8),sampler_state={},history=[],epoch=0,best_epoch=0,best_validation_position_rmse_m=1.,stale_epochs=0,validation_position_rmse_m=1.)
    _validate_resume_checkpoint(saved,base)
    saved[key]=dict(saved[key]);saved[key]['independent_changed_contract']=True
    with pytest.raises(ValueError,match=key):_validate_resume_checkpoint(saved,base)


def test_independent_unmounted_RAID_does_not_create_destination(tmp_path,monkeypatch):
    from orbit_policy import raid_storage
    mount=tmp_path/'pretend-raid';root=mount/'dedicated';root.mkdir(parents=True)
    destination=root/'never-created'
    monkeypatch.setattr(raid_storage,'_mounts',lambda:[])
    with pytest.raises(raid_storage.RaidStorageError,match='mount'):
        raid_storage.validate_raid(destination,root=root,expected_mount=mount)
    assert not destination.exists()


def test_independent_physics_and_policy_inputs_remain_exact_source_bytes():
    before=json.loads((PROJECT_ROOT/'_checks/brent_raid_v3/source_before.json').read_text())
    checked=0
    for row in before['files']:
        name=row['path']
        if name.startswith('source/') or name in ['orbit_policy/models.py','orbit_policy/features.py','orbit_policy/timing.py','orbit_policy/space_weather.py','orbit_policy/central_drag.py']:
            assert hashlib.sha256((PROJECT_ROOT/name).read_bytes()).hexdigest()==row['sha256'],name
            checked+=1
    assert checked>=295


def test_independent_training_batch_has_no_Fortran_or_FD_call():
    tree=ast.parse((PROJECT_ROOT/'orbit_policy/ml.py').read_text())
    fit=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_fit')
    batch_loop=next(n for n in ast.walk(fit) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='batch')
    called=[n.func.id for n in ast.walk(batch_loop) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    assert 'mixed_position_teacher_loss' in called
    assert not set(called)&{'open_session','NativeSession','propagate_interval','teacher_step','scalar_search'}
    assert any(isinstance(n,ast.With) and any(isinstance(i.context_expr,ast.Call) and isinstance(i.context_expr.func,ast.Attribute) and i.context_expr.func.attr=='no_grad' for i in n.items) for n in ast.walk(fit))
