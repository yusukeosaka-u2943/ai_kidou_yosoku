"""Tiny scalar/autograd/storage-contract helpers only. No model fit or E2E."""
from copy import deepcopy
import ast,importlib,json
import numpy as np
import pytest
import torch
from orbit_policy import SCHEMA
from orbit_policy.losses import mixed_alpha,mixed_position_teacher_loss,require_loss_configuration
from orbit_policy.position_response import (RESPONSE_SCHEMA,RESPONSE_KEYS,PositionResponseError,
    response_from_record,validate_position_response,pchip_position_mse)


@pytest.fixture(autouse=True)
def prohibit_stages(monkeypatch):
    def fail(*a,**k):raise AssertionError('FORBIDDEN native/search/model fitting/E2E in mixed loss helper')
    for module,names in [('collection',['collect_case','collect_cases','generate_reference','generate_episode']),
                         ('search',['scalar_search','teacher_step']),('teacher',['label_interval']),
                         ('ml',['_fit','train_policies','_make_policy']),('evaluation',['evaluate','validate_policy']),
                         ('rollout',['policy_rollout'])]:
        obj=importlib.import_module('orbit_policy.'+module)
        for name in names:monkeypatch.setattr(obj,name,fail)


def config():
    return dict(mode='mixed_position_teacher_surrogate_v1',s_loss='mse',s_scale=1.,position_scale_m=1000.,
        alpha_e0_m=1000.,alpha_formula='e2_over_e2_plus_e0sq_detached',
        position_loss='interval_mean_squared_distance',position_surrogate='pchip_search_response_v1',
        surrogate_out_of_support='error',response_schema=RESPONSE_SCHEMA,
        reject_failed_teacher=True,allow_budget_limited_teacher=True)


def response(xs=(-2.,-1.,0.,1.,2.),ys=None,budget=7,failed=()):
    if ys is None:ys=[x*x+1 for x in xs]
    record=dict(candidates=[dict(S=float(x),objective=float(y),failed=False) for x,y in zip(xs,ys)]
                +[dict(S=float(x),objective=None,failed=True) for x in failed])
    return response_from_record(record,budget)


def batch(rows=1,**kw):
    r=response(**kw)
    return {key:torch.from_numpy(np.stack([np.asarray(r[key]) for _ in range(rows)])) for key in RESPONSE_KEYS}


def episode(rows=2):
    e=dict(schema=SCHEMA,split='train',data_role='collection',teacher_generation_complete=True,
        response_schema=RESPONSE_SCHEMA,decision_times=np.arange(rows,dtype=np.int64)*50,
        feature_times=np.arange(rows+1,dtype=np.int64)*50,features=np.zeros((rows+1,19),np.float64),
        times=np.arange(rows*50+1,dtype=np.int64),states=np.zeros((rows*50+1,6),np.float64),
        reference=np.zeros((rows*50+1,6),np.float64),applied_S=np.ones(rows,np.float64),
        teacher_S=np.zeros(rows,np.float64),teacher_valid=np.ones(rows,bool),teacher_identifiable=np.ones(rows,bool),
        teacher_status=np.array([json.dumps(dict(status='converged',failures=0))]*rows,dtype=str))
    r=response()
    for key in RESPONSE_KEYS:
        e[key]=np.stack([np.asarray(r[key]) for _ in range(rows)]) if rows else np.empty((0,)+(np.asarray(r[key]).shape),dtype=np.asarray(r[key]).dtype)
    return e


def test_alpha_exact_midpoint_zero_detach_and_large_finite():
    e=torch.tensor([0.,1000.,2000.,1.e300],dtype=torch.float64,requires_grad=True)
    a=mixed_alpha(e)
    torch.testing.assert_close(a[:3],torch.tensor([0.,.5,.8],dtype=torch.float64))
    assert a[-1]==1 and not a.requires_grad


@pytest.mark.parametrize('e',[[-1.],[float('nan')],[float('inf')]])
def test_alpha_invalid_distances_stop(e):
    with pytest.raises(ValueError):mixed_alpha(torch.tensor(e,dtype=torch.float64))


def test_response_sorted_lossless_dtype_padding_and_failed_gap():
    r=response(xs=(2.,-2.,0.),ys=(5.,5.,1.),failed=(.5,),budget=7)
    assert r['position_response_count']==3
    np.testing.assert_array_equal(r['position_response_S'][:3],[-2.,0.,2.])
    assert r['position_response_S'].dtype==r['position_response_J_m2'].dtype==np.float64
    assert r['position_response_count'].dtype==np.int64
    np.testing.assert_array_equal(r['position_response_interval_valid'],[True,False,False,False,False,False])
    assert np.isnan(r['position_response_S'][3:]).all()


def test_zero_failed_knots_remain_explicit_unusable_not_fake_labels():
    r=response_from_record(dict(candidates=[dict(S=-3.,failed=True,objective=None)]),5)
    assert r['position_response_count']==0 and np.isnan(r['position_response_J_m2']).all()
    e=episode();e['teacher_valid'][:]=False
    for key in RESPONSE_KEYS:e[key]=np.stack([np.asarray(r[key]) for _ in range(2)])
    validate_position_response(e)


def test_response_corruption_conflicting_duplicate_and_negative_cost_stop():
    for rows in [[dict(S=0.,objective=-1.)],[dict(S=0.,objective=1.),dict(S=0.,objective=2.)]]:
        with pytest.raises(ValueError):response_from_record(dict(candidates=rows),7)
    e=episode();e['position_response_S'][0,5]=0.
    with pytest.raises(ValueError,match='padding'):validate_position_response(e)


def test_response_empty_prefix_and_no_validation_or_test_targets():
    validate_position_response(episode(0))
    e=episode();e['split']='validation'
    with pytest.raises(ValueError,match='validation/test'):validate_position_response(e)
    validate_position_response(dict(split='test'))


def test_pchip_nonlinear_value_and_analytic_derivative_are_approximate():
    x=torch.tensor([.5,-.5],dtype=torch.float64,requires_grad=True)
    y=pchip_position_mse(x,batch(2))
    torch.testing.assert_close(y,torch.tensor([1.3125,1.3125],dtype=torch.float64))
    y.sum().backward()
    torch.testing.assert_close(x.grad,torch.tensor([1.125,-1.125],dtype=torch.float64))
    assert y[0]!=1.25  # exact parabola differs: honestly test the PCHIP approximation


def test_linear_response_has_exact_interpolated_gradient_without_simulator():
    x=torch.tensor([-2.,-.5,1.5,2.],dtype=torch.float64,requires_grad=True)
    y=pchip_position_mse(x,batch(4,xs=(-2.,0.,2.),ys=(1.,5.,9.)))
    torch.testing.assert_close(y,2*x+5)
    y.sum().backward();torch.testing.assert_close(x.grad,torch.full_like(x,2.))


def test_nonnegative_monotone_shape_preserved_between_knots():
    query=torch.linspace(-2.,2.,101,dtype=torch.float64)
    y=pchip_position_mse(query,batch(101,xs=(-2.,-1.,.5,2.),ys=(0.,.2,10.,12.)))
    assert (y>=0).all() and (y<=12).all() and (torch.diff(y)>=0).all()


@pytest.mark.parametrize('query',[-3.,3.])
def test_outside_support_stops_without_clipping_signed_S(query):
    x=torch.tensor([query],dtype=torch.float64,requires_grad=True)
    with pytest.raises(PositionResponseError,match='not clipped'):pchip_position_mse(x,batch())
    assert x.item()==query and x.grad is None


def test_failed_candidate_gap_stops_and_exact_neighbor_knot_remains_supported():
    with pytest.raises(PositionResponseError,match='gap'):pchip_position_mse(torch.tensor([.25]),batch(failed=(.5,)))
    y=pchip_position_mse(torch.tensor([0.],requires_grad=True),batch(failed=(.5,)))
    assert y.item()==1.


def test_alpha_zero_uses_S_regression_even_when_position_support_inactive():
    x=torch.tensor([4.],requires_grad=True)
    y=mixed_position_teacher_loss(x,torch.tensor([1.]),torch.tensor([0.]),{},config())
    assert y.item()==9.;y.backward();assert x.grad.item()==6.


def test_position_term_has_own_nonzero_gradient_with_zero_S_residual():
    x=torch.tensor([.5],dtype=torch.float64,requires_grad=True)
    target=torch.tensor([.5],dtype=torch.float64,requires_grad=True)
    error=torch.tensor([1000.],dtype=torch.float64,requires_grad=True)
    data=batch()
    data['position_response_S'].requires_grad_();data['position_response_J_m2'].requires_grad_()
    loss=mixed_position_teacher_loss(x,target,error,data,config());loss.backward()
    torch.testing.assert_close(x.grad,torch.tensor([.5*1.125/1e6],dtype=torch.float64))
    assert target.grad is error.grad is data['position_response_S'].grad is data['position_response_J_m2'].grad is None


def test_mixed_formula_and_normalization_are_separate_from_alpha():
    x=torch.tensor([.5],dtype=torch.float64,requires_grad=True)
    actual=mixed_position_teacher_loss(x,torch.tensor([0.]),torch.tensor([1000.]),batch(),config())
    torch.testing.assert_close(actual,torch.tensor(.5*1.3125/1e6+.5*.25,dtype=torch.float64))
    changed=config();changed['position_scale_m']=1.
    other=mixed_position_teacher_loss(x,torch.tensor([0.]),torch.tensor([1000.]),batch(),changed)
    assert other>actual and mixed_alpha(torch.tensor([1000.])).item()==.5


def test_configuration_rejects_legacy_and_unsupported_fallbacks():
    for key,value in [('mode','teacher_regression_weighted'),('surrogate_out_of_support','clip'),('alpha_e0_m',1.)]:
        c=config();c[key]=value
        with pytest.raises(ValueError):require_loss_configuration(c)


def test_teacher_rows_require_current_response_and_only_train():
    from orbit_policy.datasets import teacher_rows
    e=episode();rows,counts=teacher_rows(e)
    assert rows.tolist()==[0,1] and counts['included_rows']==2
    del e['response_schema']
    with pytest.raises(ValueError):teacher_rows(e)
    e=episode();e['split']='test'
    with pytest.raises(ValueError):teacher_rows(e)


def test_checkpoint_records_loss_search_protocol_and_rejects_legacy_version():
    from orbit_policy.ml import _checkpoint_base,_validate_resume_checkpoint
    c=dict(loss=config(),search=dict(algorithm='brent_unbounded_v1'),native=dict(sampled_propagation=True))
    base=_checkpoint_base({},dict(fingerprint='artificial-frozen-scaler'),'artificial-data',c)
    assert base['checkpoint_version']==3 and base['loss_contract']==config()
    assert base['response_schema']==RESPONSE_SCHEMA and base['teacher_search_contract']==c['search']
    assert base['propagation_contract']['sampled_propagation'] is True
    old=deepcopy(base);old['checkpoint_version']=2
    with pytest.raises(ValueError,match='checkpoint_version'):_validate_resume_checkpoint(old,base)


def test_training_loop_calls_mixed_loss_no_finite_difference_or_native_batch():
    from pathlib import Path
    from orbit_policy.contracts import PROJECT_ROOT
    tree=ast.parse((PROJECT_ROOT/'orbit_policy/ml.py').read_text())
    fit=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_fit')
    calls=[n.func.id for n in ast.walk(fit) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    assert 'mixed_position_teacher_loss' in calls and 'teacher_regression_loss' not in calls
    assert not any(name in calls for name in ['propagate_interval','open_session','teacher_step'])


def test_artificial_checkpoint_save_load_matches_current_contract(tmp_path):
    from orbit_policy.ml import _checkpoint_base,_load_checkpoint
    from orbit_policy.features import FEATURE_NAMES
    from orbit_policy.io import fingerprint,write_json
    scaler=dict(schema=SCHEMA,feature_names=FEATURE_NAMES,fitted_on='train',fitted_generation=0,
        feature_interval_sec=50,history_points=60,mean=[0.]*19,std=[1.]*19)
    scaler['fingerprint']=fingerprint(scaler)
    c=dict(loss=config(),search=dict(algorithm='brent_unbounded_v1'),native=dict(sampled_propagation=True))
    saved=_checkpoint_base({},scaler,'artificial-data',c)
    saved['state_dict']={'artificial_weight':torch.zeros(1)}
    path=tmp_path/'artificial.pt';scaler_path=tmp_path/'scaler.json'
    torch.save(saved,path);write_json(scaler_path,scaler)
    loaded,loaded_scaler=_load_checkpoint(path,scaler_path)
    assert loaded['loss_contract']==config() and loaded_scaler==scaler
    assert loaded['propagation_contract']['protocol']=='constant-S-sampled-reset-v2'
    saved['propagation_contract']['protocol']='constant-S-sampled-v1';torch.save(saved,path)
    with pytest.raises(ValueError,match='contract mismatch'):_load_checkpoint(path,scaler_path)


def test_dataset_response_targets_are_separate_from_policy_history():
    from orbit_policy.datasets import TeacherDataset
    e=episode();dataset=TeacherDataset.__new__(TeacherDataset);dataset.points=60
    values=np.zeros((3,19),np.float32)
    dataset._locate=lambda index:(e,0,values)
    first=dataset[0]
    assert first['history'].shape==(60,19) and first['position_response_count'].ndim==0
    assert first['position_response_S'].dtype==torch.float64
    e['reference'][1:,:3]=1.e9;e['position_response_J_m2'][:,:5]+=123.
    second=dataset[0]
    torch.testing.assert_close(first['history'],second['history'])
    assert first['prestate_position_error_m']==second['prestate_position_error_m']==0.
