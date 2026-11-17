from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from orbit_policy import SCHEMA
from orbit_policy.config import load_config, require_training_choices
from orbit_policy.features import FEATURE_NAMES, make_features, history_window
from orbit_policy.io import save_episode, load_episode, read_json, fingerprint
from orbit_policy.position_loss import position_huber, central_difference, attach_loss
from orbit_policy.space_weather import local_mean_solar_time, validate_observation

ROOT = Path(__file__).resolve().parents[1]


def test_feature_order_and_shape():
    state=np.array([7e6,0,0,0,7500,0.])
    row=make_features(state,state,1e-12,-.5,98765,atmosphere=[6,120,3,8])
    assert len(FEATURE_NAMES)==19
    assert FEATURE_NAMES[14:]==["lmst_sin","lmst_cos","F107","ap","Ap"]
    np.testing.assert_allclose(row[12:],[0,-.5,1,0,120,3,8],atol=1e-15)
    assert history_window(row[None],0).shape==(60,19)
    np.testing.assert_array_equal(history_window(row[None],0),np.repeat(row[None],60,axis=0))
    with pytest.raises(ValueError): make_features(state,state,1e-12,1,0)


@pytest.mark.parametrize("ut1,lon,expected",[(0,0,0),(0,180,12),(0,-15,23),
                                         (86400,0,0),(3600,345,0)])
def test_local_time_boundaries(ut1,lon,expected):
    assert local_mean_solar_time(ut1,lon)==expected


def test_local_time_periodic_encoding():
    x=local_mean_solar_time(86400-1e-4,0)*2*math.pi/24
    y=local_mean_solar_time(1e-4,0)*2*math.pi/24
    assert np.linalg.norm(np.array([math.sin(x),math.cos(x)])-[math.sin(y),math.cos(y)])<1e-7


def observation(t=10800.):
    return [t,1e-12,3.,120.,8.,9.,10800.,0.,0.,86400.,10800.,21600.,t/86400,0.]


def test_weather_time_association():
    d=validate_observation(observation(),10800)
    assert d["atmosphere"]==[3,120,8,9]
    assert d["audit"]["UTC_3h_knots_TCG"]==[10800,21600]
    for index,value in [(0,10799),(2,4),(9,100),(13,.5),(3,-1),(4,-1),(5,np.nan)]:
        row=observation();row[index]=value
        with pytest.raises(ValueError):validate_observation(row,10800)


def test_huber_is_on_distance_not_xyz():
    assert position_huber(np.linalg.norm([3,4,0]),2)==8
    assert position_huber(0,2)==0
    assert position_huber(2,2)==2


@pytest.mark.parametrize("S",[-3.,0.,1.,2.,5.])
def test_fd_and_autograd(S):
    d=lambda s:abs(s-2)
    value,gradient,audit=central_difference(d,S,1e-4,1,check=True,atol=1e-7)
    expected=np.clip(S-2,-1,1)
    assert gradient==pytest.approx(expected,abs=1e-4)
    x=torch.tensor([S],dtype=torch.float64,requires_grad=True)
    attach_loss(x,[value],[gradient]).mean().backward()
    assert x.grad.item()==pytest.approx(expected,abs=1e-4)


def test_fd_failure_and_instability_never_becomes_zero():
    def failed(s):
        if s>0:raise RuntimeError("one-sided Fortran failure")
        return 1.
    with pytest.raises(RuntimeError): central_difference(failed,0,.1,1)
    with pytest.raises(FloatingPointError):central_difference(lambda s:np.nan,0,.1,1)
    with pytest.raises(FloatingPointError):central_difference(lambda s:2+math.sin(12*s),0,.5,1,check=True,atol=1e-15,rtol=.01)
    with pytest.raises(FloatingPointError):central_difference(lambda s:1.,1e30,.01,1)


def test_scalar_gradient_updates_network():
    model=torch.nn.Linear(1,1,bias=False,dtype=torch.float64)
    with torch.no_grad():model.weight.fill_(0.)
    opt=torch.optim.AdamW(model.parameters(),lr=.1,weight_decay=0)
    before=model.weight.detach().clone()
    for _ in range(3):
        S=model(torch.ones(1,1,dtype=torch.float64)).reshape(-1)
        v,g,_=central_difference(lambda s:abs(s-2),S.item(),.01,1)
        opt.zero_grad();attach_loss(S,[v],[g]).mean().backward();opt.step()
    assert model.weight.item()>before.item()


@pytest.mark.parametrize('width',[.1,.01])
def test_oracle_restores_current_context_and_uses_current_prediction(tmp_path,width):
    from orbit_policy.position_loss import PositionOracle
    c=load_config(ROOT/'configs/mock_windows.json')
    c['position_loss']['workers']=1
    c['position_loss']['finite_difference_h']=width
    calls=[]
    class Spy:
        def propagate(self,t0,t1,state,S):
            calls.append((t0,t1,state.copy(),S))
            result=state.copy();result[:3]+=np.array([S-2,0,0])
            state[:]=999  # hostile native adapter must not corrupt collected state
            return result
        def close(self):pass
    oracle=PositionOracle(c,tmp_path/'oracle',opener=lambda *args:Spy())
    context=dict(case={'id':'case'},t_TCG=17,state_si=np.array([10.,20,30,0,0,0]),
                 reference_position_next_m=np.array([10.,20,30]))
    try:
        S=torch.tensor([0.],requires_grad=True)
        first=oracle.loss(S,[context],training=True);first.backward()
        second=oracle.loss(torch.tensor([1.]),[context],training=False)
        assert first.item()>second.item() and S.grad.item()<0
        assert {v[3] for v in calls}.issuperset({0.,width,-width,width/2,-width/2,2*width,-2*width,1.})
        assert all(t0==17 and t1==18 and np.array_equal(state,context['state_si']) for t0,t1,state,S in calls)
        assert context['state_si'][0]==10.
    finally:oracle.close()


def test_production_contract_and_selected_choices():
    c=load_config(ROOT/'configs/production_64.json')
    assert c['random']['split_counts']==[70,15,15]
    assert c['duration_sec']==6000 and c['history_points']==60
    assert c['search']['horizon_sec']==1 and c['warmup_sec']==0
    assert [c['model'][k] for k in ['d_model','layers','d_state','d_conv','expand','headdim']]==[32,2,16,4,2,16]
    assert c['position_loss']['finite_difference_h']==3.0
    assert c['position_loss']['position_huber_delta_m']==1.0
    require_training_choices(c)
    c['position_loss']['position_huber_delta_m']=None
    with pytest.raises(ValueError):require_training_choices(c)


def test_old_format_rejected(tmp_path):
    f=tmp_path/'episode.npz'
    with f.open('wb') as stream:
        np.savez(stream,metadata_json=np.array(json.dumps({'schema':'orbit-policy-absolute-S-history60-v2'})))
    with pytest.raises(ValueError):load_episode(f)
    from orbit_policy.ml import _load_checkpoint
    f=tmp_path/'old.pt';torch.save({'schema':'old','state_dict':{}},f)
    with pytest.raises(ValueError):_load_checkpoint(f,None,'policy')


def test_old_native_executable_rejected_before_start(tmp_path):
    from orbit_policy.native import NativeSession
    exe=tmp_path/'build/my_program';exe.parent.mkdir();exe.write_bytes(b'old executable')
    manifest=tmp_path/'build_manifest.json';manifest.write_text('{}')
    with pytest.raises(ValueError,match='rebuild Fortran'):
        NativeSession({'executable':str(exe)}, {}, tmp_path/'work')


def test_no_removed_auxiliary_calls():
    import ast
    removed={'QPredictor','OutcomeModel','train_q','verify_q','rank_candidates','build_candidate_store'}
    for f in (ROOT/'orbit_policy').glob('*.py'):
        tree=ast.parse(f.read_text(encoding='utf-8'))
        assert not any(isinstance(n,ast.Name) and n.id in removed for n in ast.walk(tree)),f
        assert not any(isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in removed for n in ast.walk(tree)),f


def test_generated_fortran_capture_and_query(tmp_path):
    from history_mlp.native.build_native import generate
    result=generate(ROOT/'source',tmp_path/'generated')
    assert result['feature_protocol']=='dtm-current-state-19-v3'
    air=(tmp_path/'generated/src/sub_rt_to_air_rho-v_for_tougou.f90').read_text(encoding='utf-8')
    assert air.count('history_mlp_features = [localhour_dtm, f107')==2
    assert 'hairetsu_ap_avg(idx_1d)' in air
    server=(tmp_path/'generated/src/history_mlp_server.f90').read_text()
    assert 'HISTORY_MLP_FEATURES' in server and "'FEATURES '" in server


def test_existing_build_verification_does_not_overwrite(tmp_path):
    from history_mlp.native.build_native import generate
    from scripts.ensure_position_build import verify
    from orbit_policy.io import sha256,write_json
    directory=tmp_path/'fake_build'
    manifest=generate(ROOT/'source',directory)
    (directory/'build').mkdir()
    for name,key in [('my_program','executable_sha256'),('brief','brief_sha256')]:
        f=directory/'build'/name;f.write_bytes(b'checksum fixture only')
        manifest[key]=sha256(f)
    write_json(directory/'build_manifest.json',manifest)
    verify(directory,ROOT)
    f=directory/'build/my_program';f.write_bytes(b'different')
    with pytest.raises(ValueError,match='executable changed'):verify(directory,ROOT)
    assert f.read_bytes()==b'different'


def test_selected_diagnostic_gate():
    from scripts.check_position_diagnostics import check
    from orbit_policy.pipeline import collection_config
    c=load_config(ROOT/'configs/production_64.json')
    report=dict(schema=c['schema'],backend='fortran',validation_only=True,
        collection_identity=fingerprint(collection_config(c)),
        samples=[dict(delta_m=1.,h=c['position_loss']['finite_difference_h'],split='validation',status='stable')])
    assert check(c,report)==1
    report['samples'][0]['status']='failed'
    with pytest.raises(ValueError):check(c,report)
    report['samples'][0].update(status='stable',h=.1)
    with pytest.raises(ValueError):check(c,report)


def test_h3_migration_preserves_teachers_and_rejects_trained_run(tmp_path):
    from orbit_policy.pipeline import plan, generate
    from scripts.prepare_h3_resume import prepare
    from orbit_policy.io import write_json, sha256
    c=load_config(ROOT/'configs/mock_windows.json')
    c['output_dir']=str(tmp_path/'run')
    c['position_loss']['finite_difference_h']=.01
    config_path=tmp_path/'config.json'
    write_json(config_path,c)
    c=load_config(config_path)
    plan(c);generate(c)
    episodes=list((Path(c['output_dir'])/'generations/000').glob('*/episode.npz'))
    before={str(p):sha256(p) for p in episodes}
    patch=read_json(config_path)
    patch['position_loss']['finite_difference_h']=3.
    write_json(config_path,patch)
    assert 'preserved' in prepare(config_path)
    assert {str(p):sha256(p) for p in episodes}==before
    assert all(row['cached'] for row in generate(load_config(config_path)))
    assert 'matches' in prepare(config_path)
    saved=read_json(Path(c['output_dir'])/'config.resolved.json')
    saved['position_loss']['finite_difference_h']=.01
    write_json(Path(c['output_dir'])/'config.resolved.json',saved)
    model=Path(c['output_dir'])/'models/000/fake.pt'
    model.parent.mkdir(parents=True,exist_ok=True);model.write_bytes(b'preserve')
    with pytest.raises(ValueError,match='weights already exist'):prepare(config_path)


def test_delta_freeze_preserves_collected_geometry(tmp_path):
    from orbit_policy.pipeline import plan,generate
    from orbit_policy.diagnose_position import diagnose
    from scripts.freeze_position_training import freeze
    from orbit_policy.io import write_json
    c=load_config(ROOT/'configs/mock_windows.json')
    c['output_dir']=str(tmp_path/'run')
    f=tmp_path/'config.json';write_json(f,c);c=load_config(f)
    plan(c);generate(c)
    output=tmp_path/'diagnostics'
    diagnose(c,output,case_count=1,points=2,deltas=[1.],widths=[.1])
    patch=read_json(f)
    patch['position_loss'].update(delta_provisional=False,h_provisional=False)
    write_json(f,patch)
    freeze(f,output/'diagnostics.json')
    assert all(row['cached'] for row in generate(load_config(f)))
    assert (Path(c['output_dir'])/'position_choices.json').exists()


def test_transfer_apply_is_reviewable_and_protects_existing_work(tmp_path):
    from scripts.apply_position_update import apply
    from orbit_policy.io import write_json,sha256
    payload=tmp_path/'payload';target=tmp_path/'target'
    payload.mkdir();target.mkdir()
    (target/'a.py').write_text('old')
    (payload/'a.py').write_text('new')
    write_json(payload/'POSITION_UPDATE_MANIFEST.json',dict(
        files=[dict(path='a.py',bytes=3,sha256=sha256(payload/'a.py'))],
        baseline_sha256={'a.py':sha256(target/'a.py')},delete_after_backup=[]))
    assert apply(payload,target)['dry_run']
    assert (target/'a.py').read_text()=='old'
    result=apply(payload,target,write=True)
    assert (target/'a.py').read_text()=='new'
    assert (Path(result['backup'])/'a.py').read_text()=='old'
    with pytest.raises(ValueError):apply(payload,target)


def test_full_software_fixture(tmp_path,monkeypatch):
    from orbit_policy.pipeline import run
    from orbit_policy.ml import PolicyPredictor
    from orbit_policy.verify_saved import verify
    c=load_config(ROOT/'configs/mock_windows.json')
    c['output_dir']=str(tmp_path/'software_only')
    from orbit_policy import ml
    def reject_mlp(*args,**kwargs):
        raise AssertionError("MLP construction must not run")
    monkeypatch.setattr(ml,"HistoryMLP",reject_mlp)
    result=run(c)
    assert result['status']=='complete'
    directory=Path(c['output_dir'])
    assert verify(directory)['verified']
    initial=read_json(directory/'models/000/training_summary.json')
    updated=read_json(directory/'models/001/training_summary.json')
    assert set(initial['policy_result']['models'])=={'mamba2'}
    assert set(updated['policy_result']['models'])=={'mamba2'}
    for kind in ['mamba2']:
        before=torch.load(initial['policy_result'][kind],map_location='cpu',weights_only=True)
        after=torch.load(updated['policy_result'][kind],map_location='cpu',weights_only=True)
        assert before['architecture']['feature_count']==19
        assert after['initial_checkpoint_sha256'] is not None
        assert any(not torch.equal(before['state_dict'][k],after['state_dict'][k]) for k in before['state_dict'])
        predictor=PolicyPredictor(updated['policy_result'][kind])
        assert math.isfinite(predictor.predict(np.zeros((60,19))))
        assert all(e['split']=='train' for e in after['episode_sources'] if e['generation'])
    extras=list((directory/'generations/001').glob('*/episode.npz'))
    assert len(extras)==1
    e=load_episode(extras[0])
    assert e['case']['split']=='train' and len(e['feature_audits'])==c['duration_sec']+1
    np.testing.assert_array_equal(e['states'][0],load_episode(next((directory/'generations/000'/e['case_id']).glob('episode.npz')))['states'][0])
    assert not list(directory.rglob('q'))
    assert not list((directory/'models').rglob('history_mlp'))
    for f in (directory/'evaluation').glob('*/*/metrics.json'):
        assert 'history_mlp' not in read_json(f)
    assert not list((directory/'evaluation').rglob('history_mlp.csv'))
    # Same-generation restore verifies completed checkpoints without learning again.
    assert run(c)['status']=='complete'


def test_mamba_only_configs_and_reject_mlp_training():
    from orbit_policy.config import validate
    for name in ['production_64','smoke','mock_windows']:
        c=load_config(ROOT/'configs'/f'{name}.json')
        assert c['model']['kinds']==['mamba2']
        assert c['output_dir'].endswith('_mamba_only')
        assert c['dagger']['policy_kind']=='mamba2'
        c['model']['kinds']=['history_mlp','mamba2']
        with pytest.raises(ValueError,match='trains only'):validate(c)
