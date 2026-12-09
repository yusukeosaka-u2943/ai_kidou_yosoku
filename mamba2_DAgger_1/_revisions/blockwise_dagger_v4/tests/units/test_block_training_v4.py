"""Block-only dataset/scaler/checkpoint helpers; no fitting or optimizer step."""
from copy import deepcopy
from pathlib import Path
import ast,importlib,json
import numpy as np
import pytest
import torch
from orbit_policy import SCHEMA,STORAGE_SCHEMA
from orbit_policy import ml
from orbit_policy.io import fingerprint,write_json

@pytest.fixture(autouse=True)
def no_training_or_native(monkeypatch):
    def forbidden(*a,**k):raise AssertionError('FORBIDDEN training/native/stage/E2E in v4 training helper')
    for module,names in [('ml',['_fit','train_policies','_make_policy','_optimizer']),('native',['open_session']),('collection',['collect_case','collect_cases','generate_reference','generate_episode']),('rollout',['policy_rollout']),('evaluation',['evaluate','validate_policy']),('search',['scalar_search','teacher_step'])]:
        obj=importlib.import_module('orbit_policy.'+module)
        for name in names:monkeypatch.setattr(obj,name,forbidden)


def scope(index=0,phase='initial'):
    block=f'train-{index:05d}'
    previous=(block,'initial') if phase=='post_dagger' else ((f'train-{index-1:05d}','post_dagger') if index else (None,None))
    return dict(mode='current_block_only',block_id=block,phase=phase,normalization_source_block='train-00000',previous_block=previous[0],previous_phase=previous[1])


def settings():
    return dict(enabled=True,block_cases=2000,carry_optimizer=True,normalization='first_block_initial_train_frozen',replay_previous_blocks=False,final_cumulative_training=False,handoff='previous_block_post_dagger_best',dagger_scope='current_block_only',evaluation_policy='last_block_post_dagger_best')


def episodes():
    from test_parent_v3 import response_episode
    out=[]
    for index,generation in [(0,0),(0,1),(1,0),(1,1)]:
        e=response_episode();e['case_id']=e['id']=f'case-{index}';e['block_id']=f'train-{index:05d}'
        e['case']['id']=e['case_id'];e['case']['block_id']=e['block_id'];e['generation']=generation
        e['identity']=f'artificial-{index}-{generation}'
        if generation:e['collection_kind']='self_rollout';e['policy_identity']='manual-frozen'
        out.append(e)
    return out


class TinyCatalog:
    def __init__(self,root):
        self.run_root=root;self.artifacts=object();self.values={(e['case_id'],e['generation']):e for e in episodes()};self.loaded=[]
    def iter_refs(self,split=None,maximum_generation=0,block_id=None):
        for (case,g),e in self.values.items():
            if split in (None,'train') and g<=maximum_generation and block_id in (None,e['block_id']):yield dict(schema=SCHEMA,storage_schema=STORAGE_SCHEMA,case_id=case,split='train',generation=g,block_id=e['block_id'],complete=True,status='complete',sha256=f'{case}-{g}',identity=e['identity'],rows=3,intervals=2)
    def load(self,record):
        self.loaded.append((record['case_id'],record['generation']));return deepcopy(self.values[(record['case_id'],record['generation'])])


def view(tmp_path,index=0,generation=0):
    from orbit_policy.block_data import BlockCatalogView
    return BlockCatalogView(TinyCatalog(tmp_path),f'train-{index:05d}',generation)


def fitted_scaler(tmp_path):
    v=view(tmp_path)
    return ml._prepare_frozen_scaler(v,dict(rho_ref=1e-12),scope(),None)


def configuration(sc):
    from test_mixed_v3 import config as loss_config
    return dict(training_scope=sc,blockwise=settings(),loss=loss_config(),search=dict(algorithm='brent_unbounded_v1'),native=dict(sampled_propagation=True))


def checkpoint_base(tmp_path,sc):
    scaler=fitted_scaler(tmp_path)
    return ml._checkpoint_base(dict(kind='mamba2',history_points=60,feature_count=19),scaler,'artificial-dataset',configuration(sc)),scaler


def handoff(initial_scope,target_scope,tmp_path):
    initial,scaler=checkpoint_base(tmp_path,initial_scope);target,_=checkpoint_base(tmp_path,target_scope)
    initial.update(state_dict={'tiny':torch.tensor([1.])},optimizer_state_dict={'state':{0:{'step':torch.tensor(2.),'exp_avg':torch.tensor([.3])}},'param_groups':[{'params':[0]}]})
    return initial,target,scaler


@pytest.mark.parametrize('index,phase',[(0,'initial'),(0,'post_dagger'),(1,'initial'),(99,'post_dagger')])
def test_scope_exact_chain(index,phase):assert ml._scope_shape(scope(index,phase))==scope(index,phase)

@pytest.mark.parametrize('patch',[dict(mode='all_train'),dict(block_id='validation-00000'),dict(normalization_source_block='train-00001'),dict(previous_block='train-00002'),dict(previous_phase='initial'),dict(phase='final_all_train')])
def test_scope_rejects_global_replay_or_skipped_phase(patch):
    value=scope(1);value.update(patch)
    with pytest.raises(ValueError):ml._scope_shape(value)


def test_training_entry_requires_view_and_current_phase_before_fit(tmp_path):
    v=view(tmp_path);c=dict(blockwise=settings())
    assert ml._training_scope(v,0,scope(),None,c)==scope()
    with pytest.raises(ValueError):ml._training_scope(v,1,scope(),None,c)
    with pytest.raises(ValueError):ml._training_scope(v,0,None,None,c)
    with pytest.raises(ValueError):ml._training_scope(v.base_catalog,0,scope(),None,c)


def test_wrong_previous_block_result_or_replay_contract_stops(tmp_path):
    v=view(tmp_path,1,0);c=dict(blockwise=settings());previous=dict(mamba2='artificial-only',scaler_path='artificial-only',training_scope=scope(0,'post_dagger'))
    assert ml._training_scope(v,0,scope(1),previous,c)==scope(1)
    previous['training_scope']=scope(0,'initial')
    with pytest.raises(ValueError):ml._training_scope(v,0,scope(1),previous,c)
    previous['training_scope']=scope(0,'post_dagger');c['blockwise']['replay_previous_blocks']=True
    with pytest.raises(ValueError):ml._training_scope(v,0,scope(1),previous,c)


def test_first_scaler_uses_first_block_gen0_only(tmp_path):
    v=view(tmp_path);scaler=ml._prepare_frozen_scaler(v,dict(rho_ref=1e-12),scope(),None)
    assert scaler['normalization_contract']['source_block']=='train-00000' and scaler['fitted_generation']==0
    assert v.base_catalog.loaded and set(v.base_catalog.loaded)=={('case-0',0)}
    assert scaler['case_count']==1 and scaler['count']==2


def test_later_block_cannot_fit_scaler_or_change_frozen_statistics(tmp_path,monkeypatch):
    scaler=fitted_scaler(tmp_path);metadata=dict(training_scope=scope(0,'post_dagger'))
    monkeypatch.setattr(ml,'fit_scaler',lambda *a,**k:pytest.fail('later block cannot refit'))
    monkeypatch.setattr(ml,'_load_checkpoint',lambda *a,**k:(metadata,deepcopy(scaler)))
    later=view(tmp_path,1);previous=dict(mamba2='fake',scaler_path='fake',training_scope=scope(0,'post_dagger'))
    assert ml._prepare_frozen_scaler(later,{},scope(1),previous)==scaler
    assert not later.base_catalog.loaded
    with pytest.raises(ValueError):ml._prepare_frozen_scaler(later,{},scope(1),None)


def test_dataset_contains_only_current_block_and_phase_generations(tmp_path):
    from orbit_policy.datasets import TeacherDataset
    scaler=fitted_scaler(tmp_path)
    for generation,expected in [(0,{('case-1',0)}),(1,{('case-1',0),('case-1',1)})]:
        v=view(tmp_path,1,generation);data=TeacherDataset(v,scaler,maximum_generation=generation)
        assert {(r['case_id'],r['generation']) for r in data.refs}==expected
        assert set(data.blocks)=={'train-00001'}
    with pytest.raises(ValueError):TeacherDataset(TinyCatalog(tmp_path),scaler)


@pytest.mark.parametrize('a,b',[(scope(),scope(0,'post_dagger')),(scope(0,'post_dagger'),scope(1))])
def test_matched_best_handoff_accepts_only_explicit_predecessor(tmp_path,a,b):
    initial,target,_=handoff(a,b,tmp_path);assert ml._validate_handoff_checkpoint(initial,target) is initial
    changed=deepcopy(initial);changed['training_scope']=scope(2,'post_dagger')
    with pytest.raises(ValueError):ml._validate_handoff_checkpoint(changed,target)
    changed=deepcopy(initial);changed.pop('optimizer_state_dict')
    with pytest.raises(ValueError):ml._validate_handoff_checkpoint(changed,target)


def test_weight_and_optimizer_restore_use_same_snapshot_without_training():
    calls=[]
    class Model:
        def load_state_dict(self,value,strict):calls.append(('model',value,strict))
    class Optimizer:
        def load_state_dict(self,value):calls.append(('optimizer',value))
    initial=dict(state_dict={'x':'artificial'},optimizer_state_dict={'same':'snapshot'})
    ml._apply_handoff(Model(),Optimizer(),initial)
    assert calls==[('model',initial['state_dict'],True),('optimizer',initial['optimizer_state_dict'])]


def test_artificial_checkpoint_roundtrip_and_legacy_rejection(tmp_path):
    base,scaler=checkpoint_base(tmp_path,scope())
    base.update(state_dict={'tiny':torch.tensor([1.])},optimizer_state_dict={'state':{},'param_groups':[]})
    path=tmp_path/'tiny.pt';sp=tmp_path/'scaler.json';write_json(sp,scaler);ml._atomic_torch_save(path,base)
    loaded,saved_scaler=ml._load_checkpoint(path,sp)
    assert loaded['checkpoint_version']==4 and loaded['training_scope']==scope() and saved_scaler==scaler
    base['checkpoint_version']=3;bad=tmp_path/'legacy.pt';ml._atomic_torch_save(bad,base)
    with pytest.raises(ValueError):ml._load_checkpoint(bad,sp)


def test_resuming_different_block_or_phase_is_rejected(tmp_path):
    base,_=checkpoint_base(tmp_path,scope())
    saved=deepcopy(base);saved.update(state_dict={'x':torch.tensor([1.])},optimizer_state_dict={},rng_state={},sampler_rng_state=torch.tensor([0]),sampler_state={},history=[{}],epoch=1,best_epoch=1,best_validation_position_rmse_m=1.,stale_epochs=0,validation_position_rmse_m=1.)
    ml._validate_resume_checkpoint(saved,base)
    bad=deepcopy(base);bad['training_scope']=scope(1)
    with pytest.raises(ValueError,match='training_scope'):ml._validate_resume_checkpoint(saved,bad)


def test_training_loop_keeps_validation_eval_no_grad_and_no_native_batches():
    source=Path(ml.__file__).read_text();tree=ast.parse(source)
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='_fit')
    text=ast.get_source_segment(source,function)
    assert 'with torch.no_grad()' in text and 'model.eval()' in text
    assert 'mixed_position_teacher_loss' in text and '_apply_handoff' in text
    assert 'propagate' not in text and 'finite_difference' not in text


def test_missing_explicit_predecessor_fields_fail_clearly():
    value=scope();value.pop('previous_block')
    with pytest.raises(ValueError,match='missing'):ml._scope_shape(value)
