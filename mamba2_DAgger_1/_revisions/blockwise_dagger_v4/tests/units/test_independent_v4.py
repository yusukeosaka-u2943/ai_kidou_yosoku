"""Independent current-block boundary helpers only; never fit or run a flow."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,importlib,json
import numpy as np
import pytest
import torch
from orbit_policy import SCHEMA,STORAGE_SCHEMA
from orbit_policy.block_data import BlockCatalogView
from orbit_policy import ml
from orbit_policy.contracts import PROJECT_ROOT

@pytest.fixture(autouse=True)
def prohibit_every_stage(monkeypatch):
    def fail(*a,**k):raise AssertionError('FORBIDDEN real/mock stage, fitting or trajectory in independent v4 helper')
    for name,methods in [('blockwise',['train_block','collect_dagger_block','run_block','run_all','evaluate_final']),
                         ('ml',['_fit','train_policies','_make_policy','_optimizer']),
                         ('collection',['collect_case','collect_cases','generate_reference','generate_episode']),
                         ('search',['scalar_search','teacher_step']),('native',['open_session']),
                         ('evaluation',['evaluate','validate_policy']),('rollout',['policy_rollout'])]:
        module=importlib.import_module('orbit_policy.'+name)
        for method in methods:monkeypatch.setattr(module,method,fail)


def scope(index=0,phase='initial'):
    b=f'train-{index:05d}'
    prev=(b,'initial') if phase=='post_dagger' else ((f'train-{index-1:05d}','post_dagger') if index else (None,None))
    return dict(mode='current_block_only',block_id=b,phase=phase,normalization_source_block='train-00000',previous_block=prev[0],previous_phase=prev[1])


def record(case,block,generation=0,split='train'):
    return dict(schema=SCHEMA,storage_schema=STORAGE_SCHEMA,status='complete',case_id=case,block_id=block,split=split,generation=generation,artifact_id=f'id-{case}-{generation}',sha256='c'*64,identity=f'identity-{case}-{generation}',path=f'/inert/{case}/{generation}')


class InertCatalog:
    def __init__(self):
        self.run_root=Path('/inert');self.artifacts=object();self.queries=[];self.loads=[]
        self.rows=[record('earlier','train-00000'),record('earlier','train-00000',1),record('current','train-00001'),record('current','train-00001',1),record('heldout','validation-00000',split='validation'),record('finalonly','test-00000',split='test')]
    def iter_refs(self,split=None,maximum_generation=0,block_id=None):
        self.queries.append((split,maximum_generation,block_id))
        for row in self.rows:
            if row['generation']<=maximum_generation and (split is None or row['split']==split) and (block_id is None or row['block_id']==block_id):yield deepcopy(row)
    def load(self,row):
        self.loads.append((row['case_id'],row['generation']));return deepcopy(row)
    def count(self,**kw):return 0


def test_old_cases_never_enter_currentblock_initial_or_post_metadata():
    c=InertCatalog();initial=BlockCatalogView(c,'train-00001',0)
    assert [(r['case_id'],r['generation']) for r in initial.iter_refs('train')]==[('current',0)]
    post=BlockCatalogView(c,'train-00001',1)
    assert [(r['case_id'],r['generation']) for r in post.iter_refs('train')]==[('current',0),('current',1)]
    assert c.loads==[] and all(q[2]=='train-00001' for q in c.queries)


def test_spoofed_old_artifact_is_refused_before_array_load():
    c=InertCatalog();v=BlockCatalogView(c,'train-00001',1)
    fake=record('current','train-00001');fake['artifact_id']='id-earlier-0'
    with pytest.raises(ValueError,match='canonical'):v.load(fake)
    assert c.loads==[]


def test_training_identity_ignores_test_and_prior_block_changes():
    c=InertCatalog();v=BlockCatalogView(c,'train-00001',0);a=v.data_identity()
    c.rows[0]['identity']='changed-earlier';c.rows[-1]['identity']='changed-test'
    assert BlockCatalogView(c,'train-00001',0).data_identity()==a
    assert not any(q[0] in ('validation','test') for q in c.queries)


def test_global_dataset_is_rejected_before_loading_or_standardizing():
    from orbit_policy.datasets import TeacherDataset
    c=InertCatalog()
    with pytest.raises(ValueError,match='current-block-only'):TeacherDataset(c,{})
    assert c.queries==[] and c.loads==[]


def test_next_block_requires_previous_post_best_and_fixed_first_scaler():
    from orbit_policy.config import load_config
    c=load_config(PROJECT_ROOT/'configs/production_50s.json')
    v=BlockCatalogView(InertCatalog(),'train-00001',0)
    with pytest.raises(ValueError,match='previous-best'):ml._training_scope(v,0,scope(1),None,c)
    previous=dict(mamba2='inert-best',scaler_path='inert-scaler',training_scope=scope(0,'post_dagger'))
    assert ml._training_scope(v,0,scope(1),previous,c)==scope(1)
    previous['training_scope']=scope(0,'initial')
    with pytest.raises(ValueError,match='wrong block/phase'):ml._training_scope(v,0,scope(1),previous,c)


def test_laterblock_cannot_fit_another_scaler():
    v=BlockCatalogView(InertCatalog(),'train-00001',0)
    with pytest.raises(ValueError,match='first-block'):ml._prepare_frozen_scaler(v,{},scope(1),None)
    with pytest.raises(ValueError,match='frozen'):ml._scope_shape({**scope(1),'normalization_source_block':'train-00001'})


def test_weights_and_optimizer_handoff_use_same_saved_snapshot_without_step():
    seen=[]
    weights={'artificial':torch.tensor([2.],dtype=torch.float64)};state={'artificial-momentum':torch.tensor([3.])}
    model=SimpleNamespace(load_state_dict=lambda value,strict:seen.append(('weights',value,strict)))
    opt=SimpleNamespace(load_state_dict=lambda value:seen.append(('optimizer',value)))
    ml._apply_handoff(model,opt,dict(state_dict=weights,optimizer_state_dict=state))
    assert seen[0][0]=='weights' and seen[0][1] is weights and seen[0][2] is True
    assert seen[1][0]=='optimizer' and seen[1][1] is state


def test_resume_rejects_different_block_or_phase_before_missing_state_checks():
    left=dict(schema=SCHEMA,checkpoint_version=4,training_scope=scope(1))
    for altered in [scope(0),scope(1,'post_dagger')]:
        with pytest.raises(ValueError,match='training_scope'):ml._validate_resume_checkpoint({**left,'training_scope':altered},left)


def _function(filename,name):
    tree=ast.parse((PROJECT_ROOT/'orbit_policy'/filename).read_text())
    return next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)


def test_all_routing_contains_no_final_cumulative_fit_and_test_after_loop():
    function=_function('blockwise.py','run_all')
    calls=[n for n in ast.walk(function) if isinstance(n,ast.Call)]
    assert not any(isinstance(n.func,ast.Name) and n.func.id in ('train_policies','_fit') for n in calls)
    assert not any(isinstance(n.func,ast.Attribute) and n.func.attr in ('train','dagger','_fit') for n in calls)
    val=next(n.lineno for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='collect' and any(isinstance(a,ast.Constant) and a.value=='validation-00000' for a in n.args))
    test=next(n.lineno for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='collect' and any(isinstance(a,ast.Constant) and a.value=='test-00000' for a in n.args))
    loop=next(n for n in ast.walk(function) if isinstance(n,ast.For))
    assert val<loop.lineno<=loop.end_lineno<test
    final=_function('blockwise.py','evaluate_final')
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('train_block','train_policies','_fit') for n in ast.walk(final))


def test_epoch_loop_updates_only_train_and_validates_eval_without_grad():
    source=ast.unparse(_function('ml.py','_fit'))
    assert 'model.eval()' in source and 'with torch.no_grad()' in source and 'report = validate(model, device)' in source
    assert 'mixed_position_teacher_loss' in source and 'S + h' not in source
    train=ast.unparse(_function('ml.py','train_policies'))
    assert "split='validation'" in train and "split='test'" not in train


@pytest.mark.parametrize('split',['validation','test'])
def test_nontrain_cannot_enter_teacher_search(split,monkeypatch):
    from orbit_policy import teacher
    monkeypatch.setattr(teacher,'teacher_step',lambda *a,**k:pytest.fail('nontrain reached teacher search'))
    with pytest.raises(ValueError,match='forbidden'):teacher.label_interval({},dict(split=split),None,0,None,1.,None)


def test_physics_features_losses_and_RNG_case_code_unchanged_from_v3():
    before=json.loads((PROJECT_ROOT/'_checks/blockwise_v4/source_before.json').read_text())
    unchanged={'orbit_policy/cases.py','orbit_policy/features.py','orbit_policy/models.py','orbit_policy/losses.py','orbit_policy/position_response.py','orbit_policy/search.py','orbit_policy/teacher.py','orbit_policy/native.py','orbit_policy/central_drag.py','orbit_policy/space_weather.py','orbit_policy/timing.py'}
    for item in before['files']:
        rel=item['path']
        if rel.startswith('source/') or rel.startswith('history_mlp/') or rel in unchanged:
            assert hashlib.sha256((PROJECT_ROOT/rel).read_bytes()).hexdigest()==item['sha256'],rel
