"""Parent integration helper units only; never trajectory, training, or E2E."""
from pathlib import Path
from copy import deepcopy
import ast,hashlib,importlib,json
import numpy as np
import pytest
from orbit_policy import SCHEMA
from orbit_policy.contracts import PROJECT_ROOT,RAID_ROOT,RAID_NAMESPACE,SOURCE_PROJECT_ROOT,ensure_output_path
from orbit_policy.config import load_config

@pytest.fixture(autouse=True)
def no_stage(monkeypatch):
    def forbidden(*a,**k):raise AssertionError('forbidden real/mock stage in parent v3 helper')
    for module,names in [('collection',['collect_case','collect_cases','generate_reference','generate_episode']),('ml',['_fit','train_policies']),('rollout',['policy_rollout']),('evaluation',['evaluate','validate_policy'])]:
        obj=importlib.import_module('orbit_policy.'+module)
        for name in names:monkeypatch.setattr(obj,name,forbidden)


def response_episode(split='train'):
    from test_shared_storage import episode
    e=episode(split)
    if split=='train':
        budget=41;e['teacher_search_provenance'].update(algorithm='brent_unbounded_v1',candidate_budget=budget)
        e['response_schema']='position-mse-pchip-v1'
        x=np.full((2,budget),np.nan,dtype=np.float64);y=x.copy();mask=np.zeros((2,budget-1),dtype=bool)
        for j,target in enumerate(e['teacher_S']):x[j,:3]=[target-1,target,target+1];y[j,:3]=[1.,0.,1.];mask[j,:2]=True
        e.update(position_response_S=x,position_response_J_m2=y,position_response_count=np.array([3,3],dtype=np.int64),position_response_interval_valid=mask)
    return e


def test_new_config_counts_paths_loss_and_no_output_creation(monkeypatch):
    monkeypatch.setattr(np.random,'default_rng',lambda *a,**k:pytest.fail('config must not draw cases'))
    before=(RAID_NAMESPACE/'runs/production_200000_100_100').exists()
    c=load_config(PROJECT_ROOT/'configs/production_50s.json')
    assert c['schema']==SCHEMA and c['random']['split_counts']==dict(train=200000,validation=100,test=100)
    assert c['duration_sec']==6000 and c['history_points']==60 and c['update_interval_sec']==50
    assert c['native']['sampled_propagation'] and c['search']['algorithm']=='brent_unbounded_v1'
    assert Path(c['output_dir']).is_relative_to(RAID_NAMESPACE) and c['storage']['archive_roots']=={}
    assert c['loss']['alpha_e0_m']==1000. and c['loss']['position_scale_m']==1000. and c['loss']['s_scale']==1.
    assert (RAID_NAMESPACE/'runs/production_200000_100_100').exists()==before


def test_active_source_and_physical_equations_unchanged():
    before=json.loads((PROJECT_ROOT/'_checks/brent_raid_v3/source_before.json').read_text())
    for row in before['files']:
        assert hashlib.sha256((SOURCE_PROJECT_ROOT/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
    for row in before['files']:
        if row['path'].startswith('source/') or row['path'] in ['orbit_policy/models.py','orbit_policy/features.py','orbit_policy/timing.py','orbit_policy/space_weather.py','orbit_policy/central_drag.py']:
            assert hashlib.sha256((PROJECT_ROOT/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']


def test_response_save_load_and_append_resume(tmp_path):
    from orbit_policy.artifacts import ArtifactStore
    from orbit_policy.io import save_episode,load_episode
    from orbit_policy.checkpoints import EpisodeJournal,DENSE,FEATURE,DECISION
    e=response_episode();store=ArtifactStore(tmp_path,create=True)
    d=save_episode(tmp_path/'episode.npz',e,store=store)
    saved=load_episode(tmp_path/'episode.npz',store=store)
    journal=EpisodeJournal(tmp_path/'journal',store=store,identity=e['identity'],reference_descriptor=d['reference_descriptor'])
    prefix=deepcopy(e);prefix['complete']=False;prefix['teacher_generation_complete']=False;prefix['reference']=prefix['reference'][:51]
    for key in DENSE: 
        if key in prefix:prefix[key]=prefix[key][:51]
    for key in FEATURE:
        if key in prefix:prefix[key]=prefix[key][:2]
    for key in DECISION:
        if key in prefix:prefix[key]=prefix[key][:1]
    journal.save_prefix(prefix);journal.save_prefix(e);resumed=journal.resume(restore_rng=False)
    for key in ['position_response_S','position_response_J_m2','position_response_count','position_response_interval_valid']:
        np.testing.assert_array_equal(saved[key],e[key]);np.testing.assert_array_equal(resumed[key],e[key])
    assert saved['states'].dtype==np.float64 and saved['times'].dtype==np.int64


@pytest.mark.parametrize('split',['validation','test'])
def test_nontrain_has_no_response_targets_and_rejects_injection(split,tmp_path):
    from orbit_policy.io import save_episode,validate_episode
    e=response_episode(split);save_episode(tmp_path/'evaluation_data.npz',e)
    e['response_schema']='position-mse-pchip-v1'
    with pytest.raises(ValueError,match='response'):validate_episode(e)


def test_old_or_missing_response_data_rejected():
    from orbit_policy.io import validate_episode
    e=response_episode();e['schema']='orbit-policy-dagger-6000s-step50-history60x19-storage-v2'
    with pytest.raises(ValueError,match='schema'):validate_episode(e)
    e=response_episode();e.pop('position_response_J_m2')
    with pytest.raises(ValueError):validate_episode(e)


def test_capacity_includes_response_target_arrays():
    from orbit_policy.capacity import estimate
    c=load_config(PROJECT_ROOT/'configs/mock_unit.json');result=estimate(c)
    assert result['bytes_per_train_case_position_response_arrays']==(41*16+40+8)*(c['duration_sec']//50)
    assert result['training_batch_Fortran_propagations']==0


def test_unknown_write_paths_fail_and_imports_have_no_interactive_input(tmp_path):
    with pytest.raises(ValueError):ensure_output_path(SOURCE_PROJECT_ROOT/'runs/forbidden-write')
    for f in (PROJECT_ROOT/'orbit_policy').glob('*.py'):
        tree=ast.parse(f.read_text())
        assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='input' for n in ast.walk(tree)),f.name


def test_teacher_audit_fingerprint_and_response_knots_align(tmp_path):
    from orbit_policy.io import save_episode,load_episode,RecordWriter,validate_teacher_audit,fingerprint,array_fingerprint
    from orbit_policy.artifacts import ArtifactStore
    from orbit_policy.collection import _teacher_audit_record
    from orbit_policy.features import history_window
    from orbit_policy.position_response import RESPONSE_KEYS
    e=response_episode();store=ArtifactStore(tmp_path,create=True)
    saved=save_episode(tmp_path/'episode.npz',e,store=store);e=load_episode(tmp_path/'episode.npz',store=store)
    records=[];config=dict(search=e['teacher_search_provenance'],storage=dict(teacher_record_mode='full'),collection_resource_identity=e['native_identity'])
    for i,t in enumerate(e['decision_times']):
        response={key:np.asarray(e[key][i]) for key in RESPONSE_KEYS}
        row=dict(schema=SCHEMA,case_id=e['case_id'],split='train',generation=0,t_TCG=int(t),history_row_index=i,
            history_fingerprint=fingerprint(history_window(e['features'],i,60)),initial_state_si=e['states'][t].tolist(),
            applied_S=float(e['applied_S'][i]),teacher_S=float(e['teacher_S'][i]),selected_S=float(e['teacher_S'][i]),
            status=str(e['teacher_status'][i]),position_response_fingerprint=fingerprint({key:array_fingerprint(v) for key,v in response.items()}),
            candidates=[dict(S=float(x),objective=float(y),failed=False) for x,y in zip(response['position_response_S'][:3],response['position_response_J_m2'][:3])])
        records.append(_teacher_audit_record(row,config,saved['reference_descriptor']))
    path=tmp_path/'audit.jsonl.gz'
    with RecordWriter(path) as out:
        for row in records:out(row)
    d=store.register_file(path,'teacher_audit',metadata=dict(case_id=e['case_id'],generation=0,complete=True,record_mode='full'))
    assert validate_teacher_audit(e,d,store)['records']==2
    records[0]['position_response_fingerprint']='invalid'
    bad=tmp_path/'bad_audit.jsonl.gz'
    with RecordWriter(bad) as out:
        for row in records:out(row)
    d=store.register_file(bad,'teacher_audit',metadata=dict(case_id=e['case_id'],generation=0,complete=True,record_mode='full',logical_key='intentionally-bad-artificial-response'))
    with pytest.raises(ValueError,match='response fingerprint'):validate_teacher_audit(e,d,store)


def test_runtime_scratch_and_kernel_cache_are_bounded_to_explicit_namespace(tmp_path,monkeypatch):
    from orbit_policy import runtime_paths
    import os,tempfile
    namespace=tmp_path/'namespace'
    calls=[]
    monkeypatch.setattr(runtime_paths,'RAID_ROOT',tmp_path)
    monkeypatch.setattr(runtime_paths,'RAID_NAMESPACE',namespace)
    monkeypatch.setattr(runtime_paths,'validate_raid',lambda **kw:calls.append(kw))
    monkeypatch.setattr(tempfile,'tempdir',None)
    for key in ['TMPDIR','TMP','TEMP','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','CUDA_CACHE_PATH']:monkeypatch.setenv(key,'artificial-before')
    result=runtime_paths.configure_runtime_paths('tiny_fixture')
    assert calls and all(Path(value).is_relative_to(namespace) and Path(value).is_dir() for value in result.values())
    assert all(os.environ[key]==value for key,value in result.items())


def test_runtime_paths_refuse_unmounted_RAID_before_mkdir(tmp_path,monkeypatch):
    from orbit_policy import runtime_paths
    target=tmp_path/'must_not_create'
    monkeypatch.setattr(runtime_paths,'RAID_ROOT',tmp_path);monkeypatch.setattr(runtime_paths,'RAID_NAMESPACE',target)
    def fail(**kw):raise OSError('artificial unavailable RAID')
    monkeypatch.setattr(runtime_paths,'validate_raid',fail)
    with pytest.raises(OSError,match='unavailable'):runtime_paths.configure_runtime_paths('fixture')
    assert not target.exists()
