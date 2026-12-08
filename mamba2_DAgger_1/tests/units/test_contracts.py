"""Parent integration contracts on tiny arrays/files; no stage or native job."""
from copy import deepcopy
from pathlib import Path
import ast
import importlib
import numpy as np
import pytest
from orbit_policy import SCHEMA, pipeline
from orbit_policy.capacity import estimate
from orbit_policy.config import load_config, require_training_choices
from orbit_policy.contracts import PROJECT_ROOT, ensure_output_path
from orbit_policy.io import save_episode,load_episode,sha256,validate_episode
from orbit_policy.storage import EpisodeCatalog
from orbit_policy.timing import Grid,history_metadata,governing_decision_row


def tiny_episode(split='validation',role='collection'):
    states=np.repeat(np.array([[7e6,0.,0.,0.,7500.,0.]]),101,axis=0)
    features=np.zeros((3,19));features[:,13]=1.
    return dict(schema=SCHEMA,id='parent_fixture',case_id='parent_fixture',case={'id':'parent_fixture','split':split,'split_index':0,'block_id':split+'-00000','patch':{'utc_start':'2024-01-01T00:00:00Z','utc_end':'2024-01-01T00:01:41Z'}},
        split=split,generation=0,complete=True,identity='tiny',block_id=split+'-00000',native_identity='parent_mock_only',collection_kind='initial_s1',policy_identity=None,data_role=role,
        duration_sec=100,update_interval_sec=50,feature_interval_sec=50,position_sample_interval_sec=1,history_startup='repeat_initial_v1',
        times=np.arange(101),states=states,reference=states.copy(),features=features,
        feature_times=np.array([0,50,100]),decision_times=np.array([0,50]),applied_S=np.ones(2),
        history_valid_points=np.array([1,2,3]),history_padded_points=np.array([59,58,57]))


def test_production_load_is_pure_explicit_counts_and_grid(monkeypatch):
    monkeypatch.setattr(np.random,'default_rng',lambda *_:pytest.fail('configuration must not draw'))
    c=load_config(PROJECT_ROOT/'configs/production_50s.json')
    assert c['random']['split_counts']==dict(train=200000,validation=100,test=100)
    g=Grid(c['duration_sec']);assert g.interval_count==120
    np.testing.assert_array_equal(g.decision_times,np.arange(0,6000,50))
    assert g.feature_times[-1]==6000 and len(g.feature_times)==121 and len(g.sample_times)==6001
    assert history_metadata(59)==dict(first_TCG=0,last_TCG=2950,valid_points=60,padded_points=0,interval_sec=50,startup='repeat_initial_v1')
    assert history_metadata(0)['padded_points']==59
    assert governing_decision_row(2950)==58 and governing_decision_row(2951)==59 and governing_decision_row(6000)==119
    assert c['loss']['mode']=='teacher_regression_weighted'


def test_unknown_old_settings_and_source_output_rejected():
    with pytest.raises(ValueError):ensure_output_path(PROJECT_ROOT.parent/'mamba2_2/runs/forbidden')
    with pytest.raises(ValueError):ensure_output_path(PROJECT_ROOT)
    with pytest.raises(ValueError):Grid(6001)
    e=tiny_episode();e['schema']='old-1s-schema'
    with pytest.raises(ValueError):validate_episode(e)
    e=tiny_episode();e['actions']=np.ones(2)
    with pytest.raises(ValueError):validate_episode(e)


def test_teacher_free_validation_and_train_eval_persist(tmp_path):
    for split,role in [('validation','collection'),('test','collection'),('train','evaluation')]:
        e=tiny_episode(split,role);path=tmp_path/(split+'.npz');save_episode(path,e)
        assert not any(k.startswith('teacher_') for k in load_episode(path))
        e['teacher_S']=np.ones(2)
        with pytest.raises(ValueError):validate_episode(e)
    with pytest.raises(ValueError):validate_episode(tiny_episode('train','collection'))


def test_catalog_failure_restart_and_case_split_immutability(tmp_path):
    cat=EpisodeCatalog(tmp_path,create=True)
    cat.set_progress('parent_fixture','validation',0,'running',0)
    cat.set_progress('parent_fixture','validation',0,'failed',50,error='artificial unit interruption')
    assert EpisodeCatalog(tmp_path).lookup('parent_fixture')['status']=='failed'
    cat.set_progress('parent_fixture','validation',0,'running',50)
    path=tmp_path/'episode.npz';save_episode(path,tiny_episode())
    row=dict(case_id='parent_fixture',split='validation',generation=0,path=str(path),sha256=sha256(path),rows=3,intervals=2,identity='tiny',native_identity='parent_mock_only',collection_kind='initial_s1')
    cat.register(row);cat.register(row)
    assert cat.count(split='validation',generation=0)==1 and cat.lookup('parent_fixture')['t_TCG']==100
    with pytest.raises(ValueError):cat.set_progress('parent_fixture','train',0,'running',0)
    with pytest.raises(ValueError):cat.set_progress('other','test',1,'running',0)
    with pytest.raises(ValueError):cat.set_progress('parent_fixture','validation',0,'failed',100)


def test_collection_loss_identity_separation_and_native_cache():
    c=load_config(PROJECT_ROOT/'configs/production_50s.json');changed=deepcopy(c)
    changed['loss']['position_scale_m']=7.
    changed['native']['verified_resource_hashes']={'tiny':{'stat':[1,2,3,4]}}
    assert pipeline.collection_contract(c)==pipeline.collection_contract(changed)
    assert pipeline.training_contract(c)!=pipeline.training_contract(changed)


def test_capacity_is_arithmetic_only():
    c=load_config(PROJECT_ROOT/'configs/production_50s.json');out=estimate(c,200.)
    assert out['total_cases']==200200 and out['train_labels_per_generation']==24000000
    assert out['max_teacher_candidate_endpoints_per_generation']==49200000000
    assert out['validation_endpoints_per_epoch']==600000 and out['training_batch_Fortran_propagations']==0
    assert out['bytes_per_case_numeric_arrays']==647320


def test_cli_inspect_and_help_cannot_launch(capsys):
    from orbit_policy.__main__ import main
    with pytest.raises(SystemExit) as end:main(['--help'])
    assert end.value.code==0
    main(['inspect','--config',str(PROJECT_ROOT/'configs/production_50s.json')])
    assert '"decisions": 120' in capsys.readouterr().out
    with pytest.raises(SystemExit) as end:main(['collect','--config',str(PROJECT_ROOT/'configs/production_50s.json')])
    assert end.value.code==2


def test_training_has_no_native_fd_and_evaluation_receives_policy_result():
    for name in ['ml','losses','datasets','features']:
        source=(PROJECT_ROOT/'orbit_policy'/(name+'.py')).read_text(encoding='utf-8-sig')
        tree=ast.parse(source)
        imports=[node.module or '' for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)]
        assert not any(item.endswith(('native','position_loss','teacher','search')) for item in imports)
    source=Path(pipeline.__file__).read_text()
    function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
    assert "summary['policy_result']" in ast.get_source_segment(source,function)


def test_coverage_receipt_belongs_to_persisted_case_store(monkeypatch):
    from types import SimpleNamespace
    store=SimpleNamespace(identity='tiny-frozen',count=4,counts=dict(train=2,validation=1,test=1))
    c=load_config(PROJECT_ROOT/'configs/mock_unit.json')
    report=dict(schema=SCHEMA,store_identity=store.identity,case_count=4,counts=store.counts,all_cases_ready=True)
    monkeypatch.setattr(pipeline,'read_json',lambda *_:report)
    assert pipeline._ready(c,store) is report
    for key,bad in [('store_identity','other'),('case_count',5),('counts',dict(train=1,validation=2,test=1))]:
        original=report[key];report[key]=bad
        with pytest.raises(ValueError,match='coverage report'):pipeline._ready(c,store)
        report[key]=original


def test_persisted_case_store_count_validator_is_pure():
    from types import SimpleNamespace
    from orbit_policy.cases import sampling_contract,validate_case_store
    from orbit_policy.io import fingerprint
    c=load_config(PROJECT_ROOT/'configs/production_50s.json');contract=sampling_contract(c)
    store=SimpleNamespace(contract=contract,identity=fingerprint(contract),count=200200,
        counts=dict(train=200000,validation=100,test=100),complete=True)
    assert validate_case_store(c,store) is store
    store.count+=1
    with pytest.raises(ValueError,match='counts'):validate_case_store(c,store)
    store.count-=1;store.complete=False
    with pytest.raises(ValueError,match='incomplete'):validate_case_store(c,store)


def test_all_local_from_import_names_exist_without_running_entrypoints():
    import importlib.util
    for path in (PROJECT_ROOT/'orbit_policy').glob('*.py'):
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.level:
                target=importlib.util.resolve_name('.'*node.level+(node.module or ''),'orbit_policy')
                module=importlib.import_module(target)
                for alias in node.names:
                    assert alias.name=='*' or hasattr(module,alias.name),(path.name,target,alias.name)
