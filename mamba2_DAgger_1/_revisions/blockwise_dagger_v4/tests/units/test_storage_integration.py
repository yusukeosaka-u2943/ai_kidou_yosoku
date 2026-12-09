"""Parent contract review helpers only; no real or mock pipeline/E2E."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,importlib,json
import numpy as np
import pytest
from orbit_policy import SCHEMA,STORAGE_SCHEMA
from orbit_policy.contracts import PROJECT_ROOT
from orbit_policy import pipeline,collection,verify_saved
from orbit_policy.config import load_config
from orbit_policy.io import save_episode,load_episode,RecordWriter,fingerprint,decode_teacher_status
from orbit_policy.artifacts import ArtifactStore
from orbit_policy.checkpoints import EpisodeJournal,checkpoint_cleanup
from orbit_policy.reference_store import ReferenceStore
from test_shared_storage import episode


@pytest.fixture(autouse=True)
def no_flow(monkeypatch):
    def fail(*a,**k):raise AssertionError('FORBIDDEN stage/model/native/search in parent storage unit')
    for module,names in [('collection',['collect_case','collect_cases','generate_reference','generate_episode']),
                         ('search',['scalar_search','teacher_step']),('teacher',['label_interval']),
                         ('ml',['train_policies','_fit']),('rollout',['policy_rollout']),('evaluation',['evaluate','validate_policy'])]:
        obj=importlib.import_module('orbit_policy.'+module)
        for name in names:monkeypatch.setattr(obj,name,fail)


def test_config_load_does_not_draw_or_create_output(monkeypatch):
    monkeypatch.setattr(np.random,'default_rng',lambda *_:pytest.fail('configuration must not draw'))
    config_path=PROJECT_ROOT/'configs/production_50s.json'
    raw=json.loads(config_path.read_text());expected=(config_path.parent/raw['output_dir']).resolve();before=expected.exists()
    c=load_config(config_path)
    assert c['schema']==SCHEMA and c['storage']['schema']==STORAGE_SCHEMA
    assert c['random']['split_counts']==dict(train=200000,validation=100,test=100)
    assert c['storage']['block_cases']==2000 and c['storage']['archive_roots']=={}
    assert c['storage']['prefetch_blocks']==0 and c['duration_sec']==6000
    assert c['update_interval_sec']==50 and c['history_points']==60
    assert Path(c['output_dir']).exists()==before


def test_original_loss_model_search_and_physics_sources_unchanged():
    baseline=PROJECT_ROOT/'_checks/storage_v2_20261207/baseline'
    for name in ['losses.py','models.py','search.py','teacher.py','native.py','space_weather.py','central_drag.py']:
        assert hashlib.sha256((PROJECT_ROOT/'orbit_policy'/name).read_bytes()).digest()==hashlib.sha256((baseline/'orbit_policy'/name).read_bytes()).digest()
    before=json.loads((baseline/'configs/production_50s.json').read_text())
    after=load_config(PROJECT_ROOT/'configs/production_50s.json')
    for key in ['loss','search','model','random','space_weather']:
        assert before[key]==after[key]


def test_location_and_cache_changes_do_not_invalidate_scientific_contract(tmp_path):
    c=load_config(PROJECT_ROOT/'configs/production_50s.json');moved=deepcopy(c)
    moved['storage'].update(archive_roots={'cold':str(tmp_path/'cold')},cache_cases=1,reserve_bytes=77)
    assert pipeline.collection_contract(c)==pipeline.collection_contract(moved)
    assert pipeline.training_contract(c)==pipeline.training_contract(moved)


def test_exact_block_counts_and_no_nontrain_additional_data():
    store=SimpleNamespace(count=200200,counts=dict(train=200000,validation=100,test=100))
    assert sum(pipeline._block_expected(store,f'train-{i:05d}',0) for i in range(100))==200000
    assert pipeline._block_expected(store,'train-00099',1)==2000
    assert pipeline._block_expected(store,'validation-00000',0)==100
    assert pipeline._block_expected(store,None,1)==200000
    for block,generation in [('train-00100',0),('test-00000',1),('train-../',0)]:
        with pytest.raises(ValueError):pipeline._block_expected(store,block,generation)


def test_cli_cannot_select_training_subset_and_help_is_inert(capsys):
    from orbit_policy.__main__ import main
    from orbit_policy.storage_cli import main as storage_main
    with pytest.raises(SystemExit) as result:main(['train','--config',str(PROJECT_ROOT/'configs/production_50s.json'),'--block','train-00000','--execute'])
    assert result.value.code==2
    with pytest.raises(SystemExit) as result:storage_main(['--help'])
    assert result.value.code==0
    assert 'copy-block' in capsys.readouterr().out


def _records(e,descriptor):
    from orbit_policy.features import history_window
    for index,t in enumerate(e['decision_times']):
        target=float(e['teacher_S'][index])
        yield dict(schema=SCHEMA,case_id=e['case_id'],split='train',generation=e['generation'],t_TCG=int(t),
            history_row_index=index,history_fingerprint=fingerprint(history_window(e['features'],index,60)),
            initial_state_si=e['states'][t].tolist(),applied_S=float(e['applied_S'][index]),teacher_S=target,
            status=decode_teacher_status(e['teacher_status'][index])['status'],selected_S=target,selected_objective=0.,
            candidates=[dict(S=target,objective=0.,failed=False),dict(S=target+1.,objective=1.,failed=False)],
            attempts=2,failures=0,stop_reason='artificial fixed records; no search',reference_descriptor=descriptor)


@pytest.mark.parametrize('mode',['full','audit'])
def test_teacher_audit_full_vs_omitted_verification_is_explicit(tmp_path,mode):
    store=ArtifactStore(tmp_path,create=True);e=episode()
    saved=save_episode(tmp_path/'episode.npz',e,store=store);e=load_episode(tmp_path/'episode.npz',store=store)
    config=dict(storage=dict(teacher_record_mode=mode),search=e['teacher_search_provenance'],collection_resource_identity=e['native_identity'])
    path=tmp_path/'audit.jsonl.gz'
    with RecordWriter(path) as out:
        for row in _records(e,saved['reference_descriptor']):out(collection._teacher_audit_record(row,config,saved['reference_descriptor']))
    result=verify_saved._verify_teacher_records(path,e,details=True)
    assert result['records']==2
    assert result['full_numeric_checks']==(2 if mode=='full' else 0)
    assert result['omitted_candidate_details']==(2 if mode=='audit' else 0)


def test_cleanup_revalidates_before_deletion_and_preserves_both_journals(tmp_path,monkeypatch):
    from test_checkpoints_v2 import journal_case
    catalog,e,reference,descriptor,journal,reference_journal=journal_case(tmp_path)
    load=catalog.load;calls=[0]
    def fail_second(record):
        calls[0]+=1
        if calls[0]>1:raise FileNotFoundError('artificial archive lost after planning')
        return load(record)
    monkeypatch.setattr(catalog,'load',fail_second)
    result=checkpoint_cleanup(catalog,execute=True)
    assert not result['deleted'] and result['ineligible'] and journal.exists and reference_journal.exists


def test_variable_length_audit_text_grows_without_truncating_numeric_prefix(tmp_path):
    from test_checkpoints_v2 import shared,episode as journal_episode
    catalog,e,reference,plan,descriptor=shared(tmp_path)
    journal=EpisodeJournal(tmp_path/'journal',store=catalog.artifacts,identity=e['identity'],reference_descriptor=descriptor)
    journal.save_prefix(journal_episode(50)[0])
    texts=[str(x) for x in e['teacher_status']]
    row=json.loads(texts[1]);row['note']='long artificial diagnostic '*30;texts[1]=json.dumps(row)
    e['teacher_status']=np.array(texts,dtype=str)
    journal.save_prefix(e);loaded=journal.resume(restore_rng=False)
    np.testing.assert_array_equal(loaded['teacher_status'],e['teacher_status'])
    assert loaded['states'].dtype==np.float64 and loaded['times'].dtype==np.int64


def test_float_precision_change_rejected_without_output(tmp_path):
    e=episode('validation');e['states']=e['states'].astype(np.float32)
    with pytest.raises(ValueError,match='float64'):save_episode(tmp_path/'must_not_exist.npz',e)
    assert not (tmp_path/'must_not_exist.npz').exists()


def test_all_local_from_import_names_exist_without_executing_jobs():
    import importlib.util
    for path in (PROJECT_ROOT/'orbit_policy').glob('*.py'):
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.level:
                name=importlib.util.resolve_name('.'*node.level+(node.module or ''),'orbit_policy')
                module=importlib.import_module(name)
                for alias in node.names:assert alias.name=='*' or hasattr(module,alias.name),(path.name,name,alias.name)


def test_cached_dataset_does_not_hide_missing_shared_NRL(tmp_path):
    from orbit_policy.datasets import TeacherDataset
    from orbit_policy.features import fit_scaler
    store=ArtifactStore(tmp_path,create=True);e=episode()
    d=save_episode(tmp_path/'episode.npz',e,store=store)
    ref=dict(artifact_id=d['artifact_id'],path=str(tmp_path/'episode.npz'),sha256=d['sha256'],case_id=e['case_id'],
             generation=0,split='train',block_id=e['block_id'],rows=3,intervals=2,identity=e['identity'])
    class Catalog:
        artifacts=store
        def iter_refs(self,split=None,maximum_generation=0):
            if split in (None,'train'):yield dict(ref)
        def load(self,ref):return load_episode(store.resolve(ref['artifact_id']),store=store)
    catalog=Catalog();dataset=TeacherDataset(catalog,fit_scaler(catalog));dataset[0]
    store.resolve(d['reference_descriptor']['artifact_id']).unlink()
    with pytest.raises(FileNotFoundError):dataset[0]


def test_cached_artifact_stat_change_triggers_hash_check(tmp_path):
    import os
    store=ArtifactStore(tmp_path,create=True);path=tmp_path/'artificial.bin';path.write_bytes(b'artificial immutable bytes')
    d=store.register_file(path,'tiny_test');store.resolve(d['artifact_id'])
    stat=path.stat();raw=path.read_bytes();path.write_bytes(bytes([raw[0]^1])+raw[1:])
    os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns+1000000))
    with pytest.raises(ValueError,match='content hash'):store.resolve(d['artifact_id'],verify=False)


def test_cleanup_leaves_full_train_dataset_readable_without_generation_checkpoint(tmp_path):
    from test_checkpoints_v2 import journal_case
    from orbit_policy.datasets import TeacherDataset,CaseBatchSampler
    from orbit_policy.features import fit_scaler
    import torch
    catalog,e,reference,descriptor,journal,reference_journal=journal_case(tmp_path)
    result=checkpoint_cleanup(catalog,execute=True)
    assert result['deleted'] and not journal.exists and not reference_journal.exists
    scaler=fit_scaler(catalog);dataset=TeacherDataset(catalog,scaler)
    sampler=CaseBatchSampler(dataset,1,torch.Generator().manual_seed(11))
    assert sorted(i for batch in sampler for i in batch)==[0,1]
    assert float(dataset[0]['teacher_S'])==-2. and dataset[0]['history'].shape==(60,19)
    assert catalog.lookup(e['case_id'])['status']=='complete'


def test_compact_audit_retains_failure_summary_without_search():
    row=dict(candidates=[dict(S=-9.,failed=True,error_type='FloatingPointError',error='artificial NaN'),
                         dict(S=1.,failed=False,objective=0.)],selected_S=1.,selected_objective=0.,failures=1)
    c=dict(storage=dict(teacher_record_mode='audit'),search=dict(candidate_budget=5),collection_resource_identity='fixture')
    saved=collection._teacher_audit_record(row,c,dict(reference_id='manual-fixture'))
    assert saved['failed_candidates']==[dict(S=-9.,error_type='FloatingPointError',error='artificial NaN')]
    assert saved['attempted_S']==[-9.,1.] and 'candidates' not in saved


def test_feature_equations_and_time_grid_functions_are_unchanged():
    baseline=PROJECT_ROOT/'_checks/storage_v2_20261207/baseline/orbit_policy'
    for filename,names in [('features.py',['rtn_basis','make_features','history_window','history_reference','observe_features']),
                           ('timing.py',['history_counts','history_metadata','governing_decision_row']),
                           ('collection.py',['generate_reference','generate_episode'])]:
        old=ast.parse((baseline/filename).read_text(encoding='utf-8-sig'))
        new=ast.parse((PROJECT_ROOT/'orbit_policy'/filename).read_text(encoding='utf-8-sig'))
        for name in names:
            left=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name==name)
            right=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name==name)
            assert ast.dump(left,include_attributes=False)==ast.dump(right,include_attributes=False),name


def test_four_case_draws_match_preserved_legacy_random_rule(tmp_path):
    import importlib.util
    from orbit_policy import cases
    file=PROJECT_ROOT/'_checks/storage_v2_20261207/baseline/orbit_policy/cases.py'
    spec=importlib.util.spec_from_file_location('orbit_policy._preserved_cases_unit_only',file)
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    c=load_config(PROJECT_ROOT/'configs/mock_unit.json')
    assert sum(c['random']['split_counts'].values())==4
    old=list(previous.load_or_create_case_store(c,tmp_path/'old_rule.sqlite3',batch_size=2))
    new=list(cases.load_or_create_case_store(c,tmp_path/'new_rule.sqlite3',batch_size=2))
    for before,after in zip(old,new):
        for key in ['id','case_id','split','patch','draw_index','condition_fingerprint','seed_provenance']:
            assert before[key]==after[key],key


def test_repeated_block_archive_reuses_verified_files_without_double_space(tmp_path):
    from test_blocks_v2 import small_store
    store,records,block=small_store(tmp_path)
    store.register_root('cold',tmp_path/'cold');store.seal_block(block,expected_case_ids=['unit'])
    first=store.copy_block(block,'cold',execute=True)
    again=store.copy_block(block,'cold')
    assert first['copy_bytes']>0 and again['copy_bytes']==0 and again['required_free_bytes']==0
    assert again['reused_verified_files']==3 and not again['eligible_originals']
