"""Scope/progress/summary helpers and inert CLI routing only; no workflow/E2E."""
from pathlib import Path
from types import SimpleNamespace
import ast,importlib,json
import pytest
from orbit_policy import SCHEMA,blockwise as bw
from orbit_policy.io import fingerprint,write_json,sha256

@pytest.fixture(autouse=True)
def no_jobs(monkeypatch):
    def forbidden(*a,**k):raise AssertionError('FORBIDDEN computation/model/stage/E2E in orchestration units')
    for name,entries in [('collection',['collect_case','collect_cases','generate_reference','generate_episode']),
                         ('ml',['_fit','train_policies','PolicyPredictor']),('search',['scalar_search','teacher_step']),
                         ('rollout',['policy_rollout']),('evaluation',['evaluate','validate_policy'])]:
        obj=importlib.import_module('orbit_policy.'+name)
        for entry in entries:monkeypatch.setattr(obj,entry,forbidden)


def store(n=4000):
    return SimpleNamespace(counts=dict(train=n,validation=100,test=100),
        block_ids=lambda split:tuple(f'train-{i:05d}' for i in range((n+1999)//2000)))


def pure_paths(tmp_path,monkeypatch):
    pipe=SimpleNamespace(root=lambda config:tmp_path,source_hashes=lambda:{'fixture':'source'})
    monkeypatch.setattr(bw,'_pipeline',lambda:pipe)
    monkeypatch.setattr(bw,'_scientific_contract',lambda config:dict(mode='artificial-current-block'))
    return pipe


def artificial_summary(config,case_store,block_id,phase):
    scope=bw.training_scope(case_store,block_id,phase);directory=bw.phase_directory(config,block_id,phase)
    (directory/'mamba2').mkdir(parents=True)
    for name in ['mamba2/best.pt','mamba2/last.pt','scaler.json']:(directory/name).write_bytes(('artificial:'+name).encode())
    result=dict(mamba2=str(directory/'mamba2/best.pt'),scaler_path=str(directory/'scaler.json'),
                models=dict(mamba2=dict(last_checkpoint_path=str(directory/'mamba2/last.pt'))),training_scope=scope)
    previous=None
    if scope['previous_block'] is not None:
        earlier=bw.load_phase(config,case_store,scope['previous_block'],scope['previous_phase'])
        previous=bw._previous_link(config,earlier)
    value=dict(schema=SCHEMA,status='complete',block_id=block_id,phase=phase,training_scope=scope,
        policy_result=result,contract_fingerprint=fingerprint(bw._scientific_contract(config)),source_sha256=bw._pipeline().source_hashes(),
        checkpoint_sha256=bw._checked_policy_files(result,directory),previous=previous)
    value['summary_fingerprint']=fingerprint(value)
    write_json(directory/'phase_summary.json',value)
    return value


def test_phase_scope_handoff_is_only_previous_post_or_same_initial():
    s=store()
    first=bw.training_scope(s,'train-00000','initial');post=bw.training_scope(s,'train-00000','post_dagger')
    second=bw.training_scope(s,'train-00001','initial')
    assert first['previous_block'] is None and first['normalization_source_block']=='train-00000'
    assert (post['previous_block'],post['previous_phase'])==('train-00000','initial')
    assert (second['previous_block'],second['previous_phase'])==('train-00000','post_dagger')
    assert second['block_id']=='train-00001' and second['mode']=='current_block_only'


@pytest.mark.parametrize('block,phase',[('test-00000','initial'),('train-00002','initial'),('train-../','initial'),('train-00000','all_data')])
def test_bad_scope_or_unknown_block_fails(block,phase):
    with pytest.raises(ValueError):bw.training_scope(store(),block,phase)


def test_completed_phase_hashes_and_predecessor_chain_are_checked(tmp_path,monkeypatch):
    pure_paths(tmp_path,monkeypatch);s=store();config={}
    a=artificial_summary(config,s,'train-00000','initial')
    p=artificial_summary(config,s,'train-00000','post_dagger')
    b=artificial_summary(config,s,'train-00001','initial')
    loaded=bw.load_phase(config,s,'train-00001','initial')
    assert loaded['previous']['checkpoint_path']==p['policy_result']['mamba2']
    Path(p['policy_result']['mamba2']).write_bytes(b'corrupt artificial checkpoint')
    with pytest.raises(ValueError,match='predecessor'):bw.load_phase(config,s,'train-00001','initial')


def test_old_or_wrong_phase_contract_rejected(tmp_path,monkeypatch):
    pure_paths(tmp_path,monkeypatch);s=store();value=artificial_summary({},s,'train-00000','initial')
    value['training_scope']['block_id']='train-00001'
    value['summary_fingerprint']=fingerprint({k:v for k,v in value.items() if k!='summary_fingerprint'})
    write_json(bw._phase_path({},'train-00000','initial'),value)
    with pytest.raises(ValueError,match='contract'):bw.load_phase({},s,'train-00000','initial')


def test_progress_order_atomic_duplicate_and_no_stage_jump(tmp_path,monkeypatch):
    pure_paths(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='order'):bw.record_progress({},'train-00000','post_dagger_training')
    assert not (tmp_path/'blockwise_progress.json').exists()
    a=bw.record_progress({},'train-00000','initial_collection')
    b=bw.record_progress({},'train-00000','initial_collection')
    assert a==b and len(b['completed_stages'])==1
    with pytest.raises(ValueError,match='order'):bw.record_progress({},'train-00000','dagger_collection')
    assert len(json.loads((tmp_path/'blockwise_progress.json').read_text())['completed_stages'])==1


def test_progress_contract_corruption_does_not_advance(tmp_path,monkeypatch):
    pure_paths(tmp_path,monkeypatch);bw.record_progress({},'train-00000','initial_collection')
    file=tmp_path/'blockwise_progress.json';value=json.loads(file.read_text());value['completed_stages']=[];file.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='content'):bw.record_progress({},'train-00000','initial_training')


def test_owned_lock_never_removes_existing_or_replacement_file(tmp_path):
    lock=tmp_path/'fixture.lock';lock.write_text('foreign')
    with pytest.raises(FileExistsError):
        with bw._owned_lock(tmp_path,'fixture.lock'):pytest.fail('must not enter')
    assert lock.read_text()=='foreign'
    lock.unlink()
    with pytest.raises(RuntimeError,match='replaced'):
        with bw._owned_lock(tmp_path,'fixture.lock'):
            lock.unlink();lock.write_text('replacement foreign inode')
    assert lock.read_text()=='replacement foreign inode'


def test_training_requires_validation_not_test_by_static_call_graph():
    source=Path(bw.__file__).read_text();tree=ast.parse(source)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_block')
    checks=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='ensure_split_complete']
    assert len(checks)==1 and isinstance(checks[0].args[-1],ast.Constant) and checks[0].args[-1].value=='validation'
    assert '_require_collections' not in ast.get_source_segment(source,fn)
    assert 'BlockCatalogView(catalog,block_id,maximum)' in ast.get_source_segment(source,fn)


def test_run_all_order_has_no_final_cumulative_training_static_only():
    source=Path(bw.__file__).read_text();tree=ast.parse(source)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_all')
    text=ast.get_source_segment(source,fn)
    assert text.index("pipe.collect(config,'validation-00000')")<text.index('for block in _train_blocks(store)')<text.index("pipe.collect(config,'test-00000')")<text.index('evaluate_final(config)')
    assert 'train_policies' not in text and 'train_block(' not in text
    final=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_final')
    finaltext=ast.get_source_segment(source,final)
    assert "blocks[-1],'post_dagger'" in finaltext and 'train_policies' not in finaltext


def test_cli_requires_explicit_block_and_routes_only_block_learning(monkeypatch,capsys):
    from orbit_policy import config as cfg
    from orbit_policy.__main__ import main
    monkeypatch.setattr(cfg,'load_config',lambda path:{'artificial':True})
    with pytest.raises(SystemExit) as err:main(['train','--config','inert.json','--execute'])
    assert err.value.code==2
    calls=[]
    monkeypatch.setattr(bw,'train_block',lambda c,b,p:calls.append((b,p)) or dict(status='artificial'))
    main(['train','--config','inert.json','--block','train-00001','--phase','post_dagger','--execute'])
    assert calls==[('train-00001','post_dagger')]
    with pytest.raises(SystemExit):main(['train','--config','inert.json','--block','train-00000','--phase','initial','--generation','1','--execute'])


def test_retired_missing_phase_does_not_invoke_fit(tmp_path,monkeypatch):
    pipe=pure_paths(tmp_path,monkeypatch);s=store();future=bw._phase_path({},'train-00001','initial');future.parent.mkdir(parents=True);future.write_text('{}')
    monkeypatch.setattr(bw,'_context',lambda config:(pipe,s,object()))
    from orbit_policy import config as cfg
    monkeypatch.setattr(cfg,'require_training_choices',lambda config:None)
    with pytest.raises(ValueError,match='retired'):bw.train_block({},'train-00000','initial')


def test_cli_help_does_not_load_configuration_or_start_jobs(monkeypatch,capsys):
    from orbit_policy import config as cfg
    from orbit_policy.__main__ import main
    monkeypatch.setattr(cfg,'load_config',lambda *a:pytest.fail('help must not load configuration'))
    with pytest.raises(SystemExit) as err:main(['--help'])
    assert err.value.code==0 and 'run-all' in capsys.readouterr().out
