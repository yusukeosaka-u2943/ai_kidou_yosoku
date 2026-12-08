"""Isolated artificial persistence helpers only; no collection/native/E2E.

Arrays are hand-written; no teacher objective or orbit is calculated. All stage
entry points are trapped in addition to central process/native guards. Cleanup
execution is restricted to pytest's fresh _checks/tmp fixture files.
"""
from copy import deepcopy
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from orbit_policy import SCHEMA
from orbit_policy import checkpoints,collection
from orbit_policy.blocks import case_directory
from orbit_policy.checkpoints import EpisodeJournal,ReferenceJournal,checkpoint_cleanup
from orbit_policy.features import history_window
from orbit_policy.io import RecordWriter,fingerprint,load_episode,save_episode,sha256
from orbit_policy.reference_store import ReferenceStore
from orbit_policy.storage import EpisodeCatalog


@pytest.fixture(autouse=True)
def no_stage(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError("FORBIDDEN collection/teacher/model/evaluation in journal unit")
    for module,names in [('orbit_policy.collection',['collect_case','collect_cases','generate_reference','generate_episode']),
        ('orbit_policy.teacher',['label_interval']),('orbit_policy.search',['scalar_search','teacher_step']),
        ('orbit_policy.rollout',['policy_rollout']),('orbit_policy.evaluation',['evaluate','validate_policy']),
        ('orbit_policy.ml',['train_policies'])]:
        for name in names:monkeypatch.setattr(importlib.import_module(module),name,forbidden)


def episode(end=100,split='train',generation=0):
    case=dict(id='journal_fixture',split=split,split_index=0,block_id=f'{split}-00000',
              patch=dict(utc_start='2024-01-01T00:00:00Z',utc_end='2024-01-01T00:01:41Z'))
    initial=np.array([7e6,0.,0.,0.,7500.,0.],dtype=np.float64)
    reference=np.repeat(initial[None],101,axis=0)
    states=reference[:end+1].copy();states[:,0]+=np.arange(end+1)
    k=end//50;values=np.zeros((k+1,19),dtype=np.float64);values[:,13]=1.
    e=dict(schema=SCHEMA,id=case['id'],case_id=case['id'],case=case,split=split,generation=generation,
           data_role='collection',complete=end==100,duration_sec=100,update_interval_sec=50,
           feature_interval_sec=50,position_sample_interval_sec=1,history_startup='repeat_initial_v1',
           collection_kind='initial_s1' if generation==0 else 'self_rollout',policy_identity=None if generation==0 else 'fixed-best-fixture',
           identity=fingerprint(dict(case=case,generation=generation)),native_identity='fixture-resources',
           reference_identity=fingerprint(reference),provenance=dict(fixture=True),
           times=np.arange(end+1,dtype=np.int64),states=states,reference=reference[:end+1].copy(),
           feature_times=np.arange(0,end+1,50,dtype=np.int64),features=values,
           decision_times=np.arange(0,end,50,dtype=np.int64),applied_S=np.ones(k,dtype=np.float64),
           history_valid_points=np.arange(1,k+2,dtype=np.int64),history_padded_points=59-np.arange(k+1,dtype=np.int64),
           feature_audits=[dict(t_TCG=t,artificial_fixture=True) for t in range(0,end+1,50)],
           t_TCG=end,S_previous=1.,performance=dict(native_calls=k,request_seconds=k*.01,wall_seconds=k*.02))
    if split=='train':
        e.update(teacher_S=np.array([-2.,3.],dtype=np.float64)[:k],teacher_valid=np.ones(k,dtype=bool),
                 teacher_identifiable=np.ones(k,dtype=bool),teacher_generation_complete=end==100,
                 teacher_status=np.array([json.dumps(dict(status='converged',valid=True,failures=0))]*k,dtype=str),
                 teacher_search_provenance=dict(candidate_budget=5),teacher_row_counts=dict(total=k,valid=k))
    return e,reference


def shared(tmp_path,split='train',generation=0):
    cat=EpisodeCatalog(tmp_path,create=True)
    e,reference=episode(split=split,generation=generation)
    plan=dict(schema=SCHEMA,case=e['case'],duration_sec=100,resource_identity='fixture-resources',model='nrlmsis2.1')
    descriptor=ReferenceStore(cat.artifacts).put(e['case'],reference,provenance=plan,block_id=f'{split}-00000')
    return cat,e,reference,plan,descriptor


def journal_case(tmp_path):
    cat,e,reference,plan,descriptor=shared(tmp_path)
    directory=case_directory(tmp_path,e['case'],0);directory.mkdir(parents=True,exist_ok=True)
    journal=EpisodeJournal(directory/'_resume/episode',store=cat.artifacts,identity=e['identity'],reference_descriptor=descriptor)
    for end in (50,100):journal.save_prefix(episode(end)[0])
    refjournal=ReferenceJournal(directory/'_resume/reference',plan=plan)
    for end in (50,100):
        refjournal.save_prefix(dict(schema=SCHEMA,case_id=e['case_id'],signature='fixed-ref-signature',model='nrlmsis2.1',
                                   t_TCG=end,complete=end==100,reference=reference[:end+1]))
    audit=directory/'candidates.jsonl.gz'
    with RecordWriter(audit) as out:
        for i,t in enumerate(e['decision_times']):
            out(dict(schema=SCHEMA,case_id=e['case_id'],split='train',generation=0,t_TCG=int(t),history_row_index=i,
                history_fingerprint=fingerprint(history_window(e['features'],i)),initial_state_si=e['states'][t].tolist(),
                applied_S=1.,teacher_S=float(e['teacher_S'][i]),record_mode='full',candidate_details_omitted=False,
                status='converged',selected_S=float(e['teacher_S'][i]),selected_objective=0.,candidates=[],
                reference_descriptor=descriptor,physical_resource_identity=e['native_identity'],
                algorithm=dict(name='ARTIFICIAL_FIXED_AUDIT',version='unit',determinism='fixed artificial values; no search',
                               settings=e['teacher_search_provenance'],source_sha256={'fixture':'0'*64})))
    e['teacher_audit']=cat.artifacts.register_file(audit,'teacher_audit',block_id='train-00000',
        metadata=dict(logical_key='journal-fixture-audit',case_id=e['case_id'],generation=0,complete=True))
    e['reference_descriptor']=descriptor;e['block_id']='train-00000'
    path=directory/'episode.npz'
    artifact=save_episode(path,e,store=cat.artifacts,reference_descriptor=descriptor)
    record=dict(case_id=e['case_id'],split='train',generation=0,path=str(path),artifact_id=artifact['artifact_id'],
        sha256=sha256(path),rows=3,intervals=2,identity=e['identity'],native_identity=e['native_identity'],
        collection_kind='initial_s1',reference_descriptor=descriptor,teacher_audit=e['teacher_audit'],block_id='train-00000')
    cat.register(record)
    return cat,e,reference,descriptor,journal,refjournal


def test_append_pack_preserves_prefix_and_keeps_three_files(tmp_path):
    cat,e,reference,plan,descriptor=shared(tmp_path)
    journal=EpisodeJournal(tmp_path/'journal',store=cat.artifacts,identity=e['identity'],reference_descriptor=descriptor)
    first=journal.save_prefix(episode(50)[0]);prefix=journal.pack_path.read_bytes()
    assert len(list(journal.directory.iterdir()))==3
    last=journal.save_prefix(e)
    assert journal.pack_path.read_bytes().startswith(prefix) and last['chunks'][1]['offset']==first['committed_end']
    assert len(list(journal.directory.iterdir()))==3 and not list(journal.directory.glob('*.npz'))
    restored=journal.resume(restore_rng=False)
    for key in checkpoints.DENSE|checkpoints.FEATURE|checkpoints.DECISION:
        if key in e:assert checkpoints._same_array(restored[key],e[key])
    assert restored['states'].dtype==np.float64 and restored['times'].dtype==np.int64
    header,_,_,_=journal._load()
    for frame in [header['initial'],*last['chunks']]:
        data,_=journal._read_frame(frame)
        assert 'reference' not in data and 'reference_states' not in data


def test_failed_cursor_commit_excludes_tail_then_restarts_exactly(tmp_path,monkeypatch):
    cat,e,reference,plan,descriptor=shared(tmp_path)
    journal=EpisodeJournal(tmp_path/'journal',store=cat.artifacts,identity=e['identity'],reference_descriptor=descriptor)
    first=journal.save_prefix(episode(50)[0]);write=checkpoints.write_json
    def fail(path,value):
        if Path(path)==journal.cursor_path and value.get('t_TCG')==100:raise OSError('artificial cursor interruption')
        return write(path,value)
    monkeypatch.setattr(checkpoints,'write_json',fail)
    with pytest.raises(OSError,match='cursor interruption'):journal.save_prefix(e)
    assert journal.pack_path.stat().st_size>first['committed_end']
    assert len(journal.resume(restore_rng=False)['times'])==51
    monkeypatch.setattr(checkpoints,'write_json',write)
    resumed=journal.save_prefix(e)
    assert resumed['recovery_events'][-1]['action']=='rollback_uncommitted_owned_pack_tail'
    assert np.array_equal(journal.resume(restore_rng=False)['states'],e['states'])


def test_changed_committed_prefix_and_identity_rejected(tmp_path):
    cat,e,reference,plan,descriptor=shared(tmp_path)
    j=EpisodeJournal(tmp_path/'journal',store=cat.artifacts,identity=e['identity'],reference_descriptor=descriptor)
    j.save_prefix(episode(50)[0]);changed=deepcopy(e);changed['states'][1,0]+=1.
    with pytest.raises(ValueError,match='prefix changed'):j.save_prefix(changed)
    with pytest.raises(ValueError,match='identity differs'):
        EpisodeJournal(j.directory,store=cat.artifacts,identity='other',reference_descriptor=descriptor).resume()


def test_corrupt_frame_and_missing_reference_fail_without_substitution(tmp_path):
    cat,e,reference,plan,descriptor=shared(tmp_path)
    j=EpisodeJournal(tmp_path/'journal',store=cat.artifacts,identity=e['identity'],reference_descriptor=descriptor)
    cursor=j.save_prefix(e)
    with j.pack_path.open('r+b') as handle:
        handle.seek(cursor['chunks'][0]['offset']+1);byte=handle.read(1);handle.seek(-1,1);handle.write(bytes([byte[0]^1]))
    with pytest.raises(ValueError,match='hash mismatch'):j.resume(restore_rng=False)
    # Fresh helper journal, then only its artificial shared reference is removed.
    clean=EpisodeJournal(tmp_path/'fresh',store=cat.artifacts,identity=e['identity'],reference_descriptor=descriptor);clean.save_prefix(e)
    cat.artifacts.resolve(descriptor['artifact_id']).unlink()
    with pytest.raises((ValueError,OSError)):clean.resume(restore_rng=False)


def test_reference_pack_resumes_bitwise_and_checks_changed_plan(tmp_path):
    _,e,reference,plan,_=shared(tmp_path)
    journal=ReferenceJournal(tmp_path/'reference_journal',plan=plan)
    for end in (50,100):
        journal.save_prefix(dict(schema=SCHEMA,case_id=e['case_id'],signature='fake-ref',t_TCG=end,complete=end==100,
                                 reference=reference[:end+1],model='nrlmsis2.1'))
    restored=journal.resume(restore_rng=False)
    assert restored['complete'] and np.array_equal(restored['reference'],reference)
    assert len(list(journal.directory.iterdir()))==3
    with pytest.raises(ValueError,match='identity differs'):
        ReferenceJournal(journal.directory,plan={**plan,'resource_identity':'different'}).resume()


def test_cleanup_dry_run_and_fixture_execution_preserve_completed_data(tmp_path):
    cat,e,reference,descriptor,journal,refjournal=journal_case(tmp_path)
    protected=tmp_path/'models/000/mamba2/last.pt';protected.parent.mkdir(parents=True);protected.write_bytes(b'inert helper checkpoint')
    original=sha256(cat.artifacts.resolve(e['teacher_audit']['artifact_id']))
    report=checkpoint_cleanup(cat)
    assert report['dry_run'] and len(report['eligible'])==6 and report['bytes_reclaimable']>0
    assert journal.exists and refjournal.exists and not report['deleted']
    applied=checkpoint_cleanup(cat,execute=True)
    assert len(applied['deleted'])==6 and not journal.exists and not refjournal.exists
    loaded=cat.load(cat.lookup(e['case_id']))
    assert np.array_equal(loaded['reference'],reference) and np.array_equal(loaded['states'],e['states'])
    assert sha256(cat.artifacts.resolve(e['teacher_audit']['artifact_id']))==original and protected.read_bytes()==b'inert helper checkpoint'
    assert checkpoint_cleanup(cat)['eligible']==[]


@pytest.mark.parametrize('damage',['audit','reference','catalog'])
def test_cleanup_rejects_missing_or_changed_required_data(tmp_path,monkeypatch,damage):
    cat,e,reference,descriptor,journal,refjournal=journal_case(tmp_path)
    if damage=='audit':cat.artifacts.resolve(e['teacher_audit']['artifact_id']).unlink()
    elif damage=='reference':
        path=cat.artifacts.resolve(descriptor['artifact_id']);path.write_bytes(path.read_bytes()+b'changed')
    else:
        def corrupt(record):raise ValueError('catalog episode hash mismatch')
        monkeypatch.setattr(cat,'load',corrupt)
    report=checkpoint_cleanup(cat,execute=True)
    assert not report['eligible'] and report['ineligible'] and not report['deleted']
    assert journal.exists and refjournal.exists


def test_cleanup_never_targets_unfinished_case(tmp_path):
    cat,e,reference,plan,descriptor=shared(tmp_path)
    directory=case_directory(tmp_path,e['case'],0)
    j=EpisodeJournal(directory/'_resume/episode',store=cat.artifacts,identity=e['identity'],reference_descriptor=descriptor)
    j.save_prefix(episode(50)[0]);cat.set_progress(e['case_id'],'train',0,'running',50)
    assert checkpoint_cleanup(cat)['eligible']==[] and j.exists


def test_teacher_audit_mode_marks_omitted_details_without_search(monkeypatch):
    row=dict(candidates=[dict(S=-2.,objective=0.,failed=False)],selected_S=-2.,selected_objective=0.,
             status='budget_limited',attempts=1,failures=0,t_TCG=0)
    config=dict(storage=dict(teacher_record_mode='audit'),search=dict(candidate_budget=5),collection_resource_identity='fixture')
    compact=collection._teacher_audit_record(row,config,dict(reference_id='fake-only'))
    assert compact['candidate_details_omitted'] and 'candidates' not in compact
    assert compact['attempted_S']==[-2.] and compact['candidate_details_sha256']==fingerprint(row['candidates'])
    assert compact['algorithm']['determinism'].startswith('deterministic')
    config['storage']['teacher_record_mode']='full'
    full=collection._teacher_audit_record(row,config,dict(reference_id='fake-only'))
    assert not full['candidate_details_omitted'] and full['candidates']==row['candidates']
