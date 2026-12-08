"""Tiny immutable-array/catalog units only; no trajectory/native/job entry."""
from copy import deepcopy
from pathlib import Path
import importlib,json,sqlite3
import numpy as np
import pytest
from orbit_policy import SCHEMA,STORAGE_SCHEMA,LEGACY_SCHEMA
from orbit_policy.artifacts import ArtifactStore
from orbit_policy.reference_store import ReferenceStore,decode_reference_times
from orbit_policy.io import save_episode,load_episode,load_legacy_episode,array_fingerprint,sha256,atomic_npz,find_episode,fingerprint
from orbit_policy.storage import EpisodeCatalog


@pytest.fixture(autouse=True)
def extra_no_jobs(monkeypatch):
    def forbidden(*a,**k):raise AssertionError('FORBIDDEN real process/collection/training/evaluation/teacher in storage unit')
    for module,names in [('collection',['collect_case','collect_cases','generate_episode','generate_reference']),
                         ('teacher',['label_interval']),('search',['teacher_step','scalar_search']),
                         ('evaluation',['evaluate','validate_policy']),('rollout',['policy_rollout'])]:
        obj=importlib.import_module('orbit_policy.'+module)
        for name in names:monkeypatch.setattr(obj,name,forbidden)


def case(split='train'):
    return dict(id='storage_fixture',split=split,split_index=0,block_id=split+'-00000',
                patch=dict(utc_start='2024-01-01T00:00:00Z',utc_end='2024-01-01T00:01:41Z'))


def episode(split='train',generation=0):
    c=case(split);ref=np.repeat(np.array([[7e6,0.,0.,0.,7500.,0.]],dtype=np.float64),101,axis=0)
    ref[:,0]+=np.arange(101)*.001
    states=ref.copy();states[1:,0]+=.01
    features=np.zeros((3,19),dtype=np.float64)
    applied=np.array([1.,1.] if generation==0 else [-2.,0.],dtype=np.float64)
    features[:,13]=np.r_[1.,applied]
    e=dict(schema=SCHEMA,id=c['id'],case_id=c['id'],case=c,split=split,generation=generation,
        block_id=c['block_id'],complete=True,identity='fixture-g'+str(generation),native_identity='artificial-same-physics',
        collection_resource_identity='artificial-same-physics',collection_kind='initial_s1' if generation==0 else 'self_rollout',
        policy_identity=None if generation==0 else 'frozen-test-only',data_role='collection',duration_sec=100,
        update_interval_sec=50,feature_interval_sec=50,position_sample_interval_sec=1,history_startup='repeat_initial_v1',
        times=np.arange(101,dtype=np.int64),states=states,reference=ref,features=features,
        feature_times=np.array([0,50,100],dtype=np.int64),decision_times=np.array([0,50],dtype=np.int64),
        applied_S=applied,history_valid_points=np.array([1,2,3],dtype=np.int64),history_padded_points=np.array([59,58,57],dtype=np.int64))
    if split=='train':e.update(teacher_search_provenance=dict(candidate_budget=5,horizon_sec=50),teacher_S=np.array([-7.,3.]),teacher_valid=np.ones(2,dtype=bool),
        teacher_identifiable=np.ones(2,dtype=bool),teacher_status=np.array(['converged','budget_limited']),teacher_generation_complete=True)
    return e


def provenance():return dict(duration_sec=100,resource_identity='artificial-same-physics',model='nrlmsis2.1')


def test_initial_and_dagger_share_exact_reference_no_embedded_array(tmp_path):
    store=ArtifactStore(tmp_path,create=True)
    a,b=episode(),episode(generation=1)
    da=save_episode(tmp_path/'initial.npz',a,store=store)
    db=save_episode(tmp_path/'dagger.npz',b,store=store)
    assert da['reference_descriptor']==db['reference_descriptor']
    refs=[x for x in store.iter_artifacts() if x['kind']=='nrl_reference']
    assert len(refs)==1
    for path,expected in [(tmp_path/'initial.npz',a),(tmp_path/'dagger.npz',b)]:
        with np.load(path,allow_pickle=False) as z:
            assert 'reference' not in z.files
            assert json.loads(str(z['metadata_json'].item()))['storage_schema']==STORAGE_SCHEMA
        got=load_episode(path,store=store)
        for key,value in expected.items():
            if isinstance(value,np.ndarray):
                assert got[key].dtype==value.dtype
                np.testing.assert_array_equal(got[key],value)
    with np.load(store.resolve(refs[0]['artifact_id']),allow_pickle=False) as z:
        metadata=json.loads(str(z['metadata_json'].item()))
        assert 'times' not in z.files
        np.testing.assert_array_equal(decode_reference_times(metadata),np.arange(101,dtype=np.int64))
        assert z['states'].dtype==np.float64


def test_missing_reference_is_error_not_recalculated(tmp_path,monkeypatch):
    store=ArtifactStore(tmp_path,create=True);d=save_episode(tmp_path/'episode.npz',episode(),store=store)
    path=store.resolve(d['reference_descriptor']['artifact_id']);path.unlink()
    monkeypatch.setattr(ReferenceStore,'put',lambda *a,**k:pytest.fail('read must not recalculate reference'))
    with pytest.raises(FileNotFoundError):load_episode(tmp_path/'episode.npz',store=store)


def test_corrupt_reference_is_error(tmp_path):
    store=ArtifactStore(tmp_path,create=True);d=save_episode(tmp_path/'episode.npz',episode(),store=store)
    p=store.resolve(d['reference_descriptor']['artifact_id'])
    with p.open('ab') as h:h.write(b'artificial-corruption')
    with pytest.raises(ValueError,match='size differs'):load_episode(tmp_path/'episode.npz',store=store)


def test_reference_case_physics_precision_and_changed_content_rejected(tmp_path):
    store=ArtifactStore(tmp_path,create=True);refs=ReferenceStore(store);e=episode()
    d=refs.put(e['case'],e['reference'],provenance=provenance())
    assert refs.find(e['case'],provenance=provenance())==d
    other=deepcopy(e['case']);other['patch']['utc_start']='2024-01-02T00:00:00Z'
    with pytest.raises(ValueError,match='another case'):refs.load(d,case=other)
    with pytest.raises(ValueError,match='physical provenance'):refs.load(d,provenance={**provenance(),'resource_identity':'other-physics'})
    with pytest.raises(ValueError,match='float64'):refs.put(e['case'],e['reference'].astype(np.float32),provenance=provenance())
    changed=e['reference'].copy();changed[-1,0]+=1
    with pytest.raises(ValueError,match='different numeric content'):refs.put(e['case'],changed,provenance=provenance())
    np.testing.assert_array_equal(refs.load(d),e['reference'])


def test_wrong_reference_descriptor_not_accepted_by_episode(tmp_path):
    store=ArtifactStore(tmp_path,create=True);refs=ReferenceStore(store);e=episode()
    d=refs.put(e['case'],e['reference'],provenance=provenance())
    changed=deepcopy(e);changed['reference'][10,0]+=5
    with pytest.raises(ValueError,match='differs from the episode'):save_episode(tmp_path/'must_not_exist.npz',changed,store=store,reference_descriptor=d)
    assert not (tmp_path/'must_not_exist.npz').exists()
    altered={**d,'sha256':'0'*64}
    with pytest.raises(ValueError,match='registry mismatch'):refs.load(altered)


def test_partial_save_requires_explicit_full_reference(tmp_path):
    store=ArtifactStore(tmp_path,create=True);full=episode();e=deepcopy(full)
    e['complete']=False
    for key in ['times','states','reference']:e[key]=e[key][:51]
    for key in ['features','feature_times','history_valid_points','history_padded_points']:e[key]=e[key][:2]
    for key in ['decision_times','applied_S','teacher_S','teacher_valid','teacher_identifiable','teacher_status']:e[key]=e[key][:1]
    with pytest.raises(ValueError,match='complete shared reference'):save_episode(tmp_path/'prefix.npz',e,store=store)
    d=ReferenceStore(store).put(full['case'],full['reference'],provenance=provenance())
    save_episode(tmp_path/'prefix.npz',e,store=store,reference_descriptor=d)
    np.testing.assert_array_equal(load_episode(tmp_path/'prefix.npz',store=store)['reference'],full['reference'][:51])
    assert len([x for x in store.iter_artifacts() if x['kind']=='nrl_reference'])==1


def test_episode_immutable_idempotent_and_location_independent_lookup(tmp_path):
    store=ArtifactStore(tmp_path,create=True);e=episode();p=tmp_path/'episode.npz'
    first=save_episode(p,e,store=store);before=p.read_bytes()
    assert save_episode(p,e,store=store)==first and p.read_bytes()==before
    found=find_episode(store,e['case'],0,duration_sec=100)
    assert found['artifact_id']==first['artifact_id']
    changed=deepcopy(e);changed['states'][-1,0]+=2
    with pytest.raises(FileExistsError):save_episode(p,changed,store=store)
    assert p.read_bytes()==before
    with pytest.raises(ValueError,match='configuration identity'):find_episode(store,e['case'],0,duration_sec=100,identity='other')


def test_catalog_reads_after_small_fixture_archive_relocation(tmp_path):
    root=tmp_path/'work';catalog=EpisodeCatalog(root,create=True);e=episode('validation')
    from orbit_policy.blocks import case_directory
    path=case_directory(root,e['case'],0)/'episode.npz'
    d=save_episode(path,e,store=catalog.artifacts)
    row=dict(case_id=e['id'],split=e['split'],generation=0,path=str(path),sha256=d['sha256'],
        rows=3,intervals=2,identity=e['identity'],native_identity=e['native_identity'],collection_kind=e['collection_kind'],artifact_id=d['artifact_id'])
    catalog.register(row);before=catalog.data_identity()
    catalog.artifacts.register_root('tiny_archive',tmp_path/'archive')
    catalog.artifacts.seal_block(e['block_id'],expected_case_ids=[e['id']],generations=[0])
    original=[catalog.artifacts.resolve(x['artifact_id']) for x in catalog.artifacts.iter_artifacts()]
    report=catalog.artifacts.copy_block(e['block_id'],'tiny_archive',execute=True)
    assert not report['originals_deleted']
    assert all(p.exists() for p in original)
    for p in original:p.unlink() # Only this artificial fixture's duplicated files.
    ref=catalog.lookup(e['id']);assert Path(ref['path']).is_relative_to(tmp_path/'archive')
    loaded=catalog.load(ref)
    np.testing.assert_array_equal(loaded['reference'],e['reference'])
    np.testing.assert_array_equal(loaded['states'],e['states'])
    assert catalog.data_identity()==before


def test_train_completion_needs_own_teacher_audit(tmp_path):
    catalog=EpisodeCatalog(tmp_path,create=True);e=episode()
    d=save_episode(tmp_path/'episode.npz',e,store=catalog.artifacts)
    row=dict(case_id=e['id'],split='train',generation=0,sha256=d['sha256'],rows=3,intervals=2,
        identity=e['identity'],native_identity=e['native_identity'],collection_kind=e['collection_kind'],artifact_id=d['artifact_id'])
    with pytest.raises(ValueError,match='teacher audit'):catalog.register(row)
    from orbit_policy.features import history_window
    audit=tmp_path/'audit.jsonl'
    records=[]
    for i,t in enumerate([0,50]):
        records.append(dict(schema=SCHEMA,case_id=e['id'],split='train',generation=0,t_TCG=t,
            history_row_index=i,history_fingerprint=fingerprint(history_window(e['features'],i,60)),
            initial_state_si=e['states'][t].tolist(),applied_S=1.,teacher_S=float(e['teacher_S'][i]),
            status=str(e['teacher_status'][i]),reference_descriptor=d['reference_descriptor'],
            physical_resource_identity=e['native_identity'],algorithm=dict(name='ARTIFICIAL_NO_SEARCH',version='unit',
            determinism='fixed fixture',source_sha256={'fixture':'0'*64},settings=e['teacher_search_provenance']),
            record_mode='full',candidate_details_omitted=False,candidates=[]))
    audit.write_text(''.join(json.dumps(row)+'\n' for row in records))
    ad=catalog.artifacts.register_file(audit,'teacher_audit',metadata=dict(case_id=e['id'],generation=0,complete=True),block_id=e['block_id'])
    row['teacher_audit']=ad;catalog.register(row)
    assert catalog.lookup(e['id'])['status']=='complete'
    catalog.register(row)


def test_legacy_read_is_explicit_and_not_accepted_as_new(tmp_path):
    store=ArtifactStore(tmp_path,create=True);e=episode('validation');e['schema']=LEGACY_SCHEMA
    arrays={k:v for k,v in e.items() if isinstance(v,np.ndarray)}
    metadata={k:v for k,v in e.items() if not isinstance(v,np.ndarray)}
    p=tmp_path/'old.npz';atomic_npz(p,**arrays,metadata_json=np.array(json.dumps(metadata)))
    with pytest.raises(ValueError,match='old/mixed'):load_episode(p,store=store)
    legacy=load_legacy_episode(p)
    assert legacy['legacy_read_only'] and legacy['schema']==LEGACY_SCHEMA
    with pytest.raises(ValueError,match='schema'):save_episode(tmp_path/'must_not_exist.npz',legacy,store=store)


def test_old_catalog_does_not_create_new_registry_or_replace_data(tmp_path):
    path=tmp_path/'episode_catalog.sqlite3'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        db.execute('INSERT INTO meta VALUES(?,?)',('schema',LEGACY_SCHEMA))
    before=sha256(path)
    with pytest.raises(ValueError,match='schema mismatch'):EpisodeCatalog(tmp_path,create=True)
    assert sha256(path)==before and not (tmp_path/'artifacts.sqlite3').exists()


def test_context_requires_real_epoch_and_full_grid(tmp_path):
    store=ArtifactStore(tmp_path,create=True);refs=ReferenceStore(store);e=episode()
    missing=deepcopy(e['case']);missing['patch'].pop('utc_start')
    with pytest.raises(ValueError,match='UTC epoch'):refs.put(missing,e['reference'],provenance=provenance())
    with pytest.raises(ValueError,match='full float64'):refs.put(e['case'],e['reference'][:51],provenance=provenance())


def test_reference_time_encoding_is_lossless_and_missing_or_wrong_grid_fails(tmp_path):
    store=ArtifactStore(tmp_path,create=True);e=episode('validation')
    d=ReferenceStore(store).put(e['case'],e['reference'],provenance=provenance())
    with np.load(store.resolve(d['artifact_id']),allow_pickle=False) as z:metadata=json.loads(str(z['metadata_json'].item()))
    times=decode_reference_times(metadata)
    assert times.dtype==np.int64 and np.array_equal(times,np.arange(101,dtype=np.int64))
    for change in [{'time_encoding':None},{'time_grid':{**metadata['time_grid'],'step':2}},{'times_hash':'0'*64}]:
        with pytest.raises(ValueError):decode_reference_times({**metadata,**change})
