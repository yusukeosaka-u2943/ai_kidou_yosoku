"""Tiny artificial-file/array helpers only; no collection/training/E2E flow.

Every process/native/stage is trapped by conftest. Additional guards below trap
all collection, trajectory, validation and learning entry points. Transfers here
operate only on deliberately authored inert bytes under pytest tmp directories.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import importlib,json,sqlite3

import numpy as np
import pytest
import torch

from orbit_policy import SCHEMA
from orbit_policy.artifacts import ArtifactStore,discover_store
from orbit_policy.blocks import block_for_case,block_count,case_directory
from orbit_policy import cases,datasets
from orbit_policy.features import fit_scaler
from orbit_policy.datasets import TeacherDataset,CaseBatchSampler
from orbit_policy.contracts import PROJECT_ROOT,REFERENCE_ROOT


@pytest.fixture(autouse=True)
def no_flow(monkeypatch):
    def fail(*a,**k):raise AssertionError('FORBIDDEN real or mock stage/trajectory/model fitting')
    for module,names in [('orbit_policy.collection',['collect_case','collect_cases','generate_reference','generate_episode']),
                         ('orbit_policy.rollout',['policy_rollout']),('orbit_policy.evaluation',['validate_policy','evaluate']),
                         ('orbit_policy.ml',['train_policies','_fit'])]:
        m=importlib.import_module(module)
        for name in names:monkeypatch.setattr(m,name,fail)


def small_store(tmp_path):
    store=ArtifactStore(tmp_path/'work',create=True)
    block='train-00000';records=[]
    for kind in ['nrl_reference','episode','teacher_audit']:
        path=store.root/'blocks'/block/(kind+'.bin');path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(('inert artificial '+kind).encode())
        meta=dict(case_id='unit',generation=0,complete=True,data_role='collection',logical_key=kind+'-unit')
        records.append(store.register_file(path,kind,metadata=meta,block_id=block))
    return store,records,block


def test_artifact_ids_logical_conflicts_and_read_only_discovery(tmp_path):
    store,records,block=small_store(tmp_path)
    first=records[0];path=store.resolve(first['artifact_id'])
    assert discover_store(path).root==store.root
    assert store.find_artifact('nrl_reference','nrl_reference-unit')['artifact_id']==first['artifact_id']
    assert store.register_file(path,first['kind'],metadata=first['metadata'],block_id=block)['artifact_id']==first['artifact_id']
    bad=store.root/'different.bin';bad.write_bytes(b'different bytes')
    with pytest.raises(ValueError,match='different content'):store.register_file(bad,first['kind'],metadata=first['metadata'],block_id=block)
    absent=tmp_path/'never-created'/'episode.npz'
    with pytest.raises(FileNotFoundError):discover_store(absent)
    assert not absent.parent.exists()
    assert path.exists()


def test_copy_requires_explicit_archive_and_seal_and_dry_run_is_inert(tmp_path):
    store,records,block=small_store(tmp_path)
    with pytest.raises(ValueError,match='not explicitly'):store.copy_block(block,'unset')
    cold=tmp_path/'cold';store.register_root('cold',cold)
    with pytest.raises(ValueError,match='not sealed'):store.copy_block(block,'cold')
    store.seal_block(block,expected_case_ids=['unit'])
    plan=store.copy_block(block,'cold')
    assert plan['dry_run'] and len(plan['files'])==3 and not cold.exists()
    assert all(store.resolve(x['artifact_id']).is_relative_to(store.root) for x in records)


def test_verified_copy_switches_primary_retains_original_and_archive_loss_fails(tmp_path):
    store,records,block=small_store(tmp_path);cold=tmp_path/'cold';store.register_root('cold',cold)
    store.seal_block(block,expected_case_ids=['unit'])
    originals=[store.resolve(x['artifact_id']) for x in records]
    report=store.copy_block(block,'cold',execute=True)
    assert not report['originals_deleted'] and len(report['eligible_originals'])==3
    for rec,old in zip(records,originals):
        new=store.resolve(rec['artifact_id']);assert new.is_relative_to(cold) and old.exists()
        assert new.read_bytes()==old.read_bytes()
    lost=store.resolve(records[0]['artifact_id']);lost.unlink()
    with pytest.raises(FileNotFoundError):store.resolve(records[0]['artifact_id'])
    assert originals[0].exists() # No implicit fallback to old bytes.


def test_copy_failure_keeps_original_and_primary_unchanged(tmp_path,monkeypatch):
    import orbit_policy.artifacts as artifacts
    store,records,block=small_store(tmp_path);store.register_root('cold',tmp_path/'cold')
    store.seal_block(block,expected_case_ids=['unit'])
    original=[store.resolve(x['artifact_id']) for x in records]
    def fail_copy(reader,writer,*a):writer.write(b'partial fake copy');raise OSError('artificial interrupted copy')
    monkeypatch.setattr(artifacts.shutil,'copyfileobj',fail_copy)
    with pytest.raises(OSError,match='interrupted'):store.copy_block(block,'cold',execute=True)
    assert [store.resolve(x['artifact_id']) for x in records]==original
    assert all(p.exists() for p in original)


def test_capacity_failure_never_creates_archive_or_deletes_original(tmp_path,monkeypatch):
    import orbit_policy.artifacts as artifacts
    store,records,block=small_store(tmp_path);cold=tmp_path/'cold';store.register_root('cold',cold)
    store.seal_block(block,expected_case_ids=['unit'])
    monkeypatch.setattr(artifacts.shutil,'disk_usage',lambda _:SimpleNamespace(free=0))
    with pytest.raises(OSError,match='capacity insufficient'):store.copy_block(block,'cold',execute=True)
    assert not cold.exists() and all(store.resolve(x['artifact_id']).exists() for x in records)


def test_rebind_archive_and_move_whole_work_registry_preserve_identity(tmp_path):
    import shutil
    store,records,block=small_store(tmp_path)
    moved=tmp_path/'moved-work';shutil.copytree(store.root,moved)
    second=ArtifactStore(moved)
    assert second.resolve(records[0]['artifact_id']).read_bytes()==store.resolve(records[0]['artifact_id']).read_bytes()
    store.register_root('cold',tmp_path/'cold');store.seal_block(block,expected_case_ids=['unit']);store.copy_block(block,'cold',execute=True)
    newcold=tmp_path/'new-cold';shutil.copytree(tmp_path/'cold',newcold)
    store.rebind_root('cold',newcold)
    assert all(store.resolve(x['artifact_id']).is_relative_to(newcold) for x in records)


def test_archive_protection_and_active_or_changed_block_refusal(tmp_path):
    store,records,block=small_store(tmp_path)
    for bad in [REFERENCE_ROOT,REFERENCE_ROOT/'runtime_data',REFERENCE_ROOT.parent,PROJECT_ROOT,PROJECT_ROOT/'source',Path('/')]:
        with pytest.raises(ValueError):store.register_root('bad',bad)
    store.register_root('cold',tmp_path/'cold');store.seal_block(block,expected_case_ids=['unit'])
    lock=store.root/'blocks'/block/'.collection.lock';lock.write_text('inert preserved lock')
    with pytest.raises(ValueError,match='lock'):store.copy_block(block,'cold')
    lock.unlink()
    extra=store.root/'blocks'/block/'extra.bin';extra.write_bytes(b'new immutable bytes')
    store.register_file(extra,'diagnostic',block_id=block)
    with pytest.raises(ValueError,match='changed'):store.copy_block(block,'cold')


def test_block_boundaries_do_not_draw_two_thousand_cases():
    for ordinal,expected in [(0,0),(1999,0),(2000,1),(199999,99)]:
        case=dict(id='artificial_'+str(ordinal),split='train',split_index=ordinal)
        assert block_for_case(case)==f'train-{expected:05d}'
        assert case_directory(PROJECT_ROOT/'_checks/tmp/unit-grid',case,0).parts[-4:-2]==(f'train-{expected:05d}','generations')
    assert block_count(200000)==100 and block_count(100)==1
    with pytest.raises(ValueError):block_for_case(dict(split='test',split_index=0,block_id='train-00000'))
    with pytest.raises(ValueError):case_directory(PROJECT_ROOT/'_checks/tmp/unit-grid',dict(id='x',split='test',split_index=0),1)


def tiny_config():
    from orbit_policy.config import load_config
    return load_config(PROJECT_ROOT/'configs/mock_unit.json')


def test_four_case_metadata_resume_preserves_rng_and_fixed_blocks(tmp_path):
    c=tiny_config();path=tmp_path/'cases.sqlite3'
    first=cases.load_or_create_case_store(c,path,max_new_cases=2,batch_size=1);prefix=list(first)
    final=cases.load_or_create_case_store(c,path,batch_size=1)
    assert list(final)[:2]==prefix and final.count==4
    ordinals={s:[] for s in ('train','validation','test')}
    for row in final:
        ordinals[row['split']].append(row['split_index'])
        assert row['block_id']==f"{row['split']}-00000"
    assert ordinals==dict(train=[0,1],validation=[0],test=[0])
    assert len(final.block_counts())==3
    for block,n in final.block_counts().items():assert len(list(final.iter_block(block)))==n
    for split in ordinals:assert list(final.iter_split(split))==list(final.iter_split(split,block_id=f'{split}-00000'))
    assert cases.validate_case_store(c,final) is final


def test_old_case_store_is_refused_without_modifying_bytes(tmp_path):
    path=tmp_path/'old.sqlite3'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE metadata(key TEXT,value TEXT)')
        db.execute('INSERT INTO metadata VALUES(?,?)',('schema',json.dumps('old')))
    before=path.read_bytes()
    with pytest.raises(ValueError,match='old/different'):cases.load_or_create_case_store(tiny_config(),path)
    assert path.read_bytes()==before


def episode(case_id,base,generation,block):
    e=dict(schema=SCHEMA,id=case_id,case_id=case_id,split='train',generation=generation,data_role='collection',
        block_id=block,features=np.vstack([np.full(19,base),np.full(19,base+1),np.full(19,99999.)]),
        feature_times=np.array([0,50,100]),decision_times=np.array([0,50]),times=np.arange(101),
        states=np.ones((101,6)),reference=np.ones((101,6)),applied_S=np.ones(2),teacher_generation_complete=True,
        teacher_S=np.array([-7.,8.]),teacher_valid=np.ones(2,dtype=bool),teacher_identifiable=np.ones(2,dtype=bool),
        teacher_status=np.array([json.dumps(dict(status='converged',failures=0))]*2))
    return e


class FakeCatalog:
    def __init__(self):
        self.alive=True
        self.values={str(i):e for i,e in enumerate([episode('a',1.,0,'train-00000'),episode('b',10.,0,'train-00001'),episode('a',5.,1,'train-00000'),episode('b',15.,1,'train-00001')])}
        self.artifacts=SimpleNamespace(resolve=self.resolve)
    def resolve(self,*a,**k):
        if not self.alive:raise FileNotFoundError('fake archived primary unavailable')
        return Path('unused-artifact-path')
    def iter_refs(self,split=None,maximum_generation=0):
        if split not in (None,'train'):return
        for artifact,e in self.values.items():
            if e['generation']<=maximum_generation:
                yield dict(artifact_id=artifact,path='old-location-must-not-be-used',case_id=e['case_id'],split='train',generation=e['generation'],block_id=e['block_id'],rows=3,intervals=2)
    def load(self,ref):self.resolve(ref['artifact_id']);return deepcopy(self.values[ref['artifact_id']])


def test_lazy_all_generations_all_blocks_and_global_scaler_are_preserved(monkeypatch):
    catalog=FakeCatalog()
    monkeypatch.setattr(datasets,'load_episode',lambda *_a,**_k:pytest.fail('must use common catalog resolver'))
    scaler=fit_scaler(catalog);np.testing.assert_allclose(scaler['mean'],np.full(19,6.))
    ds=TeacherDataset(catalog,scaler,maximum_generation=1,cache_cases=1)
    assert len(ds)==8 and len(ds.refs)==4 and set(ds.blocks)=={'train-00000','train-00001'}
    for i in range(len(ds)):
        row=ds[i];assert row['history'].shape==(60,19)
        assert float(row['teacher_S']) in (-7.,8.)
        assert ds.context(i)['block_id'].startswith('train-')
        assert len(ds.cache)<=1
    assert not hasattr(ds,'rows') and not hasattr(ds,'features')
    ds[0];catalog.alive=False
    with pytest.raises(FileNotFoundError,match='archived'):ds[0]
    with pytest.raises(ValueError,match='prefetch'):TeacherDataset(catalog,scaler,prefetch_blocks=1)


def test_sampler_full_coverage_and_joint_cursor_continuation():
    catalog=FakeCatalog();ds=TeacherDataset(catalog,fit_scaler(catalog),maximum_generation=1)
    sampler=CaseBatchSampler(ds,1,torch.Generator().manual_seed(123));iterator=iter(sampler)
    first=[next(iterator) for _ in range(3)];state=sampler.state_dict();rest=list(iterator)
    restored=CaseBatchSampler(ds,1,torch.Generator().manual_seed(999));restored.load_state_dict(state)
    assert list(restored)==rest
    flattened=[i for batch in first+rest for i in batch]
    assert sorted(flattened)==list(range(8)) and len(set(flattened))==8
    assert restored.completed_epochs==sampler.completed_epochs==1
    assert sorted(i for batch in restored for i in batch)==list(range(8))
    assert restored.completed_epochs==2
    state['dataset_identity']='wrong'
    with pytest.raises(ValueError,match='mismatch'):CaseBatchSampler(ds,1,torch.Generator()).load_state_dict(state)


def test_seal_refuses_duplicate_expected_ids_and_partial_later_generation(tmp_path):
    store,records,block=small_store(tmp_path)
    with pytest.raises(ValueError,match='duplicate'):store.seal_block(block,expected_case_ids=['unit','unit'])
    path=store.root/'blocks'/block/'later-audit.bin';path.write_bytes(b'inert later audit without episode')
    store.register_file(path,'teacher_audit',metadata=dict(case_id='unit',generation=1,complete=True,logical_key='later-audit'),block_id=block)
    with pytest.raises(ValueError,match='partial'):store.seal_block(block,expected_case_ids=['unit'],generations=[0])
