"""Artificial mount/storage and single collection-helper units; no E2E."""
from pathlib import Path
from types import SimpleNamespace
import ast
import importlib
import json
import os

import numpy as np
import pytest

from orbit_policy import raid_storage as raid


@pytest.fixture(autouse=True)
def no_jobs(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError('FORBIDDEN real/native/search/stage/training/E2E in RAID units')
    for name, entries in [('collection', ['collect_case', 'collect_cases', 'generate_reference']),
                          ('search', ['scalar_search', 'teacher_step']),
                          ('ml', ['train_policies', '_fit']),
                          ('rollout', ['policy_rollout']),
                          ('evaluation', ['evaluate', 'validate_policy'])]:
        module = importlib.import_module('orbit_policy.'+name)
        for entry in entries:
            monkeypatch.setattr(module, entry, forbidden)


def fake_raid(tmp_path, monkeypatch, options=None):
    mount = tmp_path/'mount'
    root = mount/'dedicated'
    root.mkdir(parents=True)
    dev = root.stat().st_dev
    records = [dict(mountpoint=Path('/'), device=dev, options={'rw'}, source='fixture', filesystem='fixture'),
               dict(mountpoint=mount, device=dev, options={'rw'} if options is None else options,
                    source='artificial-raid', filesystem='fixture')]
    monkeypatch.setattr(raid, '_mounts', lambda:records)
    return mount, root, records


def test_readonly_validation_does_not_create_run(tmp_path, monkeypatch):
    mount, root, _ = fake_raid(tmp_path, monkeypatch)
    target=root/'runs'/'new'
    result=raid.validate_raid(target,root=root,expected_mount=mount)
    assert result['mount_source']=='artificial-raid' and not result['probe']['performed']
    assert not target.exists() and list(root.iterdir())==[]


def test_missing_root_does_not_mkdir(tmp_path):
    root=tmp_path/'absent'/'dedicated'
    with pytest.raises(raid.RaidStorageError,match='missing'):
        raid.validate_raid(root,root=root,expected_mount=tmp_path/'absent')
    assert not root.exists()


def test_unmounted_root_fails_without_ordinary_disk_fallback(tmp_path,monkeypatch):
    mount,root,records=fake_raid(tmp_path,monkeypatch)
    monkeypatch.setattr(raid,'_mounts',lambda:records[:1])
    with pytest.raises(raid.RaidStorageError,match='mount is unavailable'):
        raid.validate_raid(root/'new',root=root,expected_mount=mount)
    assert list(root.iterdir())==[]


def test_readonly_mount_fails_before_probe(tmp_path,monkeypatch):
    mount,root,_=fake_raid(tmp_path,monkeypatch,{'ro'})
    monkeypatch.setattr(raid,'_exclusive_probe',lambda *a:pytest.fail('probe must not be reached'))
    with pytest.raises(raid.RaidStorageError,match='read-only'):
        raid.validate_raid(root,root=root,expected_mount=mount,probe=True)


def test_permissions_failure_no_sudo_or_directory_creation(tmp_path,monkeypatch):
    mount,root,_=fake_raid(tmp_path,monkeypatch)
    monkeypatch.setattr(raid.os,'access',lambda *a,**k:False)
    with pytest.raises(PermissionError):raid.validate_raid(root/'run',root=root,expected_mount=mount)
    assert list(root.iterdir())==[]


def test_wrong_device_rejected(tmp_path,monkeypatch):
    mount,root,records=fake_raid(tmp_path,monkeypatch);records[1]['device']+=1
    with pytest.raises(raid.RaidStorageError,match='device'):
        raid.validate_raid(root,root=root,expected_mount=mount)


def test_unexpected_nested_mount_rejected(tmp_path,monkeypatch):
    mount,root,records=fake_raid(tmp_path,monkeypatch)
    nested=root/'nested';nested.mkdir()
    records.append(dict(mountpoint=nested,device=root.stat().st_dev,options={'rw'},source='other',filesystem='fixture'))
    with pytest.raises(raid.RaidStorageError,match='unexpected nested'):
        raid.validate_raid(nested/'new',root=root,expected_mount=mount)


def test_symlink_escape_and_root_alias_rejected(tmp_path,monkeypatch):
    mount,root,_=fake_raid(tmp_path,monkeypatch);outside=tmp_path/'outside';outside.mkdir()
    (root/'escape').symlink_to(outside,target_is_directory=True)
    with pytest.raises(raid.RaidStorageError,match='escapes'):
        raid.validate_raid(root/'escape'/'file',root=root,expected_mount=mount)
    alias=tmp_path/'alias';alias.symlink_to(root,target_is_directory=True)
    with pytest.raises(raid.RaidStorageError,match='symlinks'):
        raid.validate_raid(alias,root=alias,expected_mount=mount)


def test_capacity_failure_preserves_existing_files(tmp_path,monkeypatch):
    mount,root,_=fake_raid(tmp_path,monkeypatch);keep=root/'keep';keep.write_bytes(b'not ours')
    monkeypatch.setattr(raid.shutil,'disk_usage',lambda *a:SimpleNamespace(free=3))
    with pytest.raises(raid.RaidStorageError,match='need 4 bytes, free 3'):
        raid.validate_raid(root,root=root,expected_mount=mount,required_free_bytes=4)
    assert keep.read_bytes()==b'not ours' and list(root.iterdir())==[keep]


def test_tiny_probe_only_creates_and_removes_its_own_file(tmp_path,monkeypatch):
    mount,root,_=fake_raid(tmp_path,monkeypatch);keep=root/'keep';keep.write_bytes(b'preserve')
    result=raid.validate_raid(root,root=root,expected_mount=mount,probe=True)
    assert result['probe']['readback_verified'] and result['probe']['fsync']
    assert result['probe']['own_file_removed'] and 4096<result['probe']['bytes']<8192
    assert keep.read_bytes()==b'preserve' and list(root.iterdir())==[keep]


def test_probe_collision_does_not_overwrite_or_remove_existing_file(tmp_path,monkeypatch):
    mount,root,_=fake_raid(tmp_path,monkeypatch)
    monkeypatch.setattr(raid.uuid,'uuid4',lambda:SimpleNamespace(hex='fixed'))
    keep=root/'.orbit-write-probe-fixed';keep.write_bytes(b'not ours')
    with pytest.raises(FileExistsError):raid.validate_raid(root,root=root,expected_mount=mount,probe=True)
    assert keep.read_bytes()==b'not ours'


def test_probe_readback_corruption_fails_and_removes_only_owned_inode(tmp_path,monkeypatch):
    mount,root,_=fake_raid(tmp_path,monkeypatch);keep=root/'keep';keep.write_bytes(b'preserve')
    actual_fsync=raid.os.fsync;calls=[0]
    def change_own_after_flush(fd):
        actual_fsync(fd);calls[0]+=1
        if calls[0]==1:
            own=next(root.glob('.orbit-write-probe-*'));own.write_bytes(b'artificial corruption')
    monkeypatch.setattr(raid.os,'fsync',change_own_after_flush)
    with pytest.raises(raid.RaidStorageError,match='hash mismatch'):
        raid.validate_raid(root,root=root,expected_mount=mount,probe=True)
    assert list(root.iterdir())==[keep] and keep.read_bytes()==b'preserve'


def test_mount_escape_parser():
    assert raid._unescape(r'/mnt/raid\040data')=='/mnt/raid data'


def _collection_fixture(monkeypatch,split='train'):
    from orbit_policy import collection,native,teacher
    config=dict(duration_sec=100,update_interval_sec=50,warmup_sec=0,history_points=60,initial_scale=1.,
                rho_ref=1e-12,native={},search=dict(candidate_budget=5,algorithm='brent_unbounded_v1'),
                collection_resource_identity='artificial',space_weather={})
    case=dict(id='artificial-case',split=split)
    initial=np.array([7000000.,0,0,0,7500,0],dtype=np.float64)
    reference=np.tile(initial,(101,1))
    sim=SimpleNamespace(initial_state=initial,total_seconds=100,last_feature_audit={},manifests=[],calls=0,request_seconds=0.)
    actions=[]
    def observe(sim,state,ref,S,t,rho):
        sim.last_feature_audit=dict(t=t)
        row=np.zeros(19,dtype=np.float64);row[0]=t;row[-1]=S
        return row
    def propagate(sim,t0,t1,state,S,sample_interval_sec=1):
        actions.append((t0,t1,float(S),state.copy()))
        result=np.tile(state,(t1-t0,1));result[:,0]+=S*np.arange(1,t1-t0+1)
        return result
    def label(config,case,sim,t,state,previous,reference_at,history=None):
        if case['split']!='train':pytest.fail('teacher called outside train')
        record=dict(valid=True,identifiable=True,status='converged',failures=0,stop_reason='mock-only',
            selected_S=0.,selected_objective=0.,attempts=3,
            candidates=[dict(S=-1.,objective=1.,failed=False),dict(S=0.,objective=0.,failed=False),dict(S=1.,objective=1.,failed=False)])
        return dict(teacher_S=0.,teacher_valid=True,teacher_identifiable=True,record=record)
    monkeypatch.setattr(collection,'observe_features',observe)
    monkeypatch.setattr(native,'propagate_interval',propagate)
    monkeypatch.setattr(teacher,'label_interval',label)
    return collection,config,case,reference,sim,actions


def test_train_response_capture_resume_and_actual_S1_are_separate(tmp_path,monkeypatch):
    from orbit_policy.io import array_fingerprint,fingerprint
    collection,c,case,ref,sim,actions=_collection_fixture(monkeypatch)
    audit=[]
    prefix=collection.generate_episode(c,case,ref,sim,stop_after_sec=50,record_callback=audit.append)
    completed=collection.generate_episode(c,case,ref,sim,resume=prefix,record_callback=audit.append)
    assert completed['response_schema']=='position-mse-pchip-v1'
    assert completed['position_response_S'].shape==(2,5)
    assert completed['position_response_count'].tolist()==[3,3]
    assert completed['position_response_interval_valid'].tolist()==[[True,True,False,False]]*2
    assert np.isnan(completed['position_response_J_m2'][:,3:]).all()
    assert completed['applied_S'].tolist()==[1.,1.] and completed['teacher_S'].tolist()==[0.,0.]
    assert len(actions)==2 and completed['states'][-1,0]==ref[0,0]+100
    response={key:completed[key][0] for key in ['position_response_S','position_response_J_m2','position_response_count','position_response_interval_valid']}
    assert audit[0]['position_response_fingerprint']==fingerprint({key:array_fingerprint(np.asarray(value)) for key,value in response.items()})


@pytest.mark.parametrize('split',['validation','test'])
def test_nontrain_collection_has_no_teacher_or_response_targets(monkeypatch,split):
    collection,c,case,ref,sim,actions=_collection_fixture(monkeypatch,split)
    episode=collection.generate_episode(c,case,ref,sim)
    assert not any(k.startswith('teacher_') or k.startswith('position_response_') or k=='response_schema' for k in episode)
    assert episode['applied_S'].tolist()==[1.,1.] and len(actions)==2


def test_DAgger_response_collection_retains_policy_actions(monkeypatch):
    collection,c,case,ref,sim,actions=_collection_fixture(monkeypatch)
    episode=collection.generate_episode(c,case,ref,sim,generation=1,policy=lambda h:-2.,policy_identity='fixed-artificial-model')
    assert episode['applied_S'].tolist()==[-2.,-2.] and episode['teacher_S'].tolist()==[0.,0.]
    assert episode['states'][-1,0]==ref[0,0]-200
    assert all(action[2]==-2. for action in actions)


def test_response_missing_on_resume_rejected(monkeypatch):
    collection,c,case,ref,sim,_=_collection_fixture(monkeypatch)
    prefix=collection.generate_episode(c,case,ref,sim,stop_after_sec=50)
    del prefix['position_response_S']
    with pytest.raises(ValueError,match='position response'):
        collection.generate_episode(c,case,ref,sim,resume=prefix)


def test_no_interactive_archive_prompt_in_owned_sources():
    from orbit_policy.contracts import PROJECT_ROOT
    for name in ['collection.py','resources.py','raid_storage.py','storage_audit.py']:
        tree=ast.parse((PROJECT_ROOT/'orbit_policy'/name).read_text())
        assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='input' for n in ast.walk(tree))


def test_resource_and_capacity_entries_refuse_unmounted_RAID_first(monkeypatch,tmp_path):
    from orbit_policy import resources,storage_audit
    def unavailable(*a,**k):raise raid.RaidStorageError('artificial missing mount')
    monkeypatch.setattr(raid,'validate_raid',unavailable)
    c=dict(backend='fortran',output_dir=str(tmp_path/'never-created'),native={},storage=dict(require_raid=True,primary_root='/dedicated',expected_mount='/mount'))
    with pytest.raises(raid.RaidStorageError,match='missing mount'):resources.prepare_resources(c)
    with pytest.raises(raid.RaidStorageError,match='missing mount'):storage_audit._locations(c)
    assert not (tmp_path/'never-created').exists()


def test_all_failed_teacher_keeps_invalid_label_and_empty_response(monkeypatch):
    from orbit_policy import teacher
    from orbit_policy.position_response import validate_position_response
    collection,c,case,ref,sim,actions=_collection_fixture(monkeypatch)
    def failed(*a,**k):
        record=dict(valid=False,identifiable=False,status='failed',failures=2,stop_reason='mock-only-failure',
            selected_S=None,selected_objective=None,attempts=2,
            candidates=[dict(S=-1.,failed=True,objective=None),dict(S=1.,failed=True,objective=None)])
        return dict(teacher_S=float('nan'),teacher_valid=False,teacher_identifiable=False,record=record)
    monkeypatch.setattr(teacher,'label_interval',failed)
    episode=collection.generate_episode(c,case,ref,sim)
    validate_position_response(episode)
    assert not episode['teacher_valid'].any() and np.isnan(episode['teacher_S']).all()
    assert episode['position_response_count'].tolist()==[0,0]
    assert np.isnan(episode['position_response_J_m2']).all() and not episode['position_response_interval_valid'].any()
    assert episode['applied_S'].tolist()==[1.,1.]
