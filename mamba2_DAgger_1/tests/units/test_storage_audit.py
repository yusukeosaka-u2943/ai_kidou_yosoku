"""Read-only audit and tiny synthetic saved-array helpers. No simulation/E2E."""
from copy import deepcopy
from pathlib import Path
import importlib
import json
import numpy as np
import pytest
from orbit_policy.capacity import estimate,GIB
from orbit_policy.config import load_config
from orbit_policy.contracts import PROJECT_ROOT
from orbit_policy import storage_audit as audit

@pytest.fixture(autouse=True)
def no_jobs_or_transfer(monkeypatch):
    def forbidden(*a,**k):raise AssertionError('FORBIDDEN actual collection/teacher/training/evaluation/transfer/cleanup')
    for module,names in [('orbit_policy.collection',('collect_case','collect_cases','generate_episode','generate_reference')),
            ('orbit_policy.evaluation',('evaluate','validate_policy')),('orbit_policy.rollout',('policy_rollout',)),
            ('orbit_policy.ml',('train_policies','_fit')),('orbit_policy.search',('scalar_search','teacher_step')),
            ('orbit_policy.teacher',('label_interval',))]:
        m=importlib.import_module(module)
        for name in names:monkeypatch.setattr(m,name,forbidden)
    from orbit_policy.artifacts import ArtifactStore
    monkeypatch.setattr(ArtifactStore,'copy_block',forbidden)
    import orbit_policy.checkpoints as cp
    monkeypatch.setattr(cp,'checkpoint_cleanup',forbidden)
    monkeypatch.setattr(audit.os,'remove',forbidden)
    monkeypatch.setattr(audit.shutil,'rmtree',forbidden)
    monkeypatch.setattr(audit.shutil,'copyfile',forbidden)
    monkeypatch.setattr(audit.shutil,'copyfileobj',forbidden)


def configuration(tmp_path):
    value=load_config(PROJECT_ROOT/'configs/production_50s.json')
    value['output_dir']=str(tmp_path/'not_started_run')
    return value


def test_exact_raw_design_inventory_is_not_measurement(tmp_path):
    c=configuration(tmp_path);p=estimate(c)
    assert p['total_cases']==200200 and p['train_blocks']==100
    assert p['train_labels_per_generation']==24000000
    assert p['bytes_per_case_numeric_arrays']==647320
    assert 536<p['legacy_with_complete_checkpoints_GiB']<539
    assert 187<p['shared_reference_after_cleanup_GiB']<189
    assert 53<p['design_GiB_by_kind']['nrl_common']<55
    assert 66<p['design_GiB_by_kind']['initial_episode']<69
    assert 66<p['design_GiB_by_kind']['dagger_episode']<69
    assert p['shared_reference_before_cleanup_numeric_bytes']>p['shared_reference_after_cleanup_bytes']
    assert not p['production_compressed_bytes_measured'] and not p['fit_within_80GiB_certified']
    assert not Path(c['output_dir']).exists()


def test_zero_actual_production_is_distinct_from_raw_estimate(tmp_path):
    c=configuration(tmp_path);report=audit.capacity_report(c)
    assert report['measured_production']['bytes']==0
    assert not report['measured_production']['production_data_present']
    assert not report['fixture_compression']['available']
    assert report['uncompressed_design']['shared_reference_after_cleanup_bytes']>80*GIB
    assert report['unmeasured'] and not report['whole_experiment_capacity_confirmed']
    assert not Path(c['output_dir']).exists()


def test_full_generation_80GiB_fails_without_any_deletion(tmp_path):
    c=configuration(tmp_path);sentinel=tmp_path/'keep_other_project.bin';sentinel.write_bytes(b'unchanged')
    with pytest.raises(audit.CapacityError) as caught:audit.check_capacity(c,free_bytes_override=80*GIB)
    report=caught.value.report
    assert report['status']=='insufficient' and report['destinations']['work']['shortfall_bytes']>0
    assert report['retained_generation_journal_numeric_bytes']>0
    assert not report['archive_destination_specified'] and not report['automatic_offload']
    assert sentinel.read_bytes()==b'unchanged' and not Path(c['output_dir']).exists()


def test_block_admission_is_not_whole_experiment_capacity_confirmation(tmp_path):
    c=configuration(tmp_path);report=audit.check_capacity(c,block_id='train-00000',free_bytes_override=80*GIB)
    assert report['selected_cases']==2000 and report['pending_cases']==2000
    assert report['status']=='sufficient_for_known_numeric_plan_only'
    assert report['required_free_bytes']<80*GIB
    assert report['design_all_retained_train_bytes']>80*GIB
    assert not report['whole_experiment_capacity_confirmed'] and not report['fit_within_80GiB_certified']
    assert not report['archive_destination_specified']


def test_boundaries_split_counts_and_no_train_subset(tmp_path):
    c=configuration(tmp_path)
    assert audit.check_capacity(c,block_id='train-00099',free_bytes_override=80*GIB)['selected_cases']==2000
    assert audit.check_capacity(c,block_id='validation-00000',free_bytes_override=80*GIB)['selected_cases']==100
    for block,generation,purpose in [('train-00100',0,'collect'),('validation-00000',1,'collect'),('train-00000',0,'train')]:
        with pytest.raises(ValueError):audit.check_capacity(c,block_id=block,generation=generation,purpose=purpose,free_bytes_override=80*GIB)


def test_missing_archive_is_not_chosen_or_summed(tmp_path):
    c=configuration(tmp_path);c['storage']['archive_roots']={'cold':str(tmp_path/'explicit_empty_cold')}
    report=audit.check_capacity(c,raise_on_insufficient=False,free_bytes_override={'work':80*GIB,'cold':10**15})
    assert report['status']=='insufficient'
    assert report['destinations']['cold']['required_free_bytes']==0
    assert not report['destinations']['cold']['path_exists']
    assert not (tmp_path/'explicit_empty_cold').exists()


def test_measured_categories_and_generations_are_file_bytes(tmp_path):
    c=configuration(tmp_path);root=Path(c['output_dir'])
    files={'blocks/train-00000/references/nrl.npz':3,
        'blocks/train-00000/generations/000/case0/episode.npz':5,
        'blocks/train-00000/generations/001/case0/episode.npz':7,
        'blocks/train-00000/generations/001/case0/_resume/episode/frames.dat':11,
        'blocks/train-00000/generations/001/case0/candidates.jsonl.gz':13,
        'models/000/mamba2/best.pt':17,'models/000/mamba2/last.pt':19,
        'temporary.copying':23,'provenance.json':29}
    for relative,size in files.items():
        p=root/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'x'*size)
    report=audit.capacity_report(c);values=report['measured_production']
    assert values['bytes']==sum(files.values())
    kinds=values['bytes_by_kind']
    assert [kinds[k] for k in ('nrl_common','initial_episode','dagger_episode','generation_checkpoint','teacher_records','learning_checkpoint','temporary_files')]==[3,5,7,11,13,36,23]
    assert values['locations']['work']['bytes_by_generation']['001']==31


def test_artificial_compression_is_separate_and_never_extrapolated(tmp_path):
    c=configuration(tmp_path);fixture=tmp_path/'explicit_artificial_compression';fixture.mkdir()
    p=fixture/'tiny.npz';a=np.zeros((101,6),dtype=np.float64);np.savez_compressed(p,states=a)
    report=audit.capacity_report(c,fixture_root=fixture)
    assert report['fixture_compression']['compressed_file_bytes']==p.stat().st_size
    assert report['fixture_compression']['ndarray_bytes_before_compression']==a.nbytes
    assert report['fixture_compression']['available'] and report['measured_production']['bytes']==0
    assert not report['production_compression_measured']
    with pytest.raises(ValueError):audit.capacity_report(c,fixture_root=PROJECT_ROOT/'source')


def test_unknown_phases_and_nonfinite_free_overrides_rejected(tmp_path):
    c=configuration(tmp_path)
    with pytest.raises(ValueError):audit.check_capacity(c,purpose='magic')
    with pytest.raises(ValueError):audit.check_capacity(c,free_bytes_override=True)
    with pytest.raises(ValueError):estimate(c,float('inf'))


def test_reserve_and_temp_duplicate_requirements_are_explicit(tmp_path):
    c=configuration(tmp_path);c['storage']['reserve_bytes']=12345
    p=audit.check_capacity(c,block_id='train-00000',free_bytes_override=80*GIB)
    assert p['reserve_bytes']==12345
    assert p['required_free_bytes']==p['known_new_numeric_bytes']+p['retained_generation_journal_numeric_bytes']+p['temporary_atomic_write_numeric_bytes']+12345
    assert p['temporary_atomic_write_numeric_bytes']>0


def test_existing_complete_catalog_reduces_pending_scope_only(tmp_path):
    from orbit_policy.storage import EpisodeCatalog
    c=configuration(tmp_path);cat=EpisodeCatalog(c['output_dir'],create=True)
    with cat._connection(True) as db:
        db.execute("INSERT INTO episodes VALUES(?,?,?,?,?,?,?)",('artificial',0,'train','complete',6000,'{}','train-00000'))
    report=audit.check_capacity(c,block_id='train-00000',free_bytes_override=80*GIB)
    assert report['selected_cases']==2000 and report['cached_complete_cases']==1 and report['pending_cases']==1999
    assert not report['whole_experiment_capacity_confirmed']


def test_missing_primary_archive_is_not_success_even_with_free_parent_space(tmp_path):
    from orbit_policy.storage import EpisodeCatalog
    c=configuration(tmp_path);cat=EpisodeCatalog(c['output_dir'],create=True)
    offline=tmp_path/'explicit_offline_archive'
    cat.artifacts.register_root('cold',offline)
    with cat.artifacts._connection(True) as db:
        db.execute('INSERT INTO artifacts VALUES(?,?,?,?,?,?,?,?,?)',
            ('inert-offline-fixture','episode','offline-fixture','0'*64,7,'{}','train-00000','cold','blocks/train-00000/missing.npz'))
    report=audit.check_capacity(c,purpose='train',raise_on_insufficient=False,
        free_bytes_override={'work':80*GIB,'cold':1000*GIB})
    assert report['status']=='insufficient' and report['location_errors']
    assert 'primary archive is unavailable' in report['location_errors'][0]['error']
    with pytest.raises(audit.CapacityError):audit.check_capacity(c,purpose='train',free_bytes_override=80*GIB)
    assert not offline.exists()


def test_old_saved_storage_configuration_is_not_measured_as_v2(tmp_path):
    from orbit_policy import LEGACY_SCHEMA
    c=configuration(tmp_path);root=Path(c['output_dir']);root.mkdir()
    (root/'config.resolved.json').write_text(json.dumps({'schema':LEGACY_SCHEMA}))
    with pytest.raises(ValueError,match='old/mixed'):audit.capacity_report(c)
    with pytest.raises(ValueError,match='old/mixed'):audit.check_capacity(c,free_bytes_override=80*GIB)
