"""Read-only storage measurements and numeric-plan admission, never simulation.

Measured production bytes, uncompressed design payload, tiny artificial fixture
compression and unknown overhead are separate evidence classes. No compression
ratio is used to decide whether a real destination has enough free space.
"""
from pathlib import Path
import json,os,re,shutil,sqlite3
from . import SCHEMA,STORAGE_SCHEMA
from .capacity import estimate,GIB

KINDS=('nrl_common','initial_episode','dagger_episode','generation_checkpoint','teacher_records',
       'catalog_provenance','learning_checkpoint','evaluation_episode','temporary_files','other')
UNKNOWN=('teacher_status_and_teacher_audit_JSON','catalog_and_provenance_JSON_SQLite',
         'journal_pack_framing_cursor_hashes_and_RNG','filesystem_allocation_and_inode_overhead',
         'learning_best_last_optimizer_checkpoints','native_private_work_and_failure_records',
         'production_compression_ratio','concurrent_partial_copy_or_write_overhead_above_numeric_payload')


class CapacityError(OSError):
    def __init__(self,report):
        self.report=report
        bad=[f"{name}: need {x['required_free_bytes']} bytes, free {x['free_bytes']} bytes" for name,x in report['destinations'].items() if not x['sufficient_for_numeric_plan']]
        bad.extend(str(x) for x in report.get('location_errors',[]))
        bad.extend(str(x.get('location','location'))+': '+str(x.get('error')) for x in report.get('location_errors',[]))
        super().__init__('storage capacity insufficient; '+ '; '.join(bad)+'; no data deleted or precision changed')


def _read_db(path,sql,parameters=()):
    if not path.is_file():return []
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    try:return db.execute(sql,parameters).fetchall()
    finally:db.close()


def _locations(config):
    root=Path(config['output_dir']).resolve();locations={'work':root};errors=[]
    storage=config.get('storage',{})
    if storage.get('require_raid',False):
        from .raid_storage import validate_raid
        validate_raid(root,root=storage['primary_root'],expected_mount=storage['expected_mount'])
    saved=root/'config.resolved.json'
    if saved.is_file():
        value=json.loads(saved.read_text(encoding='utf-8-sig'))
        if value.get('schema')!=SCHEMA or value.get('storage',{}).get('schema')!=STORAGE_SCHEMA:raise ValueError('old/mixed saved configuration in capacity audit')
    catalog=root/'episode_catalog.sqlite3'
    if catalog.is_file():
        values=dict(_read_db(catalog,'SELECT key,value FROM meta'))
        if values.get('schema')!=SCHEMA or values.get('storage_schema')!=STORAGE_SCHEMA:raise ValueError('old/mixed episode catalog in capacity audit')
    registry=root/'artifacts.sqlite3'
    if registry.is_file():
        schema=dict(_read_db(registry,'SELECT key,value FROM meta'))
        if schema.get('storage_schema')!=STORAGE_SCHEMA:raise ValueError('old/mixed artifact registry in capacity audit')
        for name,value in _read_db(registry,'SELECT name,path FROM roots'):
            locations[name]=root if name=='work' else Path(value).resolve()
    primaries=set(row[0] for row in _read_db(registry,'SELECT DISTINCT primary_root FROM artifacts')) if registry.is_file() else set()
    for name,value in config.get('storage',{}).get('archive_roots',{}).items():
        path=Path(value).resolve()
        if name in locations and locations[name]!=path:errors.append({'location':name,'error':'configured and registered archive roots differ'})
        else:locations[name]=path
    for name in primaries:
        if name not in locations or (name!='work' and not locations[name].is_dir()):errors.append({'location':name,'error':'registered primary archive is unavailable'})
    return locations,errors


def _kind(path,base):
    parts=path.relative_to(base).parts;name=path.name
    if name.endswith(('.tmp','.copying','.tmp.gz')) or '.copying' in name:return 'temporary_files',None
    if '_resume' in parts:return 'generation_checkpoint',_generation(parts)
    if 'models' in parts and name.endswith(('.pt','.pth')):return 'learning_checkpoint',_generation(parts,'models')
    if 'references' in parts and name.endswith('.npz'):return 'nrl_common',None
    if name.startswith(('candidates','teacher_audit')):return 'teacher_records',_generation(parts)
    if name in ('episode.npz','mamba2.npz'):
        return ('evaluation_episode' if 'evaluation' in parts or 'validation_traces' in parts else 'initial_episode' if _generation(parts)==0 else 'dagger_episode'),_generation(parts)
    if name.endswith(('.json','.jsonl','.sqlite3','.sqlite3-wal','.sqlite3-shm','.sha256')):return 'catalog_provenance',_generation(parts)
    return 'other',_generation(parts)


def _generation(parts,anchor='generations'):
    for marker in (anchor,'evaluation'):
        if marker in parts:
            index=parts.index(marker)+1
            if index<len(parts) and parts[index].isdigit():return int(parts[index])
    return None


def _walk_files(root):
    if not root.is_dir():return
    def walk_error(error):raise error
    for directory,dirs,names in os.walk(root,followlinks=False,onerror=walk_error):
        dirs[:]=[name for name in dirs if not (Path(directory)/name).is_symlink()]
        for name in names:yield Path(directory)/name


def _measure(root,roots=None):
    by_kind={name:0 for name in KINDS};by_generation={};total=count=links=0;allocated=0;allocation_known=True;errors=[]
    # For archive roots, only known project block directories are scanned. No
    # unrelated files elsewhere on that user's storage are audited or deleted.
    scopes=[root] if roots is None else roots
    for scope in scopes:
        for path in _walk_files(scope):
            try:
                if path.is_symlink():links+=1;continue
                st=path.stat();kind,generation=_kind(path,root)
                by_kind[kind]+=st.st_size;total+=st.st_size;count+=1
                key='shared_or_metadata' if generation is None else f'{generation:03d}'
                by_generation[key]=by_generation.get(key,0)+st.st_size
                if hasattr(st,'st_blocks'):allocated+=st.st_blocks*512
                else:allocation_known=False
            except OSError as error:
                if len(errors)<20:errors.append({'path':str(path),'error':str(error)})
    return dict(logical_bytes=total,file_count=count,allocated_bytes=allocated if allocation_known else None,
        symlink_targets_not_counted=links,bytes_by_kind=by_kind,bytes_by_generation=by_generation,read_errors=errors)


def _fixture_measure(path):
    """Inspect only caller-supplied tiny saved NPZ files; no fixture is created."""
    import numpy as np
    path=Path(path).resolve()
    from .contracts import PROJECT_ROOT
    allowed=(PROJECT_ROOT/'_checks'/'tmp').resolve()
    if not path.is_relative_to(allowed):raise ValueError('fixture compression audit is restricted to explicit artificial _checks/tmp')
    compressed=raw=files=0
    for p in path.rglob('*.npz'):
        if files>=64:raise ValueError('too many files for a tiny compression fixture')
        if p.is_symlink() or p.stat().st_size>4*1024*1024:raise ValueError('compression fixture is not a tiny artificial archive')
        with np.load(p,allow_pickle=False) as data:
            for name in data.files:
                a=data[name]
                if a.dtype.hasobject or a.nbytes>16*1024*1024:raise ValueError('oversized/object compression fixture')
                raw+=a.nbytes
                if raw>32*1024*1024:raise ValueError('compression fixture raw payload is not tiny')
        compressed+=p.stat().st_size;files+=1
        if compressed>16*1024*1024:raise ValueError('compression fixture archive total is not tiny')
    return dict(available=bool(files),fixture_path=str(path),npz_files=files,compressed_file_bytes=compressed,
        ndarray_bytes_before_compression=raw,ratio=compressed/raw if raw else None,
        evidence='small artificial fixture only; NPZ headers/metadata included; not a production compression estimate')


def capacity_report(config,fixture_root=None):
    plan=estimate(config);locations,errors=_locations(config);root=locations['work']
    known_blocks=set()
    registry=root/'artifacts.sqlite3'
    if registry.is_file():known_blocks={row[0] for row in _read_db(registry,'SELECT DISTINCT block_id FROM artifacts WHERE block_id IS NOT NULL')}
    measured={}
    for name,path in locations.items():
        scopes=None if name=='work' else [path/'blocks'/block for block in sorted(known_blocks)]
        measured[name]={**_measure(path,scopes),'path':str(path),'exists':path.is_dir()}
    total=sum(value['logical_bytes'] for value in measured.values())
    kinds={name:sum(value['bytes_by_kind'][name] for value in measured.values()) for name in KINDS}
    return dict(schema=SCHEMA,storage_schema=STORAGE_SCHEMA,
        measured_production=dict(bytes=total,bytes_by_kind=kinds,locations=measured,
            evidence='actual on-disk logical file bytes in this configured experiment only',
            production_data_present=bool(sum(kinds[k] for k in ('nrl_common','initial_episode','dagger_episode','evaluation_episode')))),
        uncompressed_design=plan,
        fixture_compression={'available':False,'evidence':'not measured'} if fixture_root is None else _fixture_measure(fixture_root),
        unmeasured=list(UNKNOWN),location_errors=errors,measurement_complete=not errors and not any(v['read_errors'] for v in measured.values()),production_compression_measured=False,
        artifact_content_verified=False,fit_within_80GiB_certified=False,whole_experiment_capacity_confirmed=False,
        notes=['Measurement never starts data generation or recomputes missing references.',
               'Empty production output means measured production storage0, not an observed compression ratio.',
               'Work/archive duplicate copies are counted separately while present.',
               'The shared int64 TCG grid is losslessly encoded and verified by its reconstructed array hash.'])


def _selected(config,block_id,generation,purpose):
    counts=config['random']['split_counts']
    if isinstance(generation,bool) or not isinstance(generation,int) or generation<0:raise ValueError('generation must be nonnegative integer')
    if block_id is not None:
        if purpose!='collect':raise ValueError('a storage block can limit collection only; training/evaluation retain configured complete scopes')
        match=re.fullmatch(r'(train|validation|test)-([0-9]{5})',block_id)
        if not match or (generation and match[1]!='train'):raise ValueError('invalid additional collection block/split')
        count=max(0,min(2000,counts[match[1]]-int(match[2])*2000))
        if not count:raise ValueError('block does not belong to fixed case split')
        return count,count if match[1]=='train' else 0
    if purpose=='collect':return (counts['train'],counts['train']) if generation else (sum(counts.values()),counts['train'])
    if purpose=='evaluate':
        count=sum(counts.values()) if config['evaluation'].get('include_training',True) else counts['validation']+counts['test']
        return count,0
    if purpose=='train':return 0,0
    raise ValueError('unsupported storage capacity purpose')


def _completed(config,block_id,generation):
    db=Path(config['output_dir']).resolve()/'episode_catalog.sqlite3'
    if not db.is_file():return 0,0
    metadata=dict(_read_db(db,'SELECT key,value FROM meta'))
    if metadata.get('schema')!=SCHEMA or metadata.get('storage_schema')!=STORAGE_SCHEMA:raise ValueError('old/mixed episode catalog in capacity admission')
    sql="SELECT split,count(*) FROM episodes WHERE generation=? AND status='complete'";args=[generation]
    if block_id is not None:sql+=' AND block_id=?';args.append(block_id)
    sql+=' GROUP BY split'
    values=dict(_read_db(db,sql,args))
    return sum(values.values()),values.get('train',0)


def _free(path,name,override):
    existing=path
    while not existing.exists():
        if existing==existing.parent:raise FileNotFoundError(path)
        existing=existing.parent
    if override is None:value=shutil.disk_usage(existing).free
    elif isinstance(override,dict):
        if name not in override:value=shutil.disk_usage(existing).free
        else:value=override[name]
    else:value=override if name=='work' else shutil.disk_usage(existing).free
    if isinstance(value,bool) or not isinstance(value,int) or value<0:raise ValueError('free byte override must be a nonnegative integer')
    return value,int(existing.stat().st_dev),str(existing)


def check_capacity(config,*,purpose='collect',block_id=None,generation=0,raise_on_insufficient=True,free_bytes_override=None):
    """Admission against known uncompressed numeric payload plus explicit reserve.

    This is deliberately not a certification of full experiment capacity:
    variable audits, models and filesystem overhead remain unmeasured. A block
    may be generated in work storage, but all train must remain accessible in
    explicitly registered storage before learning can succeed.
    """
    plan=estimate(config);count,train=_selected(config,block_id,generation,purpose)
    selected_count=count;selected_train=train
    cached=cached_train=0
    if purpose=='collect':
        cached,cached_train=_completed(config,block_id,generation)
        if cached>count or cached_train>train:raise ValueError('completed catalog exceeds requested fixed scope')
        count-=cached;train-=cached_train
    compact=plan['bytes_per_case_compact_numeric_arrays'];reference=plan['bytes_per_case_reference_numeric_arrays'];teacher=plan['bytes_per_train_case_teacher_numeric_arrays']
    episode=count*compact+train*teacher
    reference_new=count*reference if purpose=='collect' and generation==0 else 0
    if purpose=='collect':
        journal=episode+reference_new;numeric=episode+reference_new+journal
    elif purpose=='evaluate':journal=episode;numeric=2*episode
    else:episode=reference_new=journal=numeric=0
    active=min(count,config.get('execution',{}).get('case_workers',1))
    atomic_write=active*max(compact+teacher,reference)
    reserve=int(config.get('storage',{}).get('reserve_bytes',GIB))
    if reserve<0:raise ValueError('reserve must be nonnegative')
    needed=numeric+atomic_write+reserve
    locations,errors=_locations(config);destinations={}
    for name,path in locations.items():
        free,device,probe=_free(path,name,free_bytes_override)
        required=needed if name=='work' else 0
        destinations[name]=dict(path=str(path),free_bytes=free,filesystem_device=device,space_probe_path=probe,
            path_exists=path.is_dir(),required_free_bytes=required,shortfall_bytes=max(0,required-free),
            sufficient_for_numeric_plan=free>=required,
            role='selected work destination' if name=='work' else 'explicit archive; not automatically allocated or copied')
    status='insufficient' if errors or any(not x['sufficient_for_numeric_plan'] for x in destinations.values()) else 'sufficient_for_known_numeric_plan_only'
    report=dict(schema=SCHEMA,purpose=purpose,block_id=block_id,generation=generation,selected_cases=selected_count,
        selected_train_cases=selected_train,cached_complete_cases=cached,pending_cases=count,
        known_new_numeric_bytes=episode+reference_new,retained_generation_journal_numeric_bytes=journal,
        temporary_atomic_write_numeric_bytes=atomic_write,reserve_bytes=reserve,
        required_free_bytes=needed,destinations=destinations,status=status,location_errors=errors,
        design_all_retained_train_bytes=plan['shared_reference_after_cleanup_bytes'],
        design_all_retained_train_GiB=plan['shared_reference_after_cleanup_GiB'],
        archive_destination_specified=any(name!='work' for name in locations),
        automatic_offload=False,other_data_deleted=False,precision_or_sampling_changed=False,
        production_compression_measured=False,fit_within_80GiB_certified=False,
        whole_experiment_capacity_confirmed=False,unmeasured=list(UNKNOWN),
        assumptions=['No compression ratio is credited. These are known raw array payloads plus a user-visible reserve.',
            'Completed journals are conservatively retained until explicit validated cleanup.',
            'Partial already-written prefixes may make this pending-case estimate conservative.',
            'Full collection requires its complete pending scope in work storage; archive capacity is not silently summed or allocated.',
            'A block admission is not permission to discard previous blocks or a guarantee that the whole experiment fits.',
            'Archive copy admission uses actual artifact sizes in ArtifactStore.copy_block, retaining source and temporary copy until verified.'])
    if status=='insufficient' and raise_on_insufficient:raise CapacityError(report)
    return report
