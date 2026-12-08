"""Explicit stages. Collection contracts are independent of neural loss tuning."""
from copy import deepcopy
from pathlib import Path
import hashlib
from . import SCHEMA
from .contracts import ensure_output_path,native_identity as _native_identity
from .io import fingerprint,read_json,sha256,write_json

def root(config):return ensure_output_path(config['output_dir'])

def collection_contract(config):
    keys=('schema','experiment_profile','backend','duration_sec','update_interval_sec','feature_interval_sec',
          'position_sample_interval_sec','history_points','history_startup','warmup_sec','initial_scale','rho_ref',
          'native','random','search','space_weather')
    value={k:deepcopy(config[k]) for k in keys}
    value['native'].pop('verified_resource_hashes',None)
    value['storage']={key:config['storage'][key] for key in ('schema','block_cases','teacher_record_mode')}
    return value

def training_contract(config):
    return dict(collection=collection_contract(config),model=config['model'],loss=config['loss'],evaluation=config['evaluation'])

def source_hashes():
    directory=Path(__file__).parent
    return {p.name:sha256(p) for p in sorted(directory.glob('*.py'))}

def _same_collection(config):
    saved=read_json(root(config)/'config.collection.json')
    if saved!=collection_contract(config):raise ValueError('saved collection conditions differ; preserve run and select new output')

def plan(config):
    from .cases import load_or_create_case_store
    from .preflight import inspect_data
    from .features import FEATURE_NAMES,FEATURE_UNITS,HISTORY_STARTUP
    directory=root(config);saved=directory/'config.collection.json'
    if saved.exists():_same_collection(config)
    elif directory.exists() and any(directory.iterdir()):raise FileExistsError('nonempty unrecognized run; never overwrite')
    else:
        write_json(saved,collection_contract(config));write_json(directory/'config.resolved.json',config)
    store=load_or_create_case_store(config,directory/'cases.sqlite3',batch_size=config['case_store']['batch_size'])
    report=inspect_data(config,store,output=directory/'data_coverage.json')
    write_json(directory/'feature_schema.json',dict(schema=SCHEMA,feature_names=FEATURE_NAMES,feature_units=FEATURE_UNITS,
        history_points=60,history_interval_TCG_sec=50,history_oldest_offset_sec=2950,
        control_interval_TCG_sec=50,position_sample_interval_TCG_sec=1,decision_count=config['duration_sec']//50,
        first_decision_TCG=0,last_decision_TCG=config['duration_sec']-50,
        endpoint_generates_S=False,history_startup=HISTORY_STARTUP,padded_rows_are_observations=False,
        teacher_labels='train collection only; separate from actually held S',source_sha256=source_hashes()))
    return dict(case_count=store.count,split_counts=store.counts,data=report)

def _manifest(config):
    from .cases import CaseStore,validate_case_store
    _same_collection(config)
    return validate_case_store(config,CaseStore(root(config)/'cases.sqlite3'))

def _ready(config,store):
    from .preflight import require_ready
    report=read_json(root(config)/'data_coverage.json')
    if (report.get('schema')!=SCHEMA or report.get('store_identity')!=store.identity
            or report.get('case_count')!=store.count or report.get('counts')!=store.counts):
        raise ValueError('old/different case-store data coverage report')
    return require_ready(report)

def _catalog(config,create=False):
    from .storage import EpisodeCatalog
    return EpisodeCatalog(root(config),create=create,archive_roots=config['storage']['archive_roots'])

def _space(config,purpose,block_id=None,generation=0):
    from .storage_audit import check_capacity
    return check_capacity(config,purpose=purpose,block_id=block_id,generation=generation)

def _block_expected(store,block_id,generation):
    if block_id is None:return store.counts['train'] if generation else store.count
    import re
    match=re.fullmatch(r'(train|validation|test)-([0-9]{5})',block_id)
    if not match or (generation and match[1]!='train'):raise ValueError('invalid additional collection block/split')
    count=max(0,min(2000,store.counts[match[1]]-int(match[2])*2000))
    if not count:raise ValueError('block outside the fixed split')
    return count

def _collect(config,store,catalog,generation=0,policy=None,policy_identity=None,block_id=None):
    from .collection import collect_cases
    from .resources import prepare_resources
    expected=_block_expected(store,block_id,generation)
    _space(config,'collect',block_id,generation)
    c=prepare_resources(config)
    iterator=store.iter_block(block_id) if block_id is not None else (store.iter_split('train') if generation else iter(store))
    done=failed=0
    for result in collect_cases(c,iterator,catalog,generation=generation,policy=policy,policy_identity=policy_identity):
        if result['status']=='complete':done+=1
        else:failed+=1
        if (done+failed)%100==0 or result['status']!='complete':print(f'collection generation={generation},block={block_id}: complete={done},failed={failed}',flush=True)
    report=dict(schema=SCHEMA,generation=generation,block_id=block_id,complete=done,failed=failed,
                total_complete=catalog.count(generation=generation),all_train_retained=True)
    suffix='' if block_id is None else '_'+block_id
    write_json(root(config)/f'collection_{generation:03d}{suffix}_status.json',report)
    if failed:raise RuntimeError('failed cases retained; no resampling or training')
    if done!=expected:raise ValueError('collection count differs from fixed cases/block')
    return report

def collect(config,block_id=None):
    store=_manifest(config);_ready(config,store)
    _block_expected(store,block_id,0);_space(config,'collect',block_id,0)
    return _collect(config,store,_catalog(config,True),block_id=block_id)

def _require_collections(store,catalog,generation):
    for split,count in store.counts.items():
        if catalog.count(split=split,generation=0)!=count:raise ValueError('initial '+split+' collection incomplete')
    for g in range(1,generation+1):
        if catalog.count(split='train',generation=g)!=store.counts['train']:raise ValueError('additional train generation incomplete')
        if any(catalog.count(split=s,generation=g) for s in ('validation','test')):raise ValueError('additional non-train data forbidden')

def _training_data_identity(catalog,generation):
    digest=hashlib.sha256(SCHEMA.encode())
    for split in ('train','validation'):
        for record in catalog.iter_refs(split=split,maximum_generation=generation if split=='train' else 0):
            digest.update(fingerprint({k:record.get(k) for k in ('case_id','generation','split','sha256','native_identity','intervals')}).encode())
    return digest.hexdigest()

def _summary(config,generation):
    summary=read_json(root(config)/'models'/f'{generation:03d}'/'training_summary.json')
    if summary.get('schema')!=SCHEMA or summary['training_contract_fingerprint']!=fingerprint(training_contract(config)):raise ValueError('different/old training generation or unconfirmed loss settings')
    for path,digest in summary['checkpoint_sha256'].items():
        if sha256(ensure_output_path(path))!=digest:raise ValueError('best/last/scaler integrity mismatch')
    return summary

def train(config,generation=0):
    from .config import require_training_choices
    require_training_choices(config)
    from .ml import train_policies
    from .storage import EpisodeCatalog
    from .resources import prepare_resources
    if generation<0:raise ValueError('nonnegative generation required')
    store=_manifest(config);_ready(config,store);catalog=_catalog(config);_require_collections(store,catalog,generation)
    _space(config,'train',generation=generation)
    identity=_training_data_identity(catalog,generation)
    directory=root(config)/'models'/f'{generation:03d}'
    if (directory/'training_summary.json').exists():
        summary=_summary(config,generation)
        if summary['dataset_identity']!=identity:raise ValueError('training dataset changed')
        return summary
    previous=None if not generation else _summary(config,generation-1)['policy_result']
    c=prepare_resources(config)
    result=train_policies(catalog,c,directory,previous=previous,maximum_generation=generation,case_store=store)
    paths=[result['mamba2'],result['scaler_path'],result['models']['mamba2']['last_checkpoint_path']]
    summary=dict(schema=SCHEMA,generation=generation,policy_result=result,dataset_identity=identity,
        training_contract_fingerprint=fingerprint(training_contract(config)),training_config=config,
        checkpoint_sha256={str(p):sha256(ensure_output_path(p)) for p in paths},source_sha256=source_hashes())
    write_json(directory/'training_summary.json',summary)
    write_json(root(config)/'training_index.json',dict(schema=SCHEMA,generation=generation))
    return summary

def dagger(config,generation=1,block_id=None):
    from .config import require_training_choices
    require_training_choices(config)
    from .ml import PolicyPredictor
    from .storage import EpisodeCatalog
    if not 1<=generation<=config['dagger']['rounds']:raise ValueError('additional generation outside configured rounds')
    store=_manifest(config);_ready(config,store);catalog=_catalog(config);_require_collections(store,catalog,generation-1)
    _block_expected(store,block_id,generation);_space(config,'collect',block_id,generation)
    previous=_summary(config,generation-1)['policy_result'];path=previous['mamba2']
    policy=PolicyPredictor(path,scaler_path=previous['scaler_path'])
    identity=fingerprint(dict(checkpoint=str(path),sha256=sha256(path),scaler_sha256=sha256(previous['scaler_path']),generation=generation-1))
    collected=_collect(config,store,catalog,generation,policy,identity,block_id)
    if block_id is not None:return dict(collection=collected,training_started=False,next_step='explicit train --generation after all blocks complete')
    return train(config,generation)

def evaluate(config,generation=None):
    from .evaluation import evaluate as evaluate_stage
    from .storage import EpisodeCatalog
    from .resources import prepare_resources
    store=_manifest(config);_ready(config,store)
    if generation is None:generation=read_json(root(config)/'training_index.json')['generation']
    summary=_summary(config,generation)
    _space(config,'evaluate',generation=generation)
    return evaluate_stage(prepare_resources(config),store,_catalog(config),summary['policy_result'],generation)
