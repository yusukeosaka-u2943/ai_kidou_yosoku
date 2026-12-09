"""Explicit current-block-only stages. Imports do not plan, collect or fit.

A completed earlier block is reused as a checked model handoff, never as a
training corpus. All data remain saved; only the current block enters Dataset.
"""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import re
import uuid

from . import SCHEMA
from .contracts import ensure_output_path
from .io import fingerprint,read_json,sha256,write_json

PHASES=('initial','post_dagger')
STAGES=('initial_collection','initial_training','dagger_collection','post_dagger_training')


def _pipeline():
    from . import pipeline
    return pipeline


def _scientific_contract(config):
    from .pipeline import training_contract
    return dict(schema=SCHEMA,training=training_contract(config),blockwise=config['blockwise'])


def _context(config):
    pipe=_pipeline();store=pipe._manifest(config);pipe._ready(config,store)
    return pipe,store,pipe._catalog(config,True)


def _train_blocks(store):
    blocks=tuple(store.block_ids('train'))
    expected=tuple(f'train-{i:05d}' for i in range((store.counts['train']+1999)//2000))
    if blocks!=expected:raise ValueError('persisted train blocks are missing/noncontiguous')
    return blocks


def _block_index(store,block_id):
    if not isinstance(block_id,str) or not re.fullmatch(r'train-[0-9]{5}',block_id):raise ValueError('train block required')
    blocks=_train_blocks(store)
    if block_id not in blocks:raise ValueError('block outside fixed train cases')
    return blocks.index(block_id)


def training_scope(store,block_id,phase):
    index=_block_index(store,block_id)
    if phase not in PHASES:raise ValueError('initial or post_dagger phase required')
    previous_block=block_id if phase=='post_dagger' else None if index==0 else _train_blocks(store)[index-1]
    previous_phase='initial' if phase=='post_dagger' else None if index==0 else 'post_dagger'
    return dict(mode='current_block_only',block_id=block_id,phase=phase,
                normalization_source_block='train-00000',previous_block=previous_block,previous_phase=previous_phase)


def phase_directory(config,block_id,phase):
    if not re.fullmatch(r'train-[0-9]{5}',block_id) or phase not in PHASES:raise ValueError('unsafe block/phase')
    return ensure_output_path(_pipeline().root(config)/'models'/'blocks'/block_id/phase)


def _phase_path(config,block_id,phase):return phase_directory(config,block_id,phase)/'phase_summary.json'


def _checked_policy_files(result,directory):
    expected={'mamba2':directory/'mamba2/best.pt','scaler_path':directory/'scaler.json'}
    if not isinstance(result,dict) or not isinstance(result.get('models',{}).get('mamba2'),dict):raise ValueError('phase policy result missing best/last/scaler')
    last=directory/'mamba2/last.pt'
    if Path(result['models']['mamba2']['last_checkpoint_path']).resolve()!=last.resolve():raise ValueError('phase last checkpoint leaves its phase')
    for key,path in expected.items():
        if Path(result.get(key,'')).resolve()!=path.resolve():raise ValueError('phase checkpoint/scaler path mismatch: '+key)
    paths=tuple(expected.values())+(last,)
    for path in paths:
        ensure_output_path(path)
        if not path.is_file():raise FileNotFoundError(path)
    return {str(path.resolve()):sha256(path) for path in paths}


def _previous_link(config,summary):
    if summary is None:return None
    result=summary['policy_result'];path=_phase_path(config,summary['block_id'],summary['phase'])
    return dict(block_id=summary['block_id'],phase=summary['phase'],checkpoint_path=result['mamba2'],
                checkpoint_sha256=sha256(result['mamba2']),scaler_path=result['scaler_path'],
                scaler_sha256=sha256(result['scaler_path']),summary_path=str(path),summary_sha256=sha256(path))


def load_phase(config,store,block_id,phase):
    """Read only a completed model summary; no prior-block episode is loaded."""
    scope=training_scope(store,block_id,phase);path=_phase_path(config,block_id,phase)
    if not path.is_file():raise FileNotFoundError('required completed phase is missing: '+str(path))
    saved=read_json(path)
    expected=fingerprint({key:value for key,value in saved.items() if key!='summary_fingerprint'})
    if saved.get('summary_fingerprint')!=expected:raise ValueError('phase summary content fingerprint mismatch')
    if (saved.get('schema')!=SCHEMA or saved.get('status')!='complete' or saved.get('block_id')!=block_id
            or saved.get('phase')!=phase or saved.get('training_scope')!=scope
            or saved.get('contract_fingerprint')!=fingerprint(_scientific_contract(config))):raise ValueError('old/different phase contract')
    if saved.get('source_sha256')!=_pipeline().source_hashes():raise ValueError('phase source changed; preserve old checkpoint')
    result=saved['policy_result']
    if result.get('training_scope')!=scope:raise ValueError('policy result and phase training scope differ')
    current=_checked_policy_files(result,phase_directory(config,block_id,phase))
    if current!=saved.get('checkpoint_sha256'):raise ValueError('phase best/last/scaler hash mismatch')
    previous=saved.get('previous')
    if scope['previous_block'] is None:
        if previous is not None:raise ValueError('first phase has an unexpected predecessor')
    else:
        if not isinstance(previous,dict) or (previous.get('block_id'),previous.get('phase'))!=(scope['previous_block'],scope['previous_phase']):raise ValueError('phase predecessor block/phase differs')
        for key,digest_key in [('checkpoint_path','checkpoint_sha256'),('scaler_path','scaler_sha256'),('summary_path','summary_sha256')]:
            source=ensure_output_path(previous[key])
            if not source.is_file() or sha256(source)!=previous[digest_key]:raise ValueError('phase predecessor source hash differs')
    return saved


@contextmanager
def _owned_lock(directory,name):
    directory=ensure_output_path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/name;token=uuid.uuid4().hex
    try:handle=path.open('x',encoding='utf-8')
    except FileExistsError as exc:raise FileExistsError('existing stage ownership lock preserved; inspect before resuming: '+str(path)) from exc
    with handle:
        handle.write(token);handle.flush();os.fsync(handle.fileno());owned=os.fstat(handle.fileno())
    try:yield
    finally:
        stat=path.lstat()
        if (stat.st_dev,stat.st_ino)!=(owned.st_dev,owned.st_ino) or path.read_text()!=token:raise RuntimeError('stage lock replaced; foreign file preserved')
        path.unlink()


def ensure_split_complete(store,catalog,split):
    """Check only requested immutable baseline metadata, never demand test for fit."""
    if split not in ('validation','test'):raise ValueError('only fixed holdout split readiness is supported')
    expected=int(store.counts[split]);seen=0
    if catalog.count(split=split,generation=0)!=expected:raise ValueError(split+' initial collection incomplete')
    for case in store.iter_split(split):
        if case['split']!=split:raise ValueError('holdout case split mismatch')
        row=catalog.lookup(case['id'],0)
        if (not row or row.get('status')!='complete' or row.get('split')!=split or row.get('generation')!=0
                or row.get('case_id')!=case['id']):raise ValueError(split+' baseline record missing/different')
        seen+=1
    if seen!=expected:raise ValueError('fixed holdout count differs')
    return dict(split=split,cases=seen,generation=0)


def _previous(config,store,scope):
    if scope['previous_block'] is None:return None
    return load_phase(config,store,scope['previous_block'],scope['previous_phase'])


def _retired(config,store,block_id):
    blocks=_train_blocks(store);index=_block_index(store,block_id)
    return any(_phase_path(config,next_block,'initial').exists() for next_block in blocks[index+1:])


def train_block(config,block_id,phase='initial'):
    """Explicit fit of currentblock gen0 or gen0+1 only. No global epoch path."""
    from .config import require_training_choices
    require_training_choices(config)
    pipe,store,catalog=_context(config);scope=training_scope(store,block_id,phase)
    path=_phase_path(config,block_id,phase)
    if path.exists():return load_phase(config,store,block_id,phase)
    if _retired(config,store,block_id) or (phase=='initial' and _phase_path(config,block_id,'post_dagger').exists()):
        raise ValueError('retired block lacks required phase summary; refusing to train it again')
    ensure_split_complete(store,catalog,'validation')
    from .block_data import BlockCatalogView,ensure_block_complete
    maximum=0 if phase=='initial' else 1
    completeness=ensure_block_complete(store,catalog,block_id,maximum)
    previous=_previous(config,store,scope)
    from .resources import prepare_resources
    pipe._space(config,'train',block_id,maximum)
    prepared=prepare_resources(config)
    directory=phase_directory(config,block_id,phase)
    with _owned_lock(directory,'.training.lock'):
        if path.exists():return load_phase(config,store,block_id,phase)
        from .ml import train_policies
        view=BlockCatalogView(catalog,block_id,maximum)
        result=train_policies(view,prepared,directory,previous=None if previous is None else previous['policy_result'],
                              maximum_generation=maximum,case_store=store,training_scope=scope)
        result=dict(result);result['training_scope']=scope
        hashes=_checked_policy_files(result,directory)
        value=dict(schema=SCHEMA,status='complete',block_id=block_id,phase=phase,training_scope=scope,
                   maximum_generation=maximum,block_completeness=completeness,policy_result=result,
                   contract_fingerprint=fingerprint(_scientific_contract(config)),source_sha256=pipe.source_hashes(),
                   checkpoint_sha256=hashes,previous=_previous_link(config,previous),
                   old_blocks_used_for_training=False,normalization_source='train-00000/initial/gen0')
        value['summary_fingerprint']=fingerprint(value)
        write_json(path,value)
        return load_phase(config,store,block_id,phase)


def collect_dagger_block(config,block_id):
    """Fixed sameblock INITIAL best visits states; candidate endpoints stay separate."""
    pipe,store,catalog=_context(config);_block_index(store,block_id)
    from .block_data import ensure_block_complete
    if _retired(config,store,block_id) or _phase_path(config,block_id,'post_dagger').exists():
        # Completed old data may be checked, never re-collected under a later policy.
        return dict(block_id=block_id,generation=1,reused_completed=True,
                    completeness=ensure_block_complete(store,catalog,block_id,1))
    initial=load_phase(config,store,block_id,'initial')
    ensure_block_complete(store,catalog,block_id,0)
    result=initial['policy_result']
    from .ml import PolicyPredictor
    policy=PolicyPredictor(result['mamba2'],scaler_path=result['scaler_path'])
    identity=fingerprint(dict(schema=SCHEMA,block_id=block_id,phase='initial',
                             checkpoint_sha256=sha256(result['mamba2']),scaler_sha256=sha256(result['scaler_path'])))
    with _owned_lock(phase_directory(config,block_id,'initial'),'.dagger.lock'):
        collected=pipe._collect(config,store,catalog,1,policy,identity,block_id)
        ensure_block_complete(store,catalog,block_id,1)
    return dict(block_id=block_id,generation=1,collection=collected,policy_identity=identity,
                behavior_checkpoint=result['mamba2'],training_started=False)


def _record_progress_unlocked(config,block_id,stage,model_summary=None):
    """Atomic completion markers only. Calling stages must return before commit."""
    if stage not in STAGES or not re.fullmatch(r'train-[0-9]{5}',block_id):raise ValueError('invalid progress block/stage')
    root=_pipeline().root(config);path=root/'blockwise_progress.json'
    identity=fingerprint(_scientific_contract(config))
    if path.exists():
        value=read_json(path)
        if value.get('schema')!=SCHEMA or value.get('contract_fingerprint')!=identity:raise ValueError('old/different blockwise progress')
        if value.get('progress_fingerprint')!=fingerprint({k:v for k,v in value.items() if k!='progress_fingerprint'}):raise ValueError('blockwise progress content mismatch')
    else:value=dict(schema=SCHEMA,contract_fingerprint=identity,completed_stages=[],cumulative_replay=False)
    entry=dict(block_id=block_id,stage=stage)
    if model_summary is not None:
        entry.update(phase=model_summary['phase'],checkpoint_path=model_summary['policy_result']['mamba2'],
                     checkpoint_sha256=sha256(model_summary['policy_result']['mamba2']))
    prior=[r for r in value['completed_stages'] if (r['block_id'],r['stage'])==(block_id,stage)]
    if prior:
        if prior!=[entry]:raise ValueError('completed progress cannot be overwritten')
        return value
    # Per-block stage markers cannot jump forward or be duplicated on restart.
    completed=[r['stage'] for r in value['completed_stages'] if r['block_id']==block_id]
    if completed!=list(STAGES[:STAGES.index(stage)]):raise ValueError('progress stage order differs or prerequisite is missing')
    value['completed_stages'].append(entry)
    value['latest_completed']=entry
    value.pop('progress_fingerprint',None);value['progress_fingerprint']=fingerprint(value)
    write_json(path,value)
    return value


def record_progress(config,block_id,stage,model_summary=None):
    with _owned_lock(_pipeline().root(config),'.blockwise-progress.lock'):
        return _record_progress_unlocked(config,block_id,stage,model_summary)


def run_block(config,block_id):
    """One block's four real stages; this entry is never called by unit tests."""
    pipe,store,catalog=_context(config);scope=training_scope(store,block_id,'initial')
    if scope['previous_block'] is not None:load_phase(config,store,scope['previous_block'],'post_dagger')
    ensure_split_complete(store,catalog,'validation')
    with _owned_lock(pipe.root(config)/'models'/'blocks'/block_id,'.block.lock'):
        if not _phase_path(config,block_id,'post_dagger').exists():pipe.collect(config,block_id)
        else:
            from .block_data import ensure_block_complete
            ensure_block_complete(store,catalog,block_id,1)
        record_progress(config,block_id,'initial_collection')
        initial=train_block(config,block_id,'initial');record_progress(config,block_id,'initial_training',initial)
        dagger=collect_dagger_block(config,block_id);record_progress(config,block_id,'dagger_collection')
        post=train_block(config,block_id,'post_dagger');record_progress(config,block_id,'post_dagger_training',post)
    return dict(schema=SCHEMA,block_id=block_id,status='complete',initial=initial['policy_result'],
                post_dagger=post['policy_result'],dagger=dagger,next_block_initialization=post['policy_result']['mamba2'])


def evaluate_final(config):
    """Evaluate lastblock POST best; never call a final cumulative training fit."""
    pipe,store,catalog=_context(config);blocks=_train_blocks(store)
    for block in blocks:load_phase(config,store,block,'post_dagger')
    ensure_split_complete(store,catalog,'validation');ensure_split_complete(store,catalog,'test')
    from .block_data import ensure_block_complete
    for block in blocks:ensure_block_complete(store,catalog,block,1)
    final=load_phase(config,store,blocks[-1],'post_dagger')
    result=final['policy_result'];identity=fingerprint(dict(contract=_scientific_contract(config),
        checkpoint_sha256=sha256(result['mamba2']),scaler_sha256=sha256(result['scaler_path'])))
    destination=pipe.root(config)/'final_evaluation.json'
    if destination.exists():
        saved=read_json(destination)
        if saved.get('schema')!=SCHEMA or saved.get('identity')!=identity or saved.get('status')!='complete':raise ValueError('old/different final evaluation summary')
        return saved
    from .resources import prepare_resources
    from .evaluation import evaluate
    pipe._space(config,'evaluate',generation=1)
    report=evaluate(prepare_resources(config),store,catalog,result,generation=1)
    if report.get('status')!='complete':raise RuntimeError('final evaluation has failures; completion not committed')
    saved=dict(schema=SCHEMA,status='complete',identity=identity,final_block=blocks[-1],phase='post_dagger',
               policy_result=result,report=report,cumulative_training_performed=False)
    write_json(destination,saved)
    return saved


def run_all(config):
    """All100 current-block cycles, fixed holdouts, final eval; explicit real job."""
    pipe,store,catalog=_context(config)
    with _owned_lock(pipe.root(config),'.blockwise-run.lock'):
        pipe.collect(config,'validation-00000')
        for block in _train_blocks(store):run_block(config,block)
        pipe.collect(config,'test-00000')
        result=evaluate_final(config)
    return result
