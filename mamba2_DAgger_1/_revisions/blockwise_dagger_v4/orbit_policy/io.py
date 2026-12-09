"""Atomic new-schema persistence; no dummy labels on validation or test."""
from pathlib import Path
import gzip,hashlib,json,os,random,uuid
import numpy as np

def _encode(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__)

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False,default=_encode).encode()).hexdigest()

def array_fingerprint(value):
    """Bit-preserving digest including dtype/shape; NaN teacher masks are valid."""
    value=np.asarray(value)
    if value.dtype.hasobject:raise ValueError('object arrays forbidden')
    h=hashlib.sha256(fingerprint(dict(dtype=value.dtype.str,shape=list(value.shape))).encode())
    h.update(np.ascontiguousarray(value).tobytes(order='C'))
    return h.hexdigest()

def read_json(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write_json(path,value):
    from .contracts import ensure_output_path
    path=ensure_output_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('x',encoding='utf-8',newline='\n') as handle:
            json.dump(value,handle,ensure_ascii=False,allow_nan=False,default=_encode,indent=2)
            handle.write('\n');handle.flush();os.fsync(handle.fileno())
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def atomic_npz(path,**arrays):
    from .contracts import ensure_output_path
    path=ensure_output_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('xb') as handle:
            np.savez_compressed(handle,**arrays);handle.flush();os.fsync(handle.fileno())
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

def decode_teacher_status(value):
    if isinstance(value,(str,np.str_)):
        row={'status':str(value)} if str(value) in ('converged','budget_limited','unidentifiable','failed') else json.loads(str(value))
    elif isinstance(value,dict):row=dict(value)
    else:raise ValueError('invalid teacher status representation')
    if not isinstance(row,dict) or row.get('status') not in ('converged','budget_limited','unidentifiable','failed'):raise ValueError('unknown teacher status')
    return row

def validate_episode(e):
    from . import SCHEMA
    from .timing import Grid
    if e.get('schema')!=SCHEMA:raise ValueError('old/incompatible episode schema')
    if {'actions','behavior_actions','candidate_actions'}.intersection(e):raise ValueError('legacy action aliases are forbidden; actual and teacher S must be separate')
    for key in ('case','id','case_id','split','generation','complete','duration_sec','collection_kind','native_identity'):
        if key not in e:raise ValueError('missing episode metadata: '+key)
    case=e['case'];split=e['split'];generation=e['generation']
    if not isinstance(case,dict) or not isinstance(case.get('patch'),dict) or case.get('id')!=e['id'] or e['case_id']!=e['id'] or case.get('split')!=split:
        raise ValueError('case identity/split mismatch')
    if split not in ('train','validation','test') or isinstance(generation,bool) or not isinstance(generation,int) or generation<0:raise ValueError('invalid split/generation')
    if not isinstance(e['complete'],bool):raise ValueError('complete must be boolean')
    grid=Grid(e['duration_sec'])
    for key in ('update_interval_sec','feature_interval_sec'):
        if e.get(key)!=50:raise ValueError('old one-second history/control data is forbidden')
    if e.get('position_sample_interval_sec')!=1:raise ValueError('dense positions must be sampled every second')
    if e.get('history_startup')!='repeat_initial_v1':raise ValueError('history startup mismatch')
    for key in ('times','states','reference','feature_times','features','decision_times','applied_S','history_valid_points','history_padded_points'):
        value=e.get(key)
        if not isinstance(value,np.ndarray) or value.dtype.hasobject:raise ValueError('missing/non-array field: '+key)
        if not np.isfinite(value).all():raise ValueError('nonfinite field: '+key)
    for key in ('states','reference','features','applied_S'):
        if e[key].dtype.kind!='f' or e[key].dtype.itemsize!=8:raise ValueError('float64 precision required: '+key)
    times=e['times'];n=len(times)
    if times.ndim!=1 or n<1 or not np.issubdtype(times.dtype,np.integer) or not np.array_equal(times,np.arange(n)):raise ValueError('dense times must be exact contiguous TCG seconds')
    end=n-1
    if end%50 or end>grid.duration_sec or (e['complete'] and end!=grid.duration_sec):raise ValueError('episode prefix must end on a 50-second boundary')
    k=end//50
    if e['states'].shape!=(n,6) or e['reference'].shape!=(n,6):raise ValueError('dense SI state shape mismatch')
    if not np.array_equal(e['states'][0],e['reference'][0]):raise ValueError('initial NRL and DTM states differ')
    if not np.array_equal(e['feature_times'],np.arange(0,end+1,50)) or e['features'].shape!=(k+1,19):raise ValueError('features must lie on the 50-second grid')
    if not np.array_equal(e['decision_times'],np.arange(0,end,50)) or e['applied_S'].shape!=(k,):raise ValueError('held control/decision alignment mismatch')
    for key in ('feature_times','decision_times','history_valid_points','history_padded_points'):
        if not np.issubdtype(e[key].dtype,np.integer):raise ValueError('integer grid/count required: '+key)
    valid=np.minimum(np.arange(k+1)+1,60)
    if not np.array_equal(e['history_valid_points'],valid) or not np.array_equal(e['history_padded_points'],60-valid):raise ValueError('history valid/padded counts mismatch')
    if k and not np.array_equal(e['features'][1:,13],e['applied_S']):raise ValueError('previous S differs from actually held control')
    if 'reference_times' in e and not np.array_equal(e['reference_times'],times):raise ValueError('NRL times differ')
    if e['collection_kind'] not in ('initial_s1','self_rollout'):raise ValueError('unknown collection kind')
    if e['collection_kind']=='initial_s1' and (generation!=0 or e.get('policy_identity') is not None or not np.all(e['applied_S']==1.)):
        raise ValueError('initial trajectory must stay S=1 independently of teacher')
    teacher_keys={key for key in e if key.startswith('teacher_')}
    role=e.get('data_role','collection')
    if role not in ('collection','evaluation'):raise ValueError('unknown episode data role')
    if role=='collection' and generation and split!='train':raise ValueError('additional collection must be train only')
    if split!='train' or role=='evaluation':
        if teacher_keys:raise ValueError('validation/test must not contain teacher labels or placeholder teacher fields')
    else:
        for key in ('teacher_S','teacher_valid','teacher_identifiable','teacher_status'):
            if key not in e:raise ValueError('train requires explicit teacher data: '+key)
        labels=e['teacher_S'];mask=e['teacher_valid'];identified=e['teacher_identifiable'];status=e['teacher_status']
        if not isinstance(labels,np.ndarray) or labels.shape!=(k,) or labels.dtype.kind!='f' or labels.dtype.itemsize!=8:raise ValueError('teacher S float64 shape/precision mismatch')
        if not isinstance(mask,np.ndarray) or mask.dtype!=bool or mask.shape!=(k,) or not isinstance(identified,np.ndarray) or identified.dtype!=bool or identified.shape!=(k,):raise ValueError('explicit boolean teacher masks required')
        if len(status)!=k:raise ValueError('teacher status count mismatch')
        codes=[decode_teacher_status(v)['status'] for v in status]
        if np.isinf(labels).any() or not np.isfinite(labels[mask]).all() or np.any(mask & ~identified):raise ValueError('invalid usable teacher labels')
        for j,s in enumerate(codes):
            if s in ('failed','unidentifiable') and mask[j]:raise ValueError('failed/unidentifiable teacher cannot enter regression')
            if not np.isfinite(labels[j]) and s not in ('failed','unidentifiable'):raise ValueError('missing S requires explicit failed/unidentifiable status')
    from .position_response import validate_position_response
    if split=='train' and role=='collection':validate_position_response(e)
    elif any(key.startswith('position_response_') for key in e) or 'response_schema' in e:raise ValueError('nontrain/evaluation must not contain position response targets')
    return e

def _reference_provenance(episode):
    original=episode.get('provenance',{})
    result={key:original[key] for key in ('native_settings','space_weather','physics','integration','experiment_profile') if key in original}
    result.update(duration_sec=episode['duration_sec'],resource_identity=episode.get('collection_resource_identity',episode['native_identity']),model='nrlmsis2.1')
    return result


def _episode_parts(episode,descriptor):
    from . import STORAGE_SCHEMA
    arrays={};metadata={}
    for key,value in episode.items():
        if key in ('reference','reference_descriptor','storage_schema','content_identity','episode_logical_key','artifact_id'):continue
        if isinstance(value,np.ndarray):
            if value.dtype.hasobject:raise ValueError('object arrays forbidden')
            arrays[key]=value
        else:metadata[key]=value
    metadata.update(storage_schema=STORAGE_SCHEMA,reference_descriptor=descriptor)
    content=fingerprint(dict(metadata=metadata,arrays={k:array_fingerprint(v) for k,v in sorted(arrays.items())}))
    return arrays,metadata,content


def episode_logical_key(case,generation,*,duration_sec,data_role='collection',complete=True,end_TCG=None):
    from . import SCHEMA
    return fingerprint(dict(schema=SCHEMA,case=case,generation=generation,data_role=data_role,
        complete=bool(complete),end_TCG=duration_sec if end_TCG is None else end_TCG))


def find_episode(store,case,generation,*,duration_sec,data_role='collection',identity=None,policy_identity=None):
    """Location-independent completed episode lookup; identity changes fail closed."""
    key=episode_logical_key(case,generation,duration_sec=duration_sec,data_role=data_role)
    record=store.find_artifact('episode',key)
    if record is None:return None
    path=store.resolve(record['artifact_id'],record['sha256'])
    episode=load_episode(path,store=store)
    if episode['case']!=case or episode['generation']!=generation or episode.get('data_role','collection')!=data_role:
        raise ValueError('completed episode logical identity differs')
    if identity is not None and episode.get('identity')!=identity:raise ValueError('completed episode propagation/configuration identity differs')
    if policy_identity is not None and episode.get('policy_identity')!=policy_identity:raise ValueError('completed episode policy identity differs')
    return {**{k:record[k] for k in ('artifact_id','sha256','size','kind','storage_schema','block_id')},
        'reference_descriptor':episode['reference_descriptor'],'content_identity':record['metadata']['content_identity']}


def save_episode(path,episode,*,store=None,reference_descriptor=None):
    """Write one immutable episode; dense NRL states live in one shared artifact.

    A partial episode must explicitly refer to an already completed full NRL
    artifact. Production progress uses append-only journals, never this API.
    """
    from . import STORAGE_SCHEMA
    from .artifacts import discover_store
    from .reference_store import ReferenceStore
    from .contracts import ensure_output_path
    validate_episode(episode)
    path=ensure_output_path(path)
    store=discover_store(path,create=True) if store is None else store
    refs=ReferenceStore(store)
    descriptor=reference_descriptor or episode.get('reference_descriptor')
    if descriptor is None:
        if not episode['complete']:raise ValueError('partial episode requires a complete shared reference descriptor; use a journal')
        descriptor=refs.put(episode['case'],episode['reference'],provenance=_reference_provenance(episode),block_id=episode.get('block_id'))
    reference=refs.load(descriptor,case=episode['case'])
    if (len(reference)!=episode['duration_sec']+1 or not np.array_equal(reference[:len(episode['times'])],episode['reference'])
            or reference.dtype.str!=episode['reference'].dtype.str):
        raise ValueError('shared reference differs from the episode array/time/precision')
    arrays,metadata,content=_episode_parts(episode,descriptor)
    logical_key=episode_logical_key(episode['case'],episode['generation'],duration_sec=episode['duration_sec'],
        data_role=episode.get('data_role','collection'),complete=episode['complete'],end_TCG=int(episode['times'][-1]))
    metadata.update(content_identity=content,episode_logical_key=logical_key)
    kind='episode' if episode['complete'] else 'episode_prefix'
    existing=store.find_artifact(kind,logical_key)
    if existing is not None:
        if existing['metadata'].get('content_identity')!=content:
            raise FileExistsError('immutable logical episode differs; prior artifact preserved')
        prior_path=store.resolve(existing['artifact_id'],existing['sha256'])
        load_episode(prior_path,store=store)
        return {**{k:existing[k] for k in ('artifact_id','sha256','size','kind','storage_schema','block_id')},
            'reference_descriptor':descriptor,'content_identity':content}
    if path.exists():
        with np.load(path,allow_pickle=False) as saved:
            if 'metadata_json' not in saved.files:raise ValueError('old/unrecognized episode exists; preserved')
            m=json.loads(str(saved['metadata_json'].item()))
            if m.get('storage_schema')!=STORAGE_SCHEMA or m.get('content_identity')!=content:
                raise FileExistsError('immutable episode differs; use a journal or new output, existing file preserved')
        # Validate bytes and the actual reconstructed arrays, not metadata alone.
        load_episode(path,store=store,_allow_unregistered=True)
    else:
        arrays['metadata_json']=np.array(json.dumps(metadata,default=_encode,allow_nan=False,sort_keys=True))
        atomic_npz(path,**arrays)
    block=episode.get('block_id',descriptor.get('block_id'))
    record=store.register_file(path,'episode' if episode['complete'] else 'episode_prefix',metadata=dict(
        logical_key=logical_key,content_identity=content,case_id=episode['case_id'],generation=episode['generation'],
        data_role=episode.get('data_role','collection'),complete=episode['complete'],reference_id=descriptor['reference_id'],
        reference_artifact_id=descriptor['artifact_id'],identity=episode.get('identity')),block_id=block)
    return {**{k:record[k] for k in ('artifact_id','sha256','size','kind','storage_schema','block_id')},
        'reference_descriptor':descriptor,'content_identity':content}


def load_episode(path,*,store=None,_allow_unregistered=False):
    from . import SCHEMA,STORAGE_SCHEMA
    from .artifacts import discover_store
    from .reference_store import ReferenceStore
    path=Path(path).resolve()
    store=discover_store(path,create=False) if store is None else store
    with np.load(path,allow_pickle=False) as z:
        if 'metadata_json' not in z.files:raise ValueError('missing episode metadata')
        meta=json.loads(str(z['metadata_json'].item()))
        if meta.get('schema')!=SCHEMA or meta.get('storage_schema')!=STORAGE_SCHEMA:
            raise ValueError('old/mixed episode format; use explicit legacy reader')
        if 'reference' in z.files:raise ValueError('v2 episode must not embed a duplicated NRL array')
        arrays={k:z[k].copy() for k in z.files if k!='metadata_json'}
    expected=meta.pop('content_identity',None);logical_key=meta.pop('episode_logical_key',None)
    if fingerprint(dict(metadata=meta,arrays={k:array_fingerprint(v) for k,v in sorted(arrays.items())}))!=expected:
        raise ValueError('episode array/metadata content identity mismatch')
    kind='episode' if meta['complete'] else 'episode_prefix'
    record=store.find_artifact(kind,logical_key)
    if record is None:
        if not _allow_unregistered:raise ValueError('episode is not registered; explicit finalization required')
    else:
        resolved=store.resolve(record['artifact_id'],record['sha256'])
        if resolved!=path:raise ValueError('episode path is not its registered primary location')
        if record['metadata'].get('content_identity')!=expected:raise ValueError('episode registered content differs')
    descriptor=meta.get('reference_descriptor')
    reference=ReferenceStore(store).load(descriptor,case=meta['case'])
    if len(reference)!=meta['duration_sec']+1:raise ValueError('shared NRL duration differs')
    end=len(arrays.get('times',[]))
    if not 1<=end<=len(reference):raise ValueError('episode/reference prefix length mismatch')
    episode={**meta,**arrays,'reference':reference[:end].copy()}
    if record is not None:episode['artifact_id']=record['artifact_id']
    return validate_episode(episode)


def load_legacy_episode(path):
    """Explicit read-only inspection, never accepted as v2 learning data."""
    from . import LEGACY_SCHEMA
    with np.load(path,allow_pickle=False) as z:
        if 'metadata_json' not in z.files:raise ValueError('missing legacy metadata')
        meta=json.loads(str(z['metadata_json'].item()))
        if meta.get('schema')!=LEGACY_SCHEMA or 'reference' not in z.files:
            raise ValueError('not the explicitly supported legacy embedded-reference format')
        result={**meta,**{k:z[k].copy() for k in z.files if k!='metadata_json'}}
    if result['states'].shape!=result['reference'].shape or result['reference'].ndim!=2 or result['reference'].shape[1]!=6:
        raise ValueError('malformed legacy trajectory')
    result['legacy_read_only']=True
    return result


def iter_records(paths):
    for path in paths:
        path=Path(path);opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt',encoding='utf-8') as handle:
            for line in handle:
                if line.strip():yield json.loads(line)

def validate_teacher_audit(episode,descriptor,store):
    """Check recorded teacher context, never recompute candidate physics."""
    from . import SCHEMA
    from .features import history_window
    if episode['split']!='train' or episode.get('data_role','collection')!='collection':
        if descriptor is not None:raise ValueError('nontrain/evaluation must not contain teacher audit')
        return dict(records=0,record_mode=None,candidate_physics_recomputed=False)
    if not isinstance(descriptor,dict):raise ValueError('train requires teacher audit descriptor')
    registered=store.get_record(descriptor['artifact_id'])
    if registered['kind'] not in ('teacher_audit','teacher_records'):raise ValueError('not a teacher audit artifact')
    m=registered['metadata']
    if (m.get('case_id')!=episode['case_id'] or m.get('generation')!=episode['generation'] or not m.get('complete')):
        raise ValueError('teacher audit artifact metadata differs')
    path=store.resolve(descriptor['artifact_id'],descriptor['sha256'])
    count=0;mode=None
    for index,row in enumerate(iter_records([path])):
        if index>=len(episode['decision_times']):raise ValueError('teacher audit exceeds completed episode')
        t=int(episode['decision_times'][index])
        if (row.get('schema')!=SCHEMA or row.get('case_id')!=episode['case_id'] or row.get('split')!='train'
                or row.get('generation')!=episode['generation'] or row.get('t_TCG')!=t
                or row.get('history_row_index')!=index or row.get('history_fingerprint')!=fingerprint(history_window(episode['features'],index,60))
                or row.get('applied_S')!=episode['applied_S'][index]):raise ValueError('teacher audit context differs')
        if not np.array_equal(np.asarray(row.get('initial_state_si')),episode['states'][t]):raise ValueError('teacher audit initial state differs')
        if episode['teacher_valid'][index]:
            if row.get('teacher_S')!=episode['teacher_S'][index]:raise ValueError('teacher audit label differs')
        elif row.get('teacher_S') is not None:raise ValueError('invalid teacher audit label must not be fabricated')
        if row.get('status')!=decode_teacher_status(episode['teacher_status'][index])['status']:raise ValueError('teacher audit status differs')
        expected=episode.get('reference_descriptor')
        ref=row.get('reference_descriptor',{})
        if not expected or any(ref.get(k)!=expected.get(k) for k in ('artifact_id','sha256','reference_id')):
            raise ValueError('teacher audit NRL reference differs')
        if row.get('physical_resource_identity')!=episode['native_identity']:raise ValueError('teacher audit physical resource identity differs')
        from .position_response import RESPONSE_KEYS,response_from_record
        expected_response={key:np.asarray(episode[key][index]) for key in RESPONSE_KEYS}
        response_hash=fingerprint({key:array_fingerprint(value) for key,value in expected_response.items()})
        if row.get('position_response_fingerprint')!=response_hash:raise ValueError('teacher audit position response fingerprint differs')
        if row.get('record_mode')=='full':
            reconstructed=response_from_record(row,episode['position_response_S'].shape[1])
            if fingerprint({key:array_fingerprint(np.asarray(value)) for key,value in reconstructed.items()})!=response_hash:
                raise ValueError('teacher candidate responses differ from episode targets')
        algorithm=row.get('algorithm')
        if not isinstance(algorithm,dict) or any(not algorithm.get(k) for k in ('name','version','determinism','source_sha256')):
            raise ValueError('teacher algorithm/reproducibility provenance incomplete')
        if algorithm.get('settings')!=episode.get('teacher_search_provenance'):raise ValueError('teacher audit search settings differ')
        current_mode=row.get('record_mode')
        if current_mode not in ('full','audit') or (mode is not None and current_mode!=mode):raise ValueError('teacher audit record mode missing/mixed')
        mode=current_mode
        if m.get('record_mode',mode)!=mode:raise ValueError('teacher audit mode differs from artifact metadata')
        if mode=='audit':
            if row.get('candidate_details_omitted') is not True or 'candidates' in row or not row.get('omitted_fields') or not row.get('reproduction'):
                raise ValueError('compact audit must explicitly describe omitted detail')
            if not isinstance(row.get('attempted_S'),list) or not isinstance(row.get('candidate_details_sha256'),str):
                raise ValueError('compact audit attempt/hash summary missing')
        elif row.get('candidate_details_omitted') is not False or not isinstance(row.get('candidates'),list):
            raise ValueError('full audit candidate details are missing')
        count+=1
    if count!=len(episode['decision_times']):raise ValueError('teacher audit incomplete')
    return dict(records=count,record_mode=mode,candidate_physics_recomputed=False)


class RecordWriter:
    def __init__(self,path,retain_before_t=None,retain_count=None):
        from .contracts import ensure_output_path
        self.path=ensure_output_path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.count=0
        if self.path.exists() and retain_before_t is not None:
            tmp=self.path.with_name(self.path.name+'.'+uuid.uuid4().hex+'.tmp.gz')
            try:
                with gzip.open(tmp,'wt',encoding='utf-8') as out:
                    for row in iter_records([self.path]):
                        if retain_count is not None and self.count>=retain_count:break
                        if row['t_TCG']>=retain_before_t:break
                        out.write(json.dumps(row,default=_encode,allow_nan=False)+'\n');self.count+=1
                if retain_count is not None and self.count!=retain_count:raise ValueError('teacher trace does not cover checkpoint')
                os.replace(tmp,self.path)
            finally:tmp.unlink(missing_ok=True)
        elif self.path.exists():self.count=sum(1 for _ in iter_records([self.path]))
        self.handle=self.path.open('ab')
    def __call__(self,row):
        raw=(json.dumps(row,default=_encode,allow_nan=False)+'\n').encode()
        self.handle.write(gzip.compress(raw,compresslevel=3,mtime=0));self.handle.flush();os.fsync(self.handle.fileno());self.count+=1
    def close(self):self.handle.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def capture_rng():
    import torch
    state=np.random.get_state()
    result={'python':random.getstate(),'numpy':[state[0],state[1].tolist(),*state[2:]],'torch_cpu':torch.get_rng_state().tolist()}
    if torch.cuda.is_available():result['torch_cuda']=[x.tolist() for x in torch.cuda.get_rng_state_all()]
    return result

def restore_rng(saved):
    import torch
    def tuples(x):return tuple(tuples(v) for v in x) if isinstance(x,(list,tuple)) else x
    random.setstate(tuples(saved['python']));s=saved['numpy'];np.random.set_state((s[0],np.asarray(s[1],dtype=np.uint32),*s[2:]));torch.set_rng_state(torch.tensor(saved['torch_cpu'],dtype=torch.uint8))
    if saved.get('torch_cuda'):
        if not torch.cuda.is_available():raise ValueError('CUDA RNG cannot restore on CPU')
        torch.cuda.set_rng_state_all([torch.tensor(x,dtype=torch.uint8) for x in saved['torch_cuda']])
