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
        if not isinstance(labels,np.ndarray) or labels.shape!=(k,) or labels.dtype.hasobject:raise ValueError('teacher S shape mismatch')
        if not isinstance(mask,np.ndarray) or mask.dtype!=bool or mask.shape!=(k,) or not isinstance(identified,np.ndarray) or identified.dtype!=bool or identified.shape!=(k,):raise ValueError('explicit boolean teacher masks required')
        if len(status)!=k:raise ValueError('teacher status count mismatch')
        codes=[decode_teacher_status(v)['status'] for v in status]
        if np.isinf(labels).any() or not np.isfinite(labels[mask]).all() or np.any(mask & ~identified):raise ValueError('invalid usable teacher labels')
        for j,s in enumerate(codes):
            if s in ('failed','unidentifiable') and mask[j]:raise ValueError('failed/unidentifiable teacher cannot enter regression')
            if not np.isfinite(labels[j]) and s not in ('failed','unidentifiable'):raise ValueError('missing S requires explicit failed/unidentifiable status')
    return e

def save_episode(path,episode):
    validate_episode(episode)
    arrays={};metadata={}
    for key,value in episode.items():
        if isinstance(value,np.ndarray):
            if value.dtype.hasobject:raise ValueError('object arrays forbidden')
            arrays[key]=value
        else:metadata[key]=value
    arrays['metadata_json']=np.array(json.dumps(metadata,default=_encode,allow_nan=False))
    atomic_npz(path,**arrays)

def load_episode(path):
    with np.load(path,allow_pickle=False) as arrays:
        if 'metadata_json' not in arrays.files:raise ValueError('missing episode metadata')
        meta=json.loads(str(arrays['metadata_json'].item()))
        e={**meta,**{k:arrays[k].copy() for k in arrays.files if k!='metadata_json'}}
    return validate_episode(e)

def iter_records(paths):
    for path in paths:
        path=Path(path);opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt',encoding='utf-8') as handle:
            for line in handle:
                if line.strip():yield json.loads(line)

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
