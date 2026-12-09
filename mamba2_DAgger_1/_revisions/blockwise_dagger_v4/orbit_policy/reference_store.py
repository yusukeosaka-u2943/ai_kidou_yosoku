"""One immutable, content-verified NRL trajectory per case/physical provenance.

Reads resolve stable artifact IDs through the common location registry. Neither
missing references nor corrupt references are recalculated or substituted.
"""
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import json,os,re,uuid
import numpy as np
from . import SCHEMA,STORAGE_SCHEMA
from .io import array_fingerprint,atomic_npz,fingerprint,sha256


def decode_reference_times(metadata):
    """Exact lossless representation of the fixed integer1Hz TCG offset grid."""
    grid=metadata.get('time_grid')
    if (metadata.get('time_encoding')!='int64_arithmetic_grid_v1' or not isinstance(grid,dict)
            or grid.get('start')!=0 or grid.get('step')!=1 or grid.get('count')!=metadata.get('duration_sec',-1)+1
            or grid.get('dtype')!=np.dtype(np.int64).str or metadata.get('times_dtype')!=np.dtype(np.int64).str):
        raise ValueError('missing/invalid explicitly encoded reference time grid')
    values=np.arange(grid['count'],dtype=np.int64)
    if array_fingerprint(values)!=metadata.get('times_hash'):raise ValueError('reference time-grid content hash differs')
    return values


def normalise_provenance(provenance):
    if not isinstance(provenance,dict):raise ValueError('explicit reference provenance mapping required')
    value=deepcopy(provenance)
    for name in ('generation','policy_identity','policy','collection_kind','performance','work','work_dir'):
        value.pop(name,None)
    for name in ('native','native_settings'):
        if isinstance(value.get(name),dict):
            value[name]={k:v for k,v in value[name].items() if k not in ('verified_resource_hashes','resource_cache','work','work_dir') and not k.startswith('_') and not k.endswith('_cache')}
    return value


def _case_context(case,provenance):
    from .cases import parse_utc
    if not isinstance(case,dict) or not isinstance(case.get('patch'),dict):raise ValueError('reference requires the complete case')
    if not isinstance(case.get('id'),str) or not re.fullmatch(r'[A-Za-z0-9_-]+',case['id']):raise ValueError('unsafe/missing reference case ID')
    if case.get('split') not in ('train','validation','test'):raise ValueError('reference case split required')
    epoch=case['patch'].get('utc_start')
    if not isinstance(epoch,str):raise ValueError('reference requires explicit case UTC epoch')
    parse_utc(epoch)
    p=normalise_provenance(provenance)
    duration=p.get('duration_sec',p.get('duration'))
    if isinstance(duration,bool) or not isinstance(duration,int) or duration<50 or duration%50:raise ValueError('reference provenance requires the full case duration')
    resource=p.get('resource_identity',p.get('native_identity',p.get('collection_resource_identity')))
    if not resource:raise ValueError('reference physics/external-data content provenance required')
    model=p.get('model',p.get('reference_model','nrlmsis2.1'))
    if str(model).lower()!='nrlmsis2.1':raise ValueError('shared reference must be NRLMSIS 2.1')
    return dict(schema=SCHEMA,storage_schema=STORAGE_SCHEMA,case=deepcopy(case),epoch_utc=epoch,
        duration_sec=duration,time_scale='TCG',frame='GCRF',state_units=['m','m/s'],
        sample_interval_sec=1,model='nrlmsis2.1',provenance=p,provenance_hash=fingerprint(p))


def _block(case,block_id):
    if block_id is None and ('split_index' in case or 'block_id' in case):
        from .blocks import block_for_case
        return block_for_case(case)
    if block_id is not None and not re.fullmatch(re.escape(case['split'])+r'-[0-9]{5}',block_id):raise ValueError('reference block differs from case split')
    return block_id


def _compact(record):
    m=record['metadata']
    return {**{k:record[k] for k in ('artifact_id','sha256','size','kind','storage_schema','block_id')},
        **{k:m[k] for k in ('reference_id','identity','logical_key','provenance_hash','array_hash','times_hash')}}


@contextmanager
def _reference_lock(path):
    lock=path.with_name(path.name+'.lock');token=uuid.uuid4().hex
    with lock.open('x',encoding='utf-8') as handle:
        st=os.fstat(handle.fileno());handle.write(token);handle.flush();os.fsync(handle.fileno())
        try:yield
        finally:
            current=lock.lstat()
            if (current.st_dev,current.st_ino)!=(st.st_dev,st.st_ino) or lock.read_text()!=token:
                raise ValueError('reference ownership lock changed; preserved')
            lock.unlink()


class ReferenceStore:
    def __init__(self,store):self.store=store

    def find(self,case,*,provenance,block_id=None):
        context=_case_context(case,provenance);logical_key=fingerprint(context)
        record=self.store.find_artifact('nrl_reference',logical_key)
        if record is None:return None
        if record.get('block_id')!=_block(case,block_id):raise ValueError('reference block identity mismatch')
        descriptor=_compact(record)
        self.load(descriptor,case=case,provenance=provenance)
        return descriptor

    def put(self,case,reference,*,provenance,block_id=None):
        context=_case_context(case,provenance);block_id=_block(case,block_id)
        values=np.asarray(reference)
        if values.dtype.kind!='f' or values.dtype.itemsize!=8 or values.shape!=(context['duration_sec']+1,6):
            raise ValueError('reference must preserve full float64 six-state1Hz trajectory')
        if not np.isfinite(values).all():raise ValueError('nonfinite shared reference')
        times=np.arange(len(values),dtype=np.int64)
        logical_key=fingerprint(context)
        base={**context,'initial_state_si':values[0].tolist(),'array_hash':array_fingerprint(values),
            'times_hash':array_fingerprint(times),'state_dtype':values.dtype.str,'times_dtype':times.dtype.str,
            'shape':list(values.shape),'logical_key':logical_key,
            'time_encoding':'int64_arithmetic_grid_v1','time_grid':{'start':0,'step':1,'count':len(times),'dtype':times.dtype.str}}
        identity=fingerprint(base);reference_id='nrl-'+identity
        metadata={**base,'identity':identity,'reference_id':reference_id,'case_id':case['id'],'complete':True}
        previous=self.store.find_artifact('nrl_reference',logical_key)
        if previous is not None:
            descriptor=_compact(previous)
            loaded=self.load(descriptor,case=case,provenance=provenance)
            if array_fingerprint(loaded)!=base['array_hash']:raise ValueError('same reference context has different numeric content')
            if previous.get('block_id')!=block_id:raise ValueError('reference context assigned to another block')
            return descriptor
        directory=(self.store.root/'references') if block_id is None else self.store.root/'blocks'/block_id/'references'
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(reference_id+'.npz')
        with _reference_lock(path):
            if path.exists():
                # A completed same-content orphan may be indexed, never rewritten.
                with np.load(path,allow_pickle=False) as z:
                    m=json.loads(str(z['metadata_json'].item()))
                    if m!=metadata or array_fingerprint(z['states'])!=base['array_hash'] or array_fingerprint(decode_reference_times(m))!=base['times_hash']:
                        raise ValueError('orphan reference content/provenance differs; preserved')
            else:
                atomic_npz(path,states=values,metadata_json=np.array(json.dumps(metadata,sort_keys=True,allow_nan=False)))
            record=self.store.register_file(path,'nrl_reference',metadata=dict(logical_key=logical_key,
                reference_id=reference_id,identity=identity,provenance_hash=context['provenance_hash'],
                array_hash=base['array_hash'],times_hash=base['times_hash'],case_id=case['id'],complete=True),block_id=block_id)
        return _compact(record)

    def load(self,descriptor,case=None,provenance=None):
        if not isinstance(descriptor,dict) or descriptor.get('storage_schema')!=STORAGE_SCHEMA or descriptor.get('kind')!='nrl_reference':
            raise ValueError('old/malformed shared reference descriptor')
        record=self.store.get_record(descriptor['artifact_id'])
        for key in ('sha256','size','kind','block_id'):
            if descriptor.get(key)!=record.get(key):raise ValueError('reference descriptor/registry mismatch: '+key)
        for key in ('reference_id','identity','logical_key','provenance_hash','array_hash','times_hash'):
            if descriptor.get(key)!=record['metadata'].get(key):raise ValueError('reference provenance descriptor mismatch: '+key)
        path=self.store.resolve(descriptor['artifact_id'],expected_hash=descriptor['sha256'])
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!={'metadata_json','states'}:raise ValueError('unexpected/missing reference fields')
            m=json.loads(str(z['metadata_json'].item()));values=z['states'].copy();times=decode_reference_times(m)
        if m.get('schema')!=SCHEMA or m.get('storage_schema')!=STORAGE_SCHEMA:raise ValueError('old reference schema')
        context=_case_context(m['case'],m['provenance'])
        if any(m.get(k)!=v for k,v in context.items()):raise ValueError('reference case/time/physics metadata changed')
        if case is not None and m['case']!=case:raise ValueError('reference belongs to another case/epoch')
        if provenance is not None and normalise_provenance(provenance)!=m['provenance']:raise ValueError('reference physical provenance differs')
        if (values.dtype.str!=m['state_dtype'] or values.dtype.kind!='f' or values.dtype.itemsize!=8
                or values.shape!=(m['duration_sec']+1,6) or list(values.shape)!=m['shape'] or not np.isfinite(values).all()
                or times.dtype!=np.dtype(np.int64) or not np.array_equal(times,np.arange(len(values)))):
            raise ValueError('reference precision/shape/dense TCG grid mismatch')
        if values[0].tolist()!=m['initial_state_si'] or array_fingerprint(values)!=m['array_hash'] or array_fingerprint(times)!=m['times_hash']:
            raise ValueError('reference initial state/array content hash differs')
        base={k:v for k,v in m.items() if k not in ('identity','reference_id','case_id','complete')}
        if fingerprint(base)!=m['identity'] or m['reference_id']!='nrl-'+m['identity']:
            raise ValueError('reference full identity differs')
        if any(m.get(k)!=descriptor.get(k) for k in ('identity','reference_id','logical_key','provenance_hash','array_hash','times_hash')):
            raise ValueError('reference descriptor does not identify saved content')
        return values
