"""Append-only fifty-second journals and conservative generation-file cleanup.

Only explicit save/cleanup calls write. Journals never embed shared NRL arrays.
A committed cursor authenticates every prefix; orphan tails are not adopted.
Training best/last checkpoints are outside this module's cleanup domain.
"""
from contextlib import contextmanager
from copy import deepcopy
import json
import io
import hashlib
import os
from pathlib import Path
import random
import re
import uuid

import numpy as np

from . import SCHEMA
from .contracts import ensure_output_path
from .io import atomic_npz, fingerprint, read_json, sha256, validate_episode, write_json

JOURNAL_SCHEMA = "orbit-generation-append-journal-v3-response"
DENSE = {"times", "states", "reference_times"}
FEATURE = {"features", "feature_times", "history_valid_points", "history_padded_points"}
DECISION = {"decision_times", "applied_S", "teacher_S", "teacher_valid", "teacher_identifiable", "teacher_status", "position_response_S", "position_response_J_m2", "position_response_count", "position_response_interval_valid"}
IMMUTABLE = {"schema", "id", "case_id", "case", "split", "generation", "data_role", "identity",
             "duration_sec", "update_interval_sec", "feature_interval_sec", "position_sample_interval_sec",
             "history_startup", "collection_kind", "policy_identity", "native_identity", "reference_identity",
             "collection_resource_identity", "native_identity_scope", "action_semantics", "reference_kind",
             "reference_model", "teacher_search_provenance", "response_schema", "provenance", "policy_inference"}


def _rng():
    state=np.random.get_state()
    return {"python":random.getstate(), "numpy":[state[0],state[1].tolist(),*state[2:]],
            "policy":"frozen deterministic stateless inference; no stochastic policy sampling"}


def _restore_rng(state):
    def tuples(value):return tuple(tuples(v) for v in value) if isinstance(value,(list,tuple)) else value
    random.setstate(tuples(state["python"]))
    saved=state["numpy"]
    np.random.set_state((saved[0],np.asarray(saved[1],dtype=np.uint32),*saved[2:]))


def _same_array(left,right):
    a,b=np.asarray(left),np.asarray(right)
    if a.shape!=b.shape:return False
    if a.dtype.kind not in 'US' and a.dtype.str!=b.dtype.str:return False
    return np.array_equal(a,b,equal_nan=True) if a.dtype.kind in 'fc' and b.dtype.kind in 'fc' else np.array_equal(a,b)


def _json(value):
    def encode(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,Path):return str(v)
        raise TypeError(type(v).__name__)
    return json.dumps(value,sort_keys=True,allow_nan=False,default=encode)


def _arrays_hash(arrays):
    import hashlib
    h=hashlib.sha256()
    for name,value in sorted(arrays.items()):
        a=np.asarray(value)
        h.update(name.encode());h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(a.tobytes(order="C"))
    return h.hexdigest()


def _read_npz(path,expected=None):
    if expected is not None and sha256(path)!=expected:raise ValueError("journal data hash mismatch: "+path.name)
    with np.load(path,allow_pickle=False) as archive:
        arrays={key:archive[key].copy() for key in archive.files if key!="journal_metadata_json"}
        metadata=json.loads(str(archive["journal_metadata_json"].item()))
    if metadata.get("journal_schema")!=JOURNAL_SCHEMA or any(v.dtype.hasobject for v in arrays.values()):
        raise ValueError("old/malformed journal chunk")
    return arrays,metadata


def _json_checksum(value):return fingerprint({key:item for key,item in value.items() if key!="checksum"})


class _Journal:
    kind=None
    def __init__(self,directory,*,identity=None):
        self.directory=ensure_output_path(directory);self.identity=identity
        self.header_path=self.directory/"header.json";self.cursor_path=self.directory/"checkpoint.json"
        self.pack_path=self.directory/"frames.dat";self._recovery_events=[]
    @property
    def exists(self):return self.cursor_path.is_file()
    @contextmanager
    def _write_lock(self):
        self.directory.mkdir(parents=True,exist_ok=True)
        lock=self.directory/".journal.lock";token=uuid.uuid4().hex
        with lock.open("x",encoding="utf-8") as handle:
            handle.write(token);handle.flush();os.fsync(handle.fileno());stat=os.fstat(handle.fileno())
            try:yield
            finally:
                current=lock.lstat()
                if ((current.st_dev,current.st_ino)!=(stat.st_dev,stat.st_ino) or lock.read_text()!=token):
                    raise RuntimeError("journal lock ownership changed; retained")
                lock.unlink()
    def _pack(self):
        if self.pack_path.is_symlink() or self.pack_path.resolve().parent!=self.directory:
            raise ValueError("journal pack path escapes owner")
        return self.pack_path
    def _read_frame(self,frame):
        path=self._pack();offset,length=frame.get("offset"),frame.get("length")
        if (isinstance(offset,bool) or not isinstance(offset,int) or offset<0 or isinstance(length,bool)
                or not isinstance(length,int) or length<=0 or offset+length>path.stat().st_size):
            raise ValueError("journal frame offset/length outside pack")
        with path.open("rb") as handle:handle.seek(offset);raw=handle.read(length)
        if hashlib.sha256(raw).hexdigest()!=frame.get("sha256"):raise ValueError("journal frame hash mismatch")
        with np.load(io.BytesIO(raw),allow_pickle=False) as archive:
            arrays={key:archive[key].copy() for key in archive.files if key!="journal_metadata_json"}
            metadata=json.loads(str(archive["journal_metadata_json"].item()))
        if metadata.get("journal_schema")!=JOURNAL_SCHEMA or any(v.dtype.hasobject for v in arrays.values()):
            raise ValueError("old/malformed journal frame")
        return arrays,metadata
    def _append_frame(self,arrays,metadata,*,initialize=False):
        buffer=io.BytesIO();np.savez_compressed(buffer,**arrays,journal_metadata_json=np.asarray(_json(metadata)))
        raw=buffer.getvalue();path=self._pack()
        with path.open("xb" if initialize else "ab") as handle:
            offset=handle.tell();handle.write(raw);handle.flush();os.fsync(handle.fileno())
        return dict(offset=offset,length=len(raw),sha256=hashlib.sha256(raw).hexdigest(),t0=metadata["t0"],t1=metadata["t1"])
    def _load(self):
        header=read_json(self.header_path);cursor=read_json(self.cursor_path)
        if (header.get("journal_schema")!=JOURNAL_SCHEMA or cursor.get("journal_schema")!=JOURNAL_SCHEMA
                or header.get("kind")!=self.kind or cursor.get("kind")!=self.kind
                or cursor.get("header_sha256")!=sha256(self.header_path)
                or cursor.get("journal_id")!=header.get("journal_id") or cursor.get("checksum")!=_json_checksum(cursor)):
            raise ValueError("journal header/cursor integrity mismatch")
        if self.identity is not None and header["identity"]!=self.identity:raise ValueError("journal identity differs")
        t=cursor["t_TCG"]
        if isinstance(t,bool) or not isinstance(t,int) or t<0 or t%50:raise ValueError("invalid journal cursor time")
        if len(cursor["chunks"])!=t//50:raise ValueError("journal cursor/frame count differs")
        initial,meta=self._read_frame(header["initial"])
        if header["initial"]["offset"]!=0 or meta.get("journal_id")!=header["journal_id"] or meta.get("t0")!=0 or meta.get("t1")!=0:
            raise ValueError("journal initial-row identity differs")
        end=header["initial"]["length"]
        arrays={key:[value] for key,value in initial.items()};audits=[header.get("initial_audit")]
        for index,row in enumerate(cursor["chunks"]):
            if row.get("t0")!=index*50 or row.get("t1")!=(index+1)*50 or row.get("offset")!=end:
                raise ValueError("journal frame times/offsets differ")
            data,meta=self._read_frame(row)
            if (meta.get("journal_id")!=header["journal_id"] or meta.get("t0")!=row["t0"] or meta.get("t1")!=row["t1"]
                    or set(data)!=set(initial)):raise ValueError("journal frame context differs")
            for key,value in data.items():arrays[key].append(value)
            audits.append(meta.get("feature_audit"));end=row["offset"]+row["length"]
        result={key:np.concatenate(values,axis=0) for key,values in arrays.items()}
        if cursor.get("committed_end")!=end or cursor.get("prefix_array_hash")!=_arrays_hash(result):
            raise ValueError("journal committed prefix content differs")
        # Any remaining physical bytes are explicitly uncommitted and never read as states.
        if self._pack().stat().st_size<end:raise ValueError("journal pack is truncated")
        return header,cursor,result,audits
    def _rollback_tail(self,cursor):
        path=self._pack();end=cursor["committed_end"];size=path.stat().st_size
        if size>end:
            h=hashlib.sha256()
            with path.open("rb") as handle:
                handle.seek(end)
                for data in iter(lambda:handle.read(1024*1024),b''):h.update(data)
            # Only after _load authenticated all committed frames under the exclusive lock.
            with path.open("r+b") as handle:handle.truncate(end);handle.flush();os.fsync(handle.fileno())
            self._recovery_events.append(dict(offset=end,length=size-end,sha256=h.hexdigest(),action="rollback_uncommitted_owned_pack_tail"))
    def _initialize(self,initial,header_metadata,initial_audit=None):
        if self.header_path.exists() or self.cursor_path.exists():raise ValueError("unfinished journal initialization preserved; inspect before restart")
        journal_id=uuid.uuid4().hex
        metadata={"journal_schema":JOURNAL_SCHEMA,"journal_id":journal_id,"t0":0,"t1":0}
        frame=self._append_frame(initial,metadata,initialize=True)
        header={"journal_schema":JOURNAL_SCHEMA,"kind":self.kind,"journal_id":journal_id,
                "identity":self.identity,"pack":"frames.dat","initial":frame,
                "initial_audit":initial_audit,"metadata":header_metadata}
        write_json(self.header_path,header);return header
    def _commit(self,header,chunks,t,arrays,dynamic,complete,current_state,previous_S=None):
        end=chunks[-1]["offset"]+chunks[-1]["length"] if chunks else header["initial"]["length"]
        cursor={"journal_schema":JOURNAL_SCHEMA,"kind":self.kind,"journal_id":header["journal_id"],
                "header_sha256":sha256(self.header_path),"t_TCG":t,"chunks":chunks,"committed_end":end,
                "prefix_array_hash":_arrays_hash(arrays),"dynamic":dynamic,"complete":bool(complete),
                "current_state_si":np.asarray(current_state).tolist(),"previous_S":previous_S,
                "committed_dense_rows":t+1,"committed_feature_rows":t//50+1,"rng_state":_rng(),
                "recovery_events":self._recovery_events[-20:],
                "uncommitted_tail_policy":"exclude; rollback owned uncommitted tail only after authenticated prefix"}
        cursor["checksum"]=_json_checksum(cursor);write_json(self.cursor_path,cursor);return cursor
    def cleanup_files(self):
        self._load()
        files=[self.header_path,self.cursor_path,self._pack()]
        return [dict(path=str(p),sha256=sha256(p),bytes=p.stat().st_size,journal_kind=self.kind) for p in files]


class EpisodeJournal(_Journal):
    kind="episode"
    def __init__(self,directory,*,store=None,identity=None,reference_descriptor=None):
        super().__init__(directory,identity=identity)
        self.store=store;self.reference_descriptor=deepcopy(reference_descriptor)
    def _reference(self,descriptor,case):
        from .reference_store import ReferenceStore
        if self.store is None:
            from .artifacts import discover_store
            self.store=discover_store(self.directory)
        return ReferenceStore(self.store).load(descriptor,case=case)
    def save_prefix(self,episode):
        validate_episode(episode)
        descriptor=self.reference_descriptor or episode.get("reference_descriptor")
        if not descriptor:raise ValueError("shared complete NRL descriptor required before episode checkpoint")
        full_reference=self._reference(descriptor,episode["case"])
        if not np.array_equal(episode["reference"],full_reference[:len(episode["times"])]):raise ValueError("journal NRL prefix differs")
        arrays={key:np.asarray(value) for key,value in episode.items() if isinstance(value,np.ndarray) and key!="reference"}
        if set(arrays)-(DENSE|FEATURE|DECISION):raise ValueError("unsupported journal array field; refusing silent omission")
        t=len(episode["times"])-1;self.identity=self.identity or episode.get("identity")
        if self.identity!=episode.get("identity"):raise ValueError("episode journal identity differs")
        fixed={key:deepcopy(value) for key,value in episode.items() if key in IMMUTABLE}
        fixed["reference_descriptor"]=deepcopy(descriptor)
        dynamic={key:deepcopy(value) for key,value in episode.items() if not isinstance(value,np.ndarray)
                 and key not in IMMUTABLE and key not in ("feature_audits","reference_descriptor")}
        with self._write_lock():
            if self.exists:
                header,cursor,old,_=self._load();prior=cursor["t_TCG"]
                if header["metadata"]!=fixed or prior>t:raise ValueError("checkpoint context changed or moved backwards")
                for key,values in old.items():
                    length=prior+1 if key in DENSE else prior//50+1 if key in FEATURE else prior//50
                    if not _same_array(values,arrays[key][:length]):raise ValueError("committed journal prefix changed")
                self._rollback_tail(cursor)
                chunks=list(cursor["chunks"])
            else:
                initial={key:value[:1] if key in DENSE|FEATURE else value[:0] for key,value in arrays.items()}
                header=self._initialize(initial,fixed,(episode.get("feature_audits") or [None])[0]);prior=0;chunks=[]
            for start in range(prior,t,50):
                row=start//50
                chunk={key:value[start+1:start+51] if key in DENSE else value[row+1:row+2] if key in FEATURE else value[row:row+1]
                       for key,value in arrays.items()}
                audits=episode.get("feature_audits",[])
                meta={"journal_schema":JOURNAL_SCHEMA,"journal_id":header["journal_id"],"t0":start,"t1":start+50,
                      "feature_audit":audits[row+1] if len(audits)>row+1 else None}
                chunks.append(self._append_frame(chunk,meta))
            return self._commit(header,chunks,t,arrays,dynamic,episode["complete"],episode["states"][-1],
                                float(episode["applied_S"][-1]) if len(episode["applied_S"]) else float(episode.get("S_previous",1.)))
    def resume(self,reference=None,*,restore_rng=True):
        header,cursor,arrays,audits=self._load();metadata={**header["metadata"],**cursor["dynamic"]}
        if metadata.get("complete")!=cursor["complete"]:raise ValueError("journal completion metadata differs")
        descriptor=metadata["reference_descriptor"]
        full=self._reference(descriptor,metadata["case"])
        if reference is not None and not np.array_equal(np.asarray(reference),full):raise ValueError("supplied NRL differs from journal reference")
        episode={**metadata,**arrays,"reference":full[:cursor["t_TCG"]+1].copy()}
        if any(value is not None for value in audits):episode["feature_audits"]=audits
        validate_episode(episode)
        if not np.array_equal(episode["states"][-1],cursor["current_state_si"]):raise ValueError("journal current state differs")
        previous=float(episode["applied_S"][-1]) if len(episode["applied_S"]) else float(episode.get("S_previous",1.))
        if previous!=cursor["previous_S"]:raise ValueError("journal previous S differs")
        if restore_rng:_restore_rng(cursor["rng_state"])
        return episode


class ReferenceJournal(_Journal):
    kind="reference"
    def __init__(self,directory,*,plan=None):
        self.plan=deepcopy(plan)
        super().__init__(directory,identity=None if plan is None else fingerprint(plan))
    def save_prefix(self,payload):
        states=np.asarray(payload["reference"]);t=payload["t_TCG"]
        if (payload.get("schema")!=SCHEMA or isinstance(t,bool) or not isinstance(t,int) or t<0 or t%50
                or states.shape!=(t+1,6) or states.dtype.kind!="f" or states.dtype.itemsize!=8 or not np.isfinite(states).all()):raise ValueError("invalid NRL journal prefix")
        fixed={key:deepcopy(value) for key,value in payload.items() if key not in ("reference","t_TCG","complete")}
        fixed["plan"]=self.plan
        arrays={"reference_states":states}
        with self._write_lock():
            if self.exists:
                header,cursor,old,_=self._load();prior=cursor["t_TCG"]
                if header["metadata"]!=fixed or prior>t or not _same_array(old["reference_states"],states[:prior+1]):
                    raise ValueError("NRL committed prefix/plan changed")
                self._rollback_tail(cursor)
                chunks=list(cursor["chunks"])
            else:header=self._initialize({"reference_states":states[:1]},fixed);prior=0;chunks=[]
            for start in range(prior,t,50):
                data={"reference_states":states[start+1:start+51]}
                meta={"journal_schema":JOURNAL_SCHEMA,"journal_id":header["journal_id"],"t0":start,"t1":start+50}
                chunks.append(self._append_frame(data,meta))
            return self._commit(header,chunks,t,arrays,{},payload["complete"],states[-1])
    def resume(self,*,restore_rng=True):
        header,cursor,arrays,_=self._load()
        payload={key:value for key,value in header["metadata"].items() if key!="plan"}
        payload.update(reference=arrays["reference_states"],t_TCG=cursor["t_TCG"],complete=cursor["complete"])
        if self.plan is not None and header["metadata"].get("plan")!=self.plan:raise ValueError("NRL journal plan differs")
        if payload["reference"].shape!=(cursor["t_TCG"]+1,6) or payload["reference"].dtype.kind!="f" or payload["reference"].dtype.itemsize!=8 or not np.isfinite(payload["reference"]).all():raise ValueError("NRL journal length/dtype differs")
        if not np.array_equal(payload["reference"][-1],cursor["current_state_si"]):raise ValueError("NRL journal current state differs")
        if restore_rng:_restore_rng(cursor["rng_state"])
        return payload


def _audit_path(catalog,record):
    descriptor=record.get("teacher_audit")
    if descriptor:return catalog.artifacts.resolve(descriptor["artifact_id"],expected_hash=descriptor["sha256"])
    if record.get("teacher_audit_artifact_id"):
        return catalog.artifacts.resolve(record["teacher_audit_artifact_id"])
    raise ValueError("train cleanup requires registered teacher audit")


def _validate_audit(catalog,record,episode):
    from .io import validate_teacher_audit
    if episode['split']!='train':return None
    descriptor=record.get('teacher_audit')
    validate_teacher_audit(episode,descriptor,catalog.artifacts)
    return str(catalog.artifacts.resolve(descriptor['artifact_id'],descriptor['sha256']))


def _cleanup_case_plan(catalog,record,*,lock_held=False):
    from .blocks import case_directory
    episode=catalog.load(record)
    if not episode['complete'] or record.get('status')!='complete':raise ValueError('catalog/episode not complete')
    _validate_audit(catalog,record,episode)
    directory=case_directory(catalog.run_root,episode['case'],episode['generation'])
    lock=directory/'.collection.lock'
    if not lock_held and (lock.exists() or lock.is_symlink()):raise ValueError('collection is active/locked')
    journals=[EpisodeJournal(directory/'_resume/episode',store=catalog.artifacts,identity=episode['identity'],reference_descriptor=episode['reference_descriptor'])]
    if episode['generation']==0:journals.append(ReferenceJournal(directory/'_resume/reference'))
    files=[]
    for journal in journals:
        if not journal.exists:continue
        restored=journal.resume(restore_rng=False)
        if journal.kind=='episode':
            if not restored['complete'] or restored['case']!=episode['case']:raise ValueError('journal completion/case differs')
            for key in (DENSE|FEATURE|DECISION)&set(episode):
                if not _same_array(restored[key],episode[key]):raise ValueError('completed episode differs from journal')
        elif (not restored['complete'] or restored.get('case_id')!=episode['case_id']
                or not _same_array(restored['reference'],episode['reference'])):
            raise ValueError('shared NRL differs from reference journal')
        files.extend(journal.cleanup_files())
    for item in files:
        path=ensure_output_path(item['path'])
        if not path.is_relative_to(Path(catalog.run_root).resolve()) or '_resume' not in path.parts:
            raise ValueError('cleanup target leaves run generation journal')
    return episode,directory,files


def checkpoint_cleanup(catalog,*,block_id=None,execute=False):
    """Dry-run by default; only verified completed generation journals eligible.

    Execution rechecks every case under its ownership lock immediately before
    unlinking the exact reviewed owned files. No scientific artifact is deleted.
    """
    maximum=max(catalog.generations(),default=0)
    report=dict(dry_run=not execute,eligible=[],ineligible=[],bytes_reclaimable=0,deleted=[],
                scope='generation journals only; never learning best/last, complete episode, shared NRL or teacher audit')
    for record in catalog.iter_refs(maximum_generation=maximum,block_id=block_id):
        if block_id is not None and record.get('block_id')!=block_id:continue
        label=dict(case_id=record['case_id'],generation=record['generation'])
        try:
            _,directory,files=_cleanup_case_plan(catalog,record)
            planned=[{**label,**item,'reason':'complete catalog+episode+shared NRL+teacher audit; identical committed prefix'} for item in files]
            if execute and planned:
                from .collection import _case_write_lock
                with _case_write_lock(directory,record['case_id'],record['generation']):
                    _,_,fresh=_cleanup_case_plan(catalog,catalog.lookup(record['case_id'],record['generation']),lock_held=True)
                    key=lambda rows:sorted((x['path'],x['sha256'],x['bytes']) for x in rows)
                    if key(files)!=key(fresh):raise ValueError('cleanup plan changed; case preserved')
                    for item in fresh:
                        path=Path(item['path'])
                        if path.is_symlink() or sha256(path)!=item['sha256']:raise ValueError('cleanup file changed; case preserved')
                    # The cursor is retired first; immutable next-stage reads do
                    # not need these journals even if cleanup is interrupted.
                    for item in sorted(fresh,key=lambda x:0 if Path(x['path']).name=='checkpoint.json' else 1):
                        Path(item['path']).unlink();report['deleted'].append(item['path'])
                    catalog.load(record)
            report['eligible'].extend(planned)
            report['bytes_reclaimable']+=sum(x['bytes'] for x in planned)
        except (ValueError,OSError,KeyError,RuntimeError) as error:
            report['ineligible'].append({**label,'reason':str(error)})
    return report
