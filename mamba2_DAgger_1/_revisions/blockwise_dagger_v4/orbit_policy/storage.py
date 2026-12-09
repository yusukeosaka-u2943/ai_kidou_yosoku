"""Case progress and immutable episode IDs, independent of physical file location."""
from contextlib import contextmanager
from pathlib import Path
import hashlib,json,sqlite3
from . import SCHEMA,STORAGE_SCHEMA
from .contracts import ensure_output_path
from .io import fingerprint,load_episode,sha256,validate_teacher_audit


def _compact(record):
    return {k:record[k] for k in ('artifact_id','sha256','size','kind','storage_schema','block_id')}


class EpisodeCatalog:
    def __init__(self,run_root,create=False,archive_roots=None):
        from .artifacts import ArtifactStore
        self.root=self.run_root=ensure_output_path(run_root);self.path=self.root/'episode_catalog.sqlite3'
        if create:
            self.root.mkdir(parents=True,exist_ok=True)
            with self._connection(True) as db:
                db.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
                prior=db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
                if prior and prior[0]!=SCHEMA:raise ValueError('catalog schema mismatch; old format preserved')
                db.execute("INSERT OR IGNORE INTO meta VALUES('schema',?)",(SCHEMA,))
                db.execute("INSERT OR IGNORE INTO meta VALUES('storage_schema',?)",(STORAGE_SCHEMA,))
                db.execute('CREATE TABLE IF NOT EXISTS episodes(case_id TEXT NOT NULL,generation INTEGER NOT NULL,split TEXT NOT NULL,status TEXT NOT NULL,t_TCG INTEGER NOT NULL,payload TEXT NOT NULL,block_id TEXT,PRIMARY KEY(case_id,generation))')
                db.execute('CREATE INDEX IF NOT EXISTS episode_selection ON episodes(split,generation,status,block_id,case_id)')
        elif not self.path.is_file():raise FileNotFoundError(self.path)
        with self._connection() as db:
            values=dict(db.execute('SELECT key,value FROM meta'))
            if values.get('schema')!=SCHEMA or values.get('storage_schema')!=STORAGE_SCHEMA:raise ValueError('old/mixed episode catalog')
        self.artifacts=ArtifactStore(self.root,create=create,archive_roots=archive_roots)

    @contextmanager
    def _connection(self,write=False):
        from .sqlite_access import database_connection
        with database_connection(self.path,write=write) as db:
            yield db

    def _split(self,db,case_id,split,generation):
        if split not in ('train','validation','test') or isinstance(generation,bool) or not isinstance(generation,int) or generation<0 or (generation and split!='train'):
            raise ValueError('invalid/cross-split additional generation')
        old=db.execute('SELECT split FROM episodes WHERE case_id=? LIMIT 1',(case_id,)).fetchone()
        if old and old['split']!=split:raise ValueError('case cannot cross split')

    def register(self,record):
        """Complete only after episode, shared reference and train audit resolve."""
        row=dict(record)
        for key in ('case_id','split','generation','sha256','rows','intervals','identity','native_identity','collection_kind'):
            if key not in row:raise ValueError('missing catalog key: '+key)
        if row['intervals']<1 or row['rows']!=row['intervals']+1:raise ValueError('catalog feature rows must equal intervals+1')
        artifact=None
        if row.get('artifact_id'):
            artifact=self.artifacts.get_record(row['artifact_id'])
            path=self.artifacts.resolve(row['artifact_id'],row['sha256'])
            if row.get('path') and Path(row['path']).resolve()!=path:raise ValueError('episode path is not registered primary')
        else:
            if not row.get('path'):raise ValueError('episode artifact ID or explicit path required')
            path=Path(row['path']);path=path if path.is_absolute() else self.root/path
            path=ensure_output_path(path)
            if not path.is_relative_to(self.root):raise ValueError('unregistered episode leaves run root')
        if sha256(path)!=row['sha256']:raise ValueError('catalog expected episode SHA differs')
        episode=load_episode(path,store=self.artifacts)
        if not episode['complete'] or episode.get('data_role','collection')!='collection':raise ValueError('catalog requires completed collection, not evaluation')
        for key in ('case_id','split','generation','identity','native_identity','collection_kind'):
            if episode.get(key)!=row.get(key):raise ValueError('catalog/episode mismatch: '+key)
        if len(episode['applied_S'])!=row['intervals'] or len(episode['features'])!=row['rows']:raise ValueError('catalog episode length mismatch')
        if artifact is None:
            import numpy as np
            with np.load(path,allow_pickle=False) as z:metadata=json.loads(str(z['metadata_json'].item()))
            artifact=self.artifacts.find_artifact('episode',metadata['episode_logical_key'])
            if artifact is None:raise ValueError('completed episode is not an immutable artifact')
        if artifact['kind']!='episode':raise ValueError('catalog completion requires episode artifact')
        descriptor=episode['reference_descriptor']
        if row.get('reference_descriptor') and row['reference_descriptor']!=descriptor:raise ValueError('catalog reference differs')
        block=artifact['block_id']
        if row.get('block_id') is not None and row['block_id']!=block:raise ValueError('catalog block differs from artifact')
        if episode['split']=='train':
            audit=row.get('teacher_audit')
            if not audit or audit.get('kind') not in ('teacher_audit','teacher_records'):raise ValueError('train completion requires teacher audit artifact')
            audit_record=self.artifacts.get_record(audit['artifact_id'])
            self.artifacts.resolve(audit['artifact_id'],audit['sha256'])
            m=audit_record['metadata']
            if (not m.get('complete') or m.get('case_id')!=row['case_id'] or m.get('generation')!=row['generation']
                    or audit_record.get('block_id')!=block):raise ValueError('teacher audit does not match completed case/generation/block')
            row['teacher_audit']=_compact(audit_record)
            validate_teacher_audit(episode,row['teacher_audit'],self.artifacts)
        elif row.get('teacher_audit') is not None:raise ValueError('nontrain catalog cannot contain teacher audit')
        row.pop('path',None)
        row.update(artifact_id=artifact['artifact_id'],reference_descriptor=descriptor,block_id=block,
            schema=SCHEMA,storage_schema=STORAGE_SCHEMA,status='complete',t_TCG=row['intervals']*50)
        with self._connection(True) as db:
            self._split(db,row['case_id'],row['split'],row['generation'])
            prior=db.execute('SELECT status,payload FROM episodes WHERE case_id=? AND generation=?',(row['case_id'],row['generation'])).fetchone()
            if prior and prior['status']=='complete':
                if json.loads(prior['payload'])!=row:raise ValueError('completed episode cannot be overwritten')
                return row
            db.execute('INSERT OR REPLACE INTO episodes VALUES(?,?,?,?,?,?,?)',(row['case_id'],row['generation'],row['split'],'complete',row['t_TCG'],json.dumps(row,sort_keys=True),block))
        return row

    def set_progress(self,case_id,split,generation,status,t_TCG,error=None,block_id=None):
        if status not in ('pending','running','failed','complete') or t_TCG<0 or t_TCG%50:raise ValueError('progress must be on a50-second boundary')
        with self._connection(True) as db:
            self._split(db,case_id,split,generation)
            prior=db.execute('SELECT status,block_id FROM episodes WHERE case_id=? AND generation=?',(case_id,generation)).fetchone()
            if prior and prior['status']=='complete':
                if status=='complete':return
                raise ValueError('completed case cannot be downgraded')
            if status=='complete':raise ValueError('register verified episode to mark completion')
            block_id=block_id or (prior['block_id'] if prior else None)
            row=dict(schema=SCHEMA,storage_schema=STORAGE_SCHEMA,case_id=case_id,split=split,generation=generation,
                     status=status,t_TCG=t_TCG,error=error,block_id=block_id)
            db.execute('INSERT OR REPLACE INTO episodes VALUES(?,?,?,?,?,?,?)',(case_id,generation,split,status,t_TCG,json.dumps(row,sort_keys=True),block_id))

    def _record(self,row):
        if row is None:return None
        result=json.loads(row['payload'])
        if result.get('schema')!=SCHEMA or result.get('storage_schema')!=STORAGE_SCHEMA:raise ValueError('old catalog record')
        if result['status']=='complete':
            result['path']=str(self.artifacts.resolve(result['artifact_id'],result['sha256']))
        return result

    def load(self,record):
        if record is None or record.get('status')!='complete':raise ValueError('completed catalog record required')
        path=self.artifacts.resolve(record['artifact_id'],record['sha256'])
        episode=load_episode(path,store=self.artifacts)
        for key in ('case_id','split','generation','identity','native_identity'):
            if episode.get(key)!=record.get(key):raise ValueError('catalog/loaded episode mismatch: '+key)
        if episode['reference_descriptor']!=record['reference_descriptor']:raise ValueError('catalog/loaded shared reference differs')
        return episode

    def lookup(self,case_id,generation=0):
        with self._connection() as db:
            row=db.execute('SELECT payload FROM episodes WHERE case_id=? AND generation=?',(case_id,generation)).fetchone()
        return self._record(row)

    def iter_refs(self,split=None,maximum_generation=0,block_id=None):
        from .sqlite_access import PAGE_ROWS
        base="SELECT payload,block_id,generation,case_id FROM episodes WHERE status='complete' AND generation<=?";args=[maximum_generation]
        if split is not None:base+=' AND split=?';args.append(split)
        if block_id is not None:base+=' AND block_id=?';args.append(block_id)
        last=None
        while True:
            sql=base;values=list(args)
            if last is not None:
                sql+=" AND (COALESCE(block_id,''),generation,case_id)>(?,?,?)";values.extend(last)
            sql+=" ORDER BY COALESCE(block_id,''),generation,case_id LIMIT ?";values.append(PAGE_ROWS)
            with self._connection() as db:rows=db.execute(sql,values).fetchall()
            if not rows:return
            for row in rows:
                last=(row['block_id'] or '',row['generation'],row['case_id'])
                yield self._record(row)

    def generations(self):
        with self._connection() as db:return tuple(row[0] for row in db.execute('SELECT DISTINCT generation FROM episodes ORDER BY generation'))

    def count(self,split=None,generation=None,status='complete',block_id=None):
        sql='SELECT count(*) FROM episodes WHERE status=?';args=[status]
        for field,value in (('split',split),('generation',generation),('block_id',block_id)):
            if value is not None:sql+=' AND '+field+'=?';args.append(value)
        with self._connection() as db:return db.execute(sql,args).fetchone()[0]

    def data_identity(self,maximum_generation=0,splits=None):
        h=hashlib.sha256(SCHEMA.encode())
        for row in self.iter_refs(maximum_generation=maximum_generation):
            if splits is not None and row['split'] not in splits:continue
            h.update(fingerprint({k:row.get(k) for k in ('case_id','split','generation','artifact_id','sha256','identity','native_identity','intervals','reference_descriptor')}).encode())
        return h.hexdigest()
