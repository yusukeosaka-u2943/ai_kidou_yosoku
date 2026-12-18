"""Case-level SQLite catalog; no episode arrays are materialized on import/read."""
from pathlib import Path
import json
import sqlite3
from contextlib import contextmanager
from . import SCHEMA
from .contracts import ensure_output_path
from .io import fingerprint

class EpisodeCatalog:
    def __init__(self,run_root,create=False):
        self.root=ensure_output_path(run_root)
        self.path=self.root/"episode_catalog.sqlite3"
        if create:
            self.root.mkdir(parents=True,exist_ok=True)
            with self._connection(write=True) as db:
                db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT NOT NULL)")
                saved=db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
                if saved and saved[0]!=SCHEMA:raise ValueError("catalog schema mismatch")
                db.execute("INSERT OR IGNORE INTO meta VALUES ('schema',?)",(SCHEMA,))
                db.execute("CREATE TABLE IF NOT EXISTS episodes (case_id TEXT NOT NULL,generation INTEGER NOT NULL,split TEXT NOT NULL,status TEXT NOT NULL,t_TCG INTEGER NOT NULL DEFAULT 0,payload TEXT NOT NULL,PRIMARY KEY(case_id,generation))")
                db.execute("CREATE INDEX IF NOT EXISTS episodes_selection ON episodes(split,generation,status,case_id)")
        elif not self.path.is_file():
            raise FileNotFoundError(self.path)
        with self._connection() as db:
            saved=db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
            if not saved or saved[0]!=SCHEMA:raise ValueError("old catalog/schema not accepted")

    @contextmanager
    def _connection(self,write=False):
        if not write:
            # sqlite's Windows URI support for UNC authorities varies; query_only
            # still forbids mutations and an absent file was rejected above.
            if str(self.path).startswith('\\\\'):
                db=sqlite3.connect(str(self.path),timeout=60)
                db.execute('PRAGMA query_only=ON')
            else:
                db=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True,timeout=60)
        else:
            ensure_output_path(self.path)
            db=sqlite3.connect(str(self.path),timeout=60)
        db.row_factory=sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def _validate_split(self,db,case_id,split):
        if split not in ('train','validation','test'):raise ValueError('invalid split')
        prior=db.execute('SELECT split FROM episodes WHERE case_id=? LIMIT 1',(case_id,)).fetchone()
        if prior and prior['split']!=split:raise ValueError('case crosses splits')

    def register(self,record):
        record=dict(record)
        for key in ['case_id','split','generation','path','sha256','rows','intervals','identity','native_identity','collection_kind']:
            if key not in record:raise ValueError('incomplete episode catalog record: '+key)
        if record['generation']<0 or record['intervals']<1 or record['rows']!=record['intervals']+1:
            raise ValueError('bad episode row counts/generation')
        if record['generation'] and record['split']!='train':raise ValueError('additional data must be train only')
        path=Path(record['path'])
        if not path.is_absolute():path=self.root/path
        path=ensure_output_path(path)
        if not path.is_relative_to(self.root) or not path.is_file():raise ValueError('episode file outside run or missing')
        record['path']=str(path.relative_to(self.root));record['schema']=SCHEMA
        record['status']='complete';record['t_TCG']=record['intervals']
        with self._connection(write=True) as db:
            self._validate_split(db,record['case_id'],record['split'])
            prior=db.execute('SELECT payload,status FROM episodes WHERE case_id=? AND generation=?',(record['case_id'],record['generation'])).fetchone()
            if prior and prior['status']=='complete':
                saved=json.loads(prior['payload'])
                if saved!=record:raise ValueError('refusing to replace another completed episode')
                return
            db.execute('INSERT OR REPLACE INTO episodes VALUES (?,?,?,?,?,?)',
                (record['case_id'],record['generation'],record['split'],'complete',record['intervals'],json.dumps(record,sort_keys=True)))

    def set_progress(self,case_id,split,generation,status,t_TCG,error=None):
        if status not in ('pending','running','failed','complete'):raise ValueError('unknown case status')
        if generation<0 or t_TCG<0 or (generation and split!='train'):raise ValueError('invalid progress')
        with self._connection(write=True) as db:
            self._validate_split(db,case_id,split)
            prior=db.execute('SELECT payload,status FROM episodes WHERE case_id=? AND generation=?',(case_id,generation)).fetchone()
            if prior and prior['status']=='complete':
                if status=='complete':return
                raise ValueError('completed episode cannot be downgraded')
            record=dict(case_id=case_id,split=split,generation=generation,status=status,t_TCG=t_TCG,error=error,schema=SCHEMA)
            db.execute('INSERT OR REPLACE INTO episodes VALUES (?,?,?,?,?,?)',(case_id,generation,split,status,t_TCG,json.dumps(record,sort_keys=True)))

    def _record(self,row):
        if row is None:return None
        result=json.loads(row['payload'])
        if result.get('schema')!=SCHEMA:raise ValueError('episode reference schema mismatch')
        if result.get('path'):
            path=ensure_output_path(self.root/result['path'])
            if not path.is_relative_to(self.root):raise ValueError('catalog path escapes run')
            result['path']=str(path)
        return result

    def lookup(self,case_id,generation=0):
        with self._connection() as db:
            return self._record(db.execute('SELECT payload FROM episodes WHERE case_id=? AND generation=?',(case_id,generation)).fetchone())

    def iter_refs(self,split=None,maximum_generation=0):
        sql="SELECT payload FROM episodes WHERE status='complete' AND generation<=?"
        args=[maximum_generation]
        if split is not None:sql+=' AND split=?';args.append(split)
        sql+=' ORDER BY generation,case_id'
        with self._connection() as db:
            for row in db.execute(sql,args):yield self._record(row)

    def count(self,split=None,generation=None,status='complete'):
        sql='SELECT count(*) FROM episodes WHERE status=?';args=[status]
        if split is not None:sql+=' AND split=?';args.append(split)
        if generation is not None:sql+=' AND generation=?';args.append(generation)
        with self._connection() as db:return db.execute(sql,args).fetchone()[0]

    def data_identity(self,maximum_generation=0):
        import hashlib
        digest=hashlib.sha256(SCHEMA.encode())
        for row in self.iter_refs(maximum_generation=maximum_generation):
            digest.update(fingerprint({k:row.get(k) for k in ['case_id','generation','split','sha256','intervals','identity','native_identity']}).encode())
        return digest.hexdigest()
