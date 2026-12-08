"""SQLite case-level episode catalog; data arrays stay in individual NPZ files."""
from contextlib import contextmanager
from pathlib import Path
import hashlib,json,sqlite3
from . import SCHEMA
from .contracts import ensure_output_path
from .io import fingerprint

class EpisodeCatalog:
    def __init__(self,run_root,create=False):
        self.root=self.run_root=ensure_output_path(run_root);self.path=self.root/'episode_catalog.sqlite3'
        if create:
            self.root.mkdir(parents=True,exist_ok=True)
            with self._connection(True) as db:
                db.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
                prior=db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
                if prior and prior[0]!=SCHEMA:raise ValueError('catalog schema mismatch')
                db.execute("INSERT OR IGNORE INTO meta VALUES('schema',?)",(SCHEMA,))
                db.execute('CREATE TABLE IF NOT EXISTS episodes(case_id TEXT NOT NULL,generation INTEGER NOT NULL,split TEXT NOT NULL,status TEXT NOT NULL,t_TCG INTEGER NOT NULL,payload TEXT NOT NULL,PRIMARY KEY(case_id,generation))')
                db.execute('CREATE INDEX IF NOT EXISTS episode_selection ON episodes(split,generation,status,case_id)')
        elif not self.path.is_file():raise FileNotFoundError(self.path)
        with self._connection() as db:
            if db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0]!=SCHEMA:raise ValueError('old episode catalog')
    @contextmanager
    def _connection(self,write=False):
        if write:db=sqlite3.connect(str(ensure_output_path(self.path)),timeout=60)
        elif str(self.path).startswith('\\\\'):
            db=sqlite3.connect(str(self.path),timeout=60);db.execute('PRAGMA query_only=ON')
        else:db=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True,timeout=60)
        db.row_factory=sqlite3.Row
        try:
            with db:yield db
        finally:db.close()
    def _split(self,db,case_id,split,generation):
        if split not in ('train','validation','test') or generation<0 or (generation and split!='train'):raise ValueError('invalid/cross-split additional generation')
        old=db.execute('SELECT split FROM episodes WHERE case_id=? LIMIT 1',(case_id,)).fetchone()
        if old and old['split']!=split:raise ValueError('case cannot cross split')
    def register(self,record):
        row=dict(record)
        for key in ('case_id','split','generation','path','sha256','rows','intervals','identity','native_identity','collection_kind'):
            if key not in row:raise ValueError('missing catalog key: '+key)
        if row['intervals']<1 or row['rows']!=row['intervals']+1:raise ValueError('catalog rows are50-second feature rows=intervals+1')
        p=Path(row['path']);p=p if p.is_absolute() else self.root/p;p=ensure_output_path(p)
        if not p.is_relative_to(self.root) or not p.is_file():raise ValueError('episode outside run/missing')
        row.update(path=str(p.relative_to(self.root)),schema=SCHEMA,status='complete',t_TCG=row['intervals']*50)
        with self._connection(True) as db:
            self._split(db,row['case_id'],row['split'],row['generation'])
            prior=db.execute('SELECT status,payload FROM episodes WHERE case_id=? AND generation=?',(row['case_id'],row['generation'])).fetchone()
            if prior and prior['status']=='complete':
                if json.loads(prior['payload'])!=row:raise ValueError('completed episode cannot be overwritten')
                return
            db.execute('INSERT OR REPLACE INTO episodes VALUES(?,?,?,?,?,?)',(row['case_id'],row['generation'],row['split'],'complete',row['t_TCG'],json.dumps(row,sort_keys=True)))
    def set_progress(self,case_id,split,generation,status,t_TCG,error=None):
        if status not in ('pending','running','failed','complete') or t_TCG<0 or t_TCG%50:raise ValueError('progress must be on a50-second boundary')
        with self._connection(True) as db:
            self._split(db,case_id,split,generation)
            prior=db.execute('SELECT status FROM episodes WHERE case_id=? AND generation=?',(case_id,generation)).fetchone()
            if prior and prior['status']=='complete':
                if status=='complete':return
                raise ValueError('completed case cannot be downgraded')
            if status=='complete':raise ValueError('register verified episode to mark completion')
            row=dict(schema=SCHEMA,case_id=case_id,split=split,generation=generation,status=status,t_TCG=t_TCG,error=error)
            db.execute('INSERT OR REPLACE INTO episodes VALUES(?,?,?,?,?,?)',(case_id,generation,split,status,t_TCG,json.dumps(row,sort_keys=True)))
    def _record(self,row):
        if row is None:return None
        result=json.loads(row['payload'])
        if result.get('schema')!=SCHEMA:raise ValueError('old catalog record')
        if result.get('path'):
            p=ensure_output_path(self.root/result['path'])
            if not p.is_relative_to(self.root):raise ValueError('catalog path escape')
            result['path']=str(p)
        return result
    def lookup(self,case_id,generation=0):
        with self._connection() as db:return self._record(db.execute('SELECT payload FROM episodes WHERE case_id=? AND generation=?',(case_id,generation)).fetchone())
    def iter_refs(self,split=None,maximum_generation=0):
        sql="SELECT payload FROM episodes WHERE status='complete' AND generation<=?";args=[maximum_generation]
        if split is not None:sql+=' AND split=?';args.append(split)
        sql+=' ORDER BY generation,case_id'
        with self._connection() as db:
            for row in db.execute(sql,args):yield self._record(row)
    def generations(self):
        with self._connection() as db:
            return tuple(row[0] for row in db.execute('SELECT DISTINCT generation FROM episodes ORDER BY generation'))
    def count(self,split=None,generation=None,status='complete'):
        sql='SELECT count(*) FROM episodes WHERE status=?';args=[status]
        if split is not None:sql+=' AND split=?';args.append(split)
        if generation is not None:sql+=' AND generation=?';args.append(generation)
        with self._connection() as db:return db.execute(sql,args).fetchone()[0]
    def data_identity(self,maximum_generation=0,splits=None):
        h=hashlib.sha256(SCHEMA.encode())
        for row in self.iter_refs(maximum_generation=maximum_generation):
            if splits is not None and row['split'] not in splits:continue
            h.update(fingerprint({key:row.get(key) for key in ('case_id','split','generation','sha256','identity','native_identity','intervals')}).encode())
        return h.hexdigest()
