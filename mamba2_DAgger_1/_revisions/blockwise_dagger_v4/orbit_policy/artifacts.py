"""Content-addressed files and explicitly selected storage locations.

Registry reads are inert. Only explicit register/copy APIs write; no artifact
is regenerated, silently substituted, transferred or deleted on lookup.
"""
from contextlib import contextmanager
from collections import OrderedDict
import threading
import hashlib,json,os,re,shutil,sqlite3,uuid
from pathlib import Path
from .io import fingerprint,sha256
from .contracts import ensure_output_path,PROJECT_ROOT,REFERENCE_ROOT

STORAGE_SCHEMA='orbit-artifacts-shared-nrl-v2'


def _dump(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


def _relative(value):
    p=Path(value)
    if p.is_absolute() or '..' in p.parts:raise ValueError('artifact relative path escapes root')
    return p


def _name(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',value):raise ValueError('unsafe artifact/root/block name')
    return value


def _archive_destination(value,work_root):
    destination=Path(value).expanduser().resolve()
    if destination==PROJECT_ROOT or PROJECT_ROOT.is_relative_to(destination):
        raise ValueError('archive cannot be the project/ancestor/filesystem root')
    protected=[REFERENCE_ROOT,PROJECT_ROOT/'source',PROJECT_ROOT/'input',PROJECT_ROOT/'history_mlp',PROJECT_ROOT/'orbit_policy',PROJECT_ROOT/'configs',PROJECT_ROOT/'tests']
    if any(destination==p or destination.is_relative_to(p) or p.is_relative_to(destination) for p in protected):
        raise ValueError('archive overlaps protected reference/source/input/code')
    if destination==work_root or destination.is_relative_to(work_root) or work_root.is_relative_to(destination):
        raise ValueError('archive root must be a separate explicitly selected directory')
    return destination


class ArtifactStore:
    def __init__(self,run_root,create=False,archive_roots=None):
        self._verified_stats=OrderedDict();self._verification_lock=threading.Lock()
        self.root=ensure_output_path(run_root)
        self.path=self.root/'artifacts.sqlite3'
        if create:
            self.root.mkdir(parents=True,exist_ok=True)
            with self._connection(True) as db:
                db.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
                prior=db.execute("SELECT value FROM meta WHERE key='storage_schema'").fetchone()
                if prior and prior[0]!=STORAGE_SCHEMA:raise ValueError('artifact registry storage schema mismatch')
                db.execute("INSERT OR IGNORE INTO meta VALUES('storage_schema',?)",(STORAGE_SCHEMA,))
                db.execute('CREATE TABLE IF NOT EXISTS roots(name TEXT PRIMARY KEY,path TEXT NOT NULL)')
                db.execute("INSERT OR IGNORE INTO roots VALUES('work','.')")
                db.execute('CREATE TABLE IF NOT EXISTS artifacts(artifact_id TEXT PRIMARY KEY,kind TEXT NOT NULL,logical_key TEXT,sha256 TEXT NOT NULL,size INTEGER NOT NULL,metadata TEXT NOT NULL,block_id TEXT,primary_root TEXT NOT NULL,primary_rel TEXT NOT NULL,UNIQUE(kind,logical_key))')
                db.execute('CREATE TABLE IF NOT EXISTS locations(artifact_id TEXT NOT NULL,root_name TEXT NOT NULL,relpath TEXT NOT NULL,verified INTEGER NOT NULL,PRIMARY KEY(artifact_id,root_name,relpath))')
                db.execute('CREATE INDEX IF NOT EXISTS artifacts_block ON artifacts(block_id,kind,artifact_id)')
                db.execute('CREATE TABLE IF NOT EXISTS block_seals(block_id TEXT PRIMARY KEY,signature TEXT NOT NULL,payload TEXT NOT NULL)')
        elif not self.path.is_file():raise FileNotFoundError(self.path)
        with self._connection() as db:
            row=db.execute("SELECT value FROM meta WHERE key='storage_schema'").fetchone()
            if not row or row[0]!=STORAGE_SCHEMA:raise ValueError('old/missing artifact registry schema')
        if archive_roots:
            for name,path in archive_roots.items():
                if create:self.register_root(name,path)
                elif self.root_path(name)!=Path(path).resolve():raise ValueError('configured archive root differs from registered location')

    @contextmanager
    def _connection(self,write=False):
        from .sqlite_access import database_connection
        with database_connection(self.path,write=write) as db:
            yield db

    def root_path(self,name):
        with self._connection() as db:row=db.execute('SELECT path FROM roots WHERE name=?',(name,)).fetchone()
        if row is None:raise ValueError('archive location is not explicitly registered: '+str(name))
        return self.root if name=='work' else Path(row[0]).resolve()

    def register_root(self,name,path):
        _name(name)
        if name=='work':raise ValueError('work root cannot be rebound as an archive')
        destination=_archive_destination(path,self.root)
        with self._connection(True) as db:
            prior=db.execute('SELECT path FROM roots WHERE name=?',(name,)).fetchone()
            if prior and Path(prior[0]).resolve()!=destination:raise ValueError('archive root already registered; use explicit rebind_root after verification')
            db.execute('INSERT OR IGNORE INTO roots VALUES(?,?)',(name,str(destination)))
        return dict(name=name,path=str(destination))

    def _at(self,root_name,relpath):
        root=self.root_path(root_name);path=(root/_relative(relpath)).resolve()
        if not path.is_relative_to(root):raise ValueError('artifact symlink leaves registered root')
        return path

    def _locate_path(self,path):
        path=Path(path).resolve()
        with self._connection() as db:roots=list(db.execute('SELECT name FROM roots ORDER BY name'))
        matches=[]
        for row in roots:
            root=self.root_path(row['name'])
            if path.is_relative_to(root):matches.append((len(root.parts),row['name'],path.relative_to(root)))
        if not matches:raise ValueError('artifact is outside work and explicitly registered archive roots')
        _,name,relative=max(matches)
        return name,relative.as_posix(),path

    def _descriptor(self,row):
        out=dict(row);out['metadata']=json.loads(out['metadata']);out['storage_schema']=STORAGE_SCHEMA
        return out

    def get_record(self,artifact_id):
        with self._connection() as db:row=db.execute('SELECT * FROM artifacts WHERE artifact_id=?',(artifact_id,)).fetchone()
        if row is None:raise KeyError('missing artifact ID: '+str(artifact_id))
        return self._descriptor(row)

    def find_artifact(self,kind,logical_key):
        with self._connection() as db:row=db.execute('SELECT * FROM artifacts WHERE kind=? AND logical_key=?',(kind,logical_key)).fetchone()
        return None if row is None else self._descriptor(row)

    def register_file(self,path,kind,*,metadata=None,block_id=None):
        if not isinstance(kind,str) or not kind:raise ValueError('artifact kind required')
        if block_id is not None:_name(block_id)
        root_name,relative,path=self._locate_path(path)
        if not path.is_file():raise FileNotFoundError(path)
        metadata={} if metadata is None else dict(metadata)
        digest,size=sha256(path),path.stat().st_size
        key=metadata.get('logical_key')
        if key is None and metadata:key=fingerprint(dict(metadata=metadata,block_id=block_id))
        if key is not None and not isinstance(key,str):raise ValueError('logical_key must be a stable string')
        identity=fingerprint(dict(storage_schema=STORAGE_SCHEMA,kind=kind,metadata=metadata,block_id=block_id,sha256=digest,size=size))
        artifact_id='artifact-'+identity
        with self._connection(True) as db:
            prior=db.execute('SELECT * FROM artifacts WHERE kind=? AND logical_key=?',(kind,key)).fetchone() if key is not None else None
            if prior and (prior['artifact_id']!=artifact_id or prior['sha256']!=digest):
                raise ValueError('logical artifact already exists with different content/provenance')
            row=db.execute('SELECT * FROM artifacts WHERE artifact_id=?',(artifact_id,)).fetchone()
            if row is None:
                db.execute('INSERT INTO artifacts VALUES(?,?,?,?,?,?,?,?,?)',(artifact_id,kind,key,digest,size,_dump(metadata),block_id,root_name,relative))
            db.execute('INSERT OR IGNORE INTO locations VALUES(?,?,?,1)',(artifact_id,root_name,relative))
        return self.get_record(artifact_id)

    def resolve(self,artifact_id,expected_hash=None,verify=True):
        row=self.get_record(artifact_id)
        if expected_hash is not None and row['sha256']!=expected_hash:raise ValueError('artifact expected hash differs from registry')
        path=self._at(row['primary_root'],row['primary_rel'])
        if not path.is_file():raise FileNotFoundError('primary artifact is unavailable: '+str(path))
        stat=path.stat()
        if stat.st_size!=row['size']:raise ValueError('artifact size differs: '+str(artifact_id))
        signature=(str(path),stat.st_size,stat.st_mtime_ns,stat.st_ino,stat.st_dev,row['sha256'])
        with self._verification_lock:previous=self._verified_stats.get(artifact_id)
        # Cache hits still fail on disappearance and rehash if path/stat changes.
        # The verification cache is bounded independently of dataset size.
        if verify or previous!=signature:
            if sha256(path)!=row['sha256']:raise ValueError('artifact content hash differs: '+str(artifact_id))
        with self._verification_lock:
            self._verified_stats[artifact_id]=signature;self._verified_stats.move_to_end(artifact_id)
            while len(self._verified_stats)>256:self._verified_stats.popitem(last=False)
        return path

    def iter_artifacts(self,block_id=None):
        from .sqlite_access import PAGE_ROWS
        base='SELECT * FROM artifacts WHERE 1=1';params=[]
        if block_id is not None:base+=' AND block_id=?';params.append(block_id)
        last=None
        while True:
            sql=base;values=list(params)
            if last is not None:
                sql+=" AND (COALESCE(block_id,''),kind,artifact_id)>(?,?,?)";values.extend(last)
            sql+=" ORDER BY COALESCE(block_id,''),kind,artifact_id LIMIT ?";values.append(PAGE_ROWS)
            with self._connection() as db:rows=db.execute(sql,values).fetchall()
            if not rows:return
            for row in rows:
                last=(row['block_id'] or '',row['kind'],row['artifact_id'])
                yield self._descriptor(row)

    def block_signature(self,block_id):
        return fingerprint([dict(artifact_id=r['artifact_id'],sha256=r['sha256'],size=r['size']) for r in self.iter_artifacts(block_id)])

    def seal_block(self,block_id,*,expected_case_ids,generations=None):
        """Explicit completeness receipt; never closes an active/incomplete block."""
        _name(block_id);expected_list=list(expected_case_ids);expected=set(expected_list)
        if len(expected)!=len(expected_list):raise ValueError('duplicate expected case IDs cannot seal block')
        if not expected:raise ValueError('explicit expected case IDs are required to seal')
        records=list(self.iter_artifacts(block_id));episodes={};references=set();audits=set()
        for record in records:
            self.resolve(record['artifact_id'],record['sha256'])
            m=record['metadata'];case=m.get('case_id');generation=int(m.get('generation',0))
            if record['kind'] in ('reference','nrl_reference'):references.add(case)
            if record['kind']=='episode' and m.get('data_role','collection')=='collection':
                if not m.get('complete',False):raise ValueError('incomplete episode cannot seal block')
                episodes.setdefault(generation,set()).add(case)
            if record['kind'] in ('teacher_audit','teacher_records'):
                if not m.get('complete',False):raise ValueError('incomplete teacher audit cannot seal block')
                audits.add((generation,case))
        required=set(episodes) if generations is None else set(generations)
        if set(episodes)!=required or any(g not in required for g,c in audits):raise ValueError('partial/unexpected generation cannot seal block')
        if 0 not in required or references!=expected:raise ValueError('shared references/initial generation do not cover block')
        for g in required:
            if episodes.get(g)!=expected:raise ValueError('episode generation does not cover full block')
            if block_id.startswith('train-') and any((g,c) not in audits for c in expected):raise ValueError('train teacher audits do not cover block')
            if not block_id.startswith('train-') and (g or audits):raise ValueError('nontrain block contains additional generation/teacher records')
        block=self.root/'blocks'/block_id
        if block.exists() and any(block.rglob('*.lock')):raise ValueError('block has an active/preserved ownership lock')
        catalog=self.root/'episode_catalog.sqlite3'
        if catalog.exists():
            from .sqlite_access import database_connection
            with database_connection(catalog) as db:
                for case_id,generation,status in db.execute('SELECT case_id,generation,status FROM episodes'):
                    if case_id in expected and status!='complete':raise ValueError('block catalog contains incomplete case generation')
        payload=dict(block_id=block_id,expected_case_ids=sorted(expected),generations=sorted(required),artifact_count=len(records))
        signature=self.block_signature(block_id)
        with self._connection(True) as db:db.execute('INSERT OR REPLACE INTO block_seals VALUES(?,?,?)',(block_id,signature,_dump(payload)))
        return {**payload,'signature':signature}

    def _seal(self,block_id):
        with self._connection() as db:row=db.execute('SELECT * FROM block_seals WHERE block_id=?',(block_id,)).fetchone()
        if row is None or row['signature']!=self.block_signature(block_id):raise ValueError('block is not sealed or changed after sealing')
        return json.loads(row['payload'])

    def copy_block(self,block_id,archive_name,*,execute=False,reserve_bytes=0):
        """Copy/verify/switch primary. All original files are retained, including on error."""
        _name(block_id)
        if archive_name=='work':raise ValueError('archive_name must be an explicitly selected archive')
        destination_root=self.root_path(archive_name);seal=self._seal(block_id)
        block=self.root/'blocks'/block_id
        if block.exists() and any(block.rglob('*.lock')):raise ValueError('block ownership lock prevents transfer')
        records=list(self.iter_artifacts(block_id));plan=[]
        for record in records:
            source=self.resolve(record['artifact_id'],record['sha256'])
            rel=Path(record['primary_rel'])
            if len(rel.parts)<2 or rel.parts[:2]!=('blocks',block_id):rel=Path('blocks')/block_id/'artifacts'/record['artifact_id']/source.name
            target=(destination_root/rel).resolve()
            if not target.is_relative_to(destination_root):raise ValueError('archive target leaves explicit root')
            plan.append(dict(artifact_id=record['artifact_id'],source=str(source),target=str(target),relative=rel.as_posix(),sha256=record['sha256'],size=record['size'],old_root=record['primary_root'],old_rel=record['primary_rel']))
        for item in plan:
            target=Path(item['target'])
            if target.exists():
                if not target.is_file() or target.stat().st_size!=item['size'] or sha256(target)!=item['sha256']:
                    raise ValueError('archive target conflicts; existing file retained')
                item['needs_copy']=False
            else:item['needs_copy']=True
        copy_bytes=sum(p['size'] for p in plan if p['needs_copy'])
        needed=copy_bytes+int(reserve_bytes)
        if reserve_bytes<0:raise ValueError('reserve bytes must be nonnegative')
        existing=destination_root
        while not existing.exists():existing=existing.parent
        free=shutil.disk_usage(existing).free
        report=dict(block_id=block_id,archive_name=archive_name,dry_run=not execute,files=plan,copy_bytes=copy_bytes,reused_verified_files=sum(not p['needs_copy'] for p in plan),required_free_bytes=needed,free_bytes=free,originals_deleted=False,eligible_originals=[])
        if free<needed:raise OSError(f'archive capacity insufficient: need {needed} bytes, free {free}; no original deleted')
        if not execute:return report
        destination_root.mkdir(parents=True,exist_ok=True)
        for item in plan:
            target=Path(item['target']);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.stat().st_size!=item['size'] or sha256(target)!=item['sha256']:raise ValueError('archive target conflicts; existing file retained')
            else:
                temporary=target.with_name(target.name+'.'+uuid.uuid4().hex+'.copying')
                with Path(item['source']).open('rb') as reader,temporary.open('xb') as writer:
                    shutil.copyfileobj(reader,writer,1024*1024);writer.flush();os.fsync(writer.fileno())
                if temporary.stat().st_size!=item['size'] or sha256(temporary)!=item['sha256']:raise ValueError('archive copy hash mismatch; original retained')
                os.replace(temporary,target)
            if sha256(target)!=item['sha256']:raise ValueError('archive target verification failed')
        self._seal(block_id)
        if block.exists() and any(block.rglob('*.lock')):raise ValueError('block became locked during copy; originals and copies retained')
        with self._connection(True) as db:
            for item in plan:
                row=db.execute('SELECT primary_root,primary_rel FROM artifacts WHERE artifact_id=?',(item['artifact_id'],)).fetchone()
                if row['primary_root']!=item['old_root'] or row['primary_rel']!=item['old_rel']:raise ValueError('artifact location changed during copy; originals retained')
            for item in plan:
                db.execute('INSERT OR REPLACE INTO locations VALUES(?,?,?,1)',(item['artifact_id'],archive_name,item['relative']))
                db.execute('UPDATE artifacts SET primary_root=?,primary_rel=? WHERE artifact_id=?',(archive_name,item['relative'],item['artifact_id']))
        try:
            for item in plan:self.resolve(item['artifact_id'],item['sha256'])
        except Exception:
            with self._connection(True) as db:
                for item in plan:db.execute('UPDATE artifacts SET primary_root=?,primary_rel=? WHERE artifact_id=?',(item['old_root'],item['old_rel'],item['artifact_id']))
            raise
        report['eligible_originals']=[dict(path=p['source'],artifact_id=p['artifact_id'],sha256=p['sha256'],reason='verified archive copy is primary; original retained') for p in plan if p['source']!=p['target']]
        report['dry_run']=False
        return report

    def rebind_root(self,name,path):
        if name=='work':raise ValueError('move run root as a whole; work root stays relative')
        _name(name);destination=_archive_destination(path,self.root)
        with self._connection() as db:rows=list(db.execute('SELECT * FROM artifacts WHERE primary_root=?',(name,)))
        for row in rows:
            target=(destination/_relative(row['primary_rel'])).resolve()
            if not target.is_relative_to(destination) or not target.is_file() or target.stat().st_size!=row['size'] or sha256(target)!=row['sha256']:
                raise ValueError('new archive root does not contain every matching primary artifact')
        with self._connection(True) as db:
            if db.execute('SELECT count(*) FROM roots WHERE name=?',(name,)).fetchone()[0]!=1:raise ValueError('archive root not registered')
            db.execute('UPDATE roots SET path=? WHERE name=?',(str(destination),name))
        return dict(name=name,path=str(destination),verified_primary_artifacts=len(rows))


def discover_store(path,*,create=False):
    path=Path(path).resolve();parent=path if path.is_dir() else path.parent
    for root in (parent,*parent.parents):
        if (root/'artifacts.sqlite3').is_file():return ArtifactStore(root)
    if create:return ArtifactStore(parent,create=True)
    raise FileNotFoundError('artifact registry not found; pass the explicit store for archived data')
