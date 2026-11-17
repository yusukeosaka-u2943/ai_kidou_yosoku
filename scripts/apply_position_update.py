"""Review/apply this payload later. Never run automatically against Linux."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import uuid


def safe_path(root, name):
    rel=PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or '\\' in name:
        raise ValueError('unsafe relative path')
    p=(root/rel).resolve()
    if not p.is_relative_to(root):raise ValueError('path escapes project')
    return p


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def apply(payload,target,*,write=False):
    payload,target=Path(payload).resolve(),Path(target).resolve()
    if payload==target or not target.is_dir():raise ValueError('use a separate existing target project')
    manifest=json.loads((payload/'POSITION_UPDATE_MANIFEST.json').read_text(encoding='utf-8'))
    baseline=manifest['baseline_sha256']
    names=[r['path'] for r in manifest['files']]+manifest['delete_after_backup']
    for name,expected in manifest.get('required_unchanged',{}).items():
        f=safe_path(target,name)
        if not f.is_file() or digest(f)!=expected:
            raise ValueError('existing dependency differs: '+name)
    for row in manifest['files']:
        f=safe_path(payload,row['path'])
        if not f.is_file() or f.stat().st_size!=row['bytes'] or digest(f)!=row['sha256']:
            raise ValueError('payload checksum mismatch: '+row['path'])
    for name in names:
        f=safe_path(target,name)
        if name in baseline:
            if not f.exists() and name in manifest.get('optional_baseline_paths',[]):
                continue
            accepted=baseline[name] if isinstance(baseline[name],list) else [baseline[name]]
            if not f.is_file() or digest(f) not in accepted:
                raise ValueError('target differs from reviewed source; do not overwrite: '+name)
        elif f.exists():raise FileExistsError('new file would overwrite existing work: '+name)
    # Do not change code underneath a live run in this project.
    if os.name=='posix' and Path('/proc').is_dir():
        for proc in Path('/proc').glob('[0-9]*'):
            if int(proc.name)==os.getpid():continue
            try:
                command=(proc/'cmdline').read_bytes()
                cwd=(proc/'cwd').resolve()
            except (OSError,RuntimeError):continue
            if b'orbit_policy' in command and (cwd==target or cwd.is_relative_to(target)):
                raise RuntimeError('target has an active orbit_policy process; wait for it to finish')
    if not write:return dict(dry_run=True,copy_count=len(manifest['files']),delete_count=len(manifest['delete_after_backup']))
    backup=target/'repairs'/('before_position_fd_19_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    backup.mkdir(parents=True,exist_ok=False)
    # All validation above precedes any replacement. Keep a restorable backup.
    for name in names:
        f=safe_path(target,name)
        if f.exists():
            dest=safe_path(backup,name);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    for row in manifest['files']:
        name=row['path'];dest=safe_path(target,name);dest.parent.mkdir(parents=True,exist_ok=True)
        temporary=dest.with_name(dest.name+'.'+uuid.uuid4().hex+'.tmp')
        shutil.copyfile(safe_path(payload,name),temporary);os.replace(temporary,dest)
    for name in manifest['delete_after_backup']:safe_path(target,name).unlink()
    # The manifest itself is metadata outside its self-referential hash list.
    shutil.copyfile(payload/'POSITION_UPDATE_MANIFEST.json',target/'POSITION_UPDATE_MANIFEST.json')
    return dict(applied=True,backup=str(backup),copy_count=len(manifest['files']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',required=True,type=Path)
    p.add_argument('--apply',action='store_true',help='after reviewing the default dry-run')
    a=p.parse_args()
    print(apply(Path(__file__).resolve().parents[1],a.target,write=a.apply))


if __name__=='__main__':main()
