"""Verify the incremental payload, using only the standard library."""
import hashlib
import json
from pathlib import Path, PurePosixPath

root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'POSITION_UPDATE_MANIFEST.json').read_text(encoding='utf-8'))
for row in manifest['files']:
    rel=PurePosixPath(row['path'])
    if rel.is_absolute() or '..' in rel.parts or '\\' in row['path']:
        raise ValueError('unsafe payload path')
    f=(root/rel).resolve()
    if not f.is_relative_to(root) or not f.is_file():raise ValueError(f'missing file: {rel}')
    b=f.read_bytes()
    if len(b)!=row['bytes'] or hashlib.sha256(b).hexdigest()!=row['sha256']:
        raise ValueError(f'changed payload file: {rel}')
for rel in manifest['delete_after_backup']:
    if (root/rel).exists():raise ValueError(f'retired config remains: {rel}')
for rel,expected in manifest.get('required_unchanged',{}).items():
    f=(root/rel).resolve()
    if not f.is_relative_to(root) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=expected:
        raise ValueError(f'existing dependency differs: {rel}')
print(f"Verified {len(manifest['files'])} position-update files")
