"""Read-only resource provenance at explicit stage entry, never on import."""
from copy import deepcopy
from pathlib import Path
from . import SCHEMA
from .contracts import ensure_output_path
from .io import fingerprint,read_json,sha256,write_json

def prepare_resources(config):
    c=deepcopy(config)
    if c['backend']!='fortran':
        c['collection_resource_identity']=fingerprint({'schema':SCHEMA,'backend':c['backend']})
        return c
    from .raid_storage import validate_raid
    storage=c.get('storage',{})
    if storage.get('require_raid',False):
        validate_raid(c['output_dir'],root=storage['primary_root'],expected_mount=storage['expected_mount'])
    from .runtime_paths import configure_runtime_paths
    configure_runtime_paths(c['storage']['run_id'])
    native=c['native'];data=Path(native['data_dir']).resolve();root=Path(__file__).resolve().parents[1]
    resources={}
    paths=[p for p in data.iterdir() if p.is_file()]
    if (data/'data').is_dir():paths.extend(p for p in (data/'data').iterdir() if p.is_file())
    for p in sorted(paths):
        if p.is_file():
            stat=p.stat();resources[p.relative_to(data).as_posix()]={'sha256':sha256(p),'stat':[stat.st_size,stat.st_mtime_ns,stat.st_ino,stat.st_dev]}
    if not resources:raise FileNotFoundError('read-only runtime data are missing')
    files={key:sha256(ensure_output_path(native[key])) for key in ('template','executable','brief_executable','build_manifest')}
    transport={rel:sha256(root/rel) for rel in ('history_mlp/simulator.py','history_mlp/native_pool.py','history_mlp/native/history_mlp_control.f90','history_mlp/native/history_mlp_server.f90','orbit_policy/native.py','orbit_policy/space_weather.py')}
    identity=fingerprint({'schema':SCHEMA,'files':files,'transport':transport,'resources':{k:v['sha256'] for k,v in resources.items()}})
    lock=ensure_output_path(Path(c['output_dir'])/'native_resources.json')
    if lock.exists():
        if read_json(lock).get('identity')!=identity:raise ValueError('physics/data/native provenance changed; preserve this run and select a new output')
    else:write_json(lock,dict(schema=SCHEMA,identity=identity,files=files,transport=transport,resources={k:v['sha256'] for k,v in resources.items()}))
    c['collection_resource_identity']=identity;native['verified_resource_hashes']=resources
    return c
