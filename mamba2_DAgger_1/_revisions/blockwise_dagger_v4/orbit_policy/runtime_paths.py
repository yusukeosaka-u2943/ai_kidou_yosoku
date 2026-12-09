"""Explicit-stage scratch/cache routing; imports and config reads never mkdir."""
import os
import re
import tempfile
from .contracts import RAID_ROOT,RAID_NAMESPACE,ensure_output_path
from .raid_storage import validate_raid

def configure_runtime_paths(run_id):
    if not isinstance(run_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',run_id):raise ValueError('unsafe runtime run_id')
    validate_raid(root=RAID_ROOT)
    base=ensure_output_path(RAID_NAMESPACE/'scratch'/run_id)
    mapping={'TMPDIR':base/'tmp','TMP':base/'tmp','TEMP':base/'tmp',
             'TORCHINDUCTOR_CACHE_DIR':base/'torchinductor','TRITON_CACHE_DIR':base/'triton','CUDA_CACHE_PATH':base/'cuda'}
    for name,path in mapping.items():
        path=ensure_output_path(path);path.mkdir(parents=True,exist_ok=True);os.environ[name]=str(path)
    tempfile.tempdir=None
    return {name:str(path) for name,path in mapping.items()}
