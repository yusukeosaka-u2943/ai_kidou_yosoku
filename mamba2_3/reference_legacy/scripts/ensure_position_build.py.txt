"""Build into a fresh directory, or strictly verify an existing matching build."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import json

root=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory,project):
    manifest=json.loads((directory/'build_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('feature_protocol')!='dtm-current-state-19-v3':
        raise ValueError('existing build has the wrong feature protocol')
    if manifest.get('builder_sha256')!=digest(project/'history_mlp/native/build_native.py'):
        raise ValueError('existing build uses another source generator; preserve it and select a fresh build directory')
    for rel,expected in manifest['original_sha256'].items():
        if digest(project/'source'/rel)!=expected:raise ValueError('original source changed: '+rel)
    for name,expected in manifest['generated_sha256'].items():
        if digest(directory/'src'/name)!=expected:raise ValueError('generated source changed: '+name)
    for name in ['history_mlp_control.f90','history_mlp_server.f90']:
        if digest(directory/'src'/name)!=digest(project/'history_mlp/native'/name):
            raise ValueError('native driver changed: '+name)
    for name,key in [('my_program','executable_sha256'),('brief','brief_sha256')]:
        if digest(directory/'build'/name)!=manifest[key]:raise ValueError('executable changed: '+name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args()
    if a.jobs<1:raise ValueError('jobs must be positive')
    directory=root/'build_position_fd_19_v3'
    if directory.exists():
        verify(directory,root)
        print('Matching existing Fortran build verified')
    else:
        subprocess.run([sys.executable,'-m','history_mlp.native.build_linux',
                        '--repo',str(root/'source'),'--spice-root',str(root/'external/naif/toolkit'),
                        '--output',str(directory),'--build-type','Release','--jobs',str(a.jobs)],
                       cwd=root,check=True)
        verify(directory,root)


if __name__=='__main__':main()
