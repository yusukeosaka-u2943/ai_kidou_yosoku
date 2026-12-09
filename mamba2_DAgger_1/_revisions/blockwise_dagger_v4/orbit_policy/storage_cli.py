"""Storage-only audit and explicit future maintenance. No simulation jobs."""
import argparse,json
from pathlib import Path
from .config import load_config


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('audit','space-check','list-blocks','cleanup','register-root','rebind-root','seal-block','copy-block'))
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--block');p.add_argument('--generation',type=int,default=0)
    p.add_argument('--name',help='explicit archive location name')
    p.add_argument('--destination',type=Path,help='user-selected archive directory; never inferred')
    p.add_argument('--purpose',choices=('collect','train','evaluate'),default='collect')
    p.add_argument('--execute',action='store_true',help='explicit maintenance mutation; default is dry-run')
    a=p.parse_args(argv);c=load_config(a.config)
    if a.command=='audit':
        from .storage_audit import capacity_report
        result=capacity_report(c)
    elif a.command=='space-check':
        from .storage_audit import check_capacity
        result=check_capacity(c,purpose=a.purpose,block_id=a.block,generation=a.generation,raise_on_insufficient=False)
    elif a.command=='list-blocks':
        from .blocks import block_count
        result={'configured_blocks':{split:block_count(n) for split,n in c['random']['split_counts'].items()},
            'block_cases':2000,'training_scope':'all blocks of initial and added train; no per-block reset'}
    else:
        from .pipeline import _manifest,_catalog
        store=_manifest(c)
        if a.command in ('register-root','rebind-root'):
            if not a.name or a.destination is None:p.error('--name and --destination are required; no default archive selected')
            result=dict(dry_run=not a.execute,archive_name=a.name,destination=str(a.destination.resolve()))
            if a.execute:
                catalog=_catalog(c,True)
                function=catalog.artifacts.register_root if a.command=='register-root' else catalog.artifacts.rebind_root
                result=function(a.name,a.destination)
        else:
            catalog=_catalog(c)
            if a.command=='cleanup':
                from .checkpoints import checkpoint_cleanup
                result=checkpoint_cleanup(catalog,block_id=a.block,execute=a.execute)
            elif a.command=='seal-block':
                if not a.block:p.error('--block is required')
                expected=[case['id'] for case in store.iter_block(a.block)]
                if not expected:p.error('unknown/empty block')
                result=dict(dry_run=not a.execute,block_id=a.block,expected_cases=len(expected))
                if a.execute:result=catalog.artifacts.seal_block(a.block,expected_case_ids=expected)
            else:
                if not a.block or not a.name:p.error('--block and --name are required')
                result=catalog.artifacts.copy_block(a.block,a.name,execute=a.execute,reserve_bytes=c['storage']['reserve_bytes'])
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return result


if __name__=='__main__':
    result=main()
    if result.get('status')=='insufficient':raise SystemExit(2)
