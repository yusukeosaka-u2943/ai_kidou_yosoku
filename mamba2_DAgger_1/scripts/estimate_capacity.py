"""Read-only numeric estimates, capacity audit and explicit artificial compression evidence."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from orbit_policy.config import load_config
from orbit_policy.capacity import estimate


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'configs/production_50s.json')
    p.add_argument('--candidate-record-bytes',type=float)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--audit',action='store_true');mode.add_argument('--check-space',action='store_true')
    p.add_argument('--fixture-root',type=Path,help='explicit tiny artificial _checks/tmp NPZ directory; audit only')
    p.add_argument('--block');p.add_argument('--generation',type=int,default=0)
    p.add_argument('--purpose',choices=('collect','train','evaluate'),default='collect')
    a=p.parse_args(argv);c=load_config(a.config)
    if a.fixture_root and not a.audit:p.error('--fixture-root requires --audit')
    if a.audit:
        from orbit_policy.storage_audit import capacity_report
        value=capacity_report(c,fixture_root=a.fixture_root)
    elif a.check_space:
        from orbit_policy.storage_audit import check_capacity
        value=check_capacity(c,purpose=a.purpose,block_id=a.block,generation=a.generation,raise_on_insufficient=False)
    else:value=estimate(c,a.candidate_record_bytes)
    print(json.dumps(value,indent=2,ensure_ascii=False))
    return value

if __name__=='__main__':
    result=main()
    if result.get('status')=='insufficient':raise SystemExit(2)
