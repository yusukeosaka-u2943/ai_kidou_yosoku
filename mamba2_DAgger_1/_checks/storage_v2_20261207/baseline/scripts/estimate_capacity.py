"""Print formula-based estimates only; does not create cases or jobs."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from orbit_policy.config import load_config
from orbit_policy.capacity import estimate
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'configs/production_50s.json')
    p.add_argument('--candidate-record-bytes',type=float)
    a=p.parse_args();print(json.dumps(estimate(load_config(a.config),a.candidate_record_bytes),indent=2))
