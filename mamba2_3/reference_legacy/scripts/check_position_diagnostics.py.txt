"""Reject failed/mismatched FD probes before the long production training."""
import argparse
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from orbit_policy.config import load_config
from orbit_policy.io import read_json, fingerprint
from orbit_policy.pipeline import collection_config


def check(config,report):
    if (report.get('schema')!=config['schema'] or report.get('backend')!=config['backend']
            or not report.get('validation_only')
            or report.get('collection_identity')!=fingerprint(collection_config(config))):
        raise ValueError('diagnostics do not match this validation collection')
    settings=config['position_loss']
    selected=[r for r in report['samples'] if r['delta_m']==settings['position_huber_delta_m']
              and r['h']==settings['finite_difference_h']]
    if not selected or any(r['status']!='stable' for r in selected):
        raise ValueError('selected h/delta have failed or missing finite-difference diagnostics')
    if any(r.get('split')!='validation' for r in selected):
        raise ValueError('diagnostics must use validation contexts')
    return len(selected)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--report',required=True,type=Path)
    a=p.parse_args()
    print('Stable validation contexts:',check(load_config(a.config),read_json(a.report)))
