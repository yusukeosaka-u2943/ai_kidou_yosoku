"""Freeze validated delta/h before first training, retaining collected geometry."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from orbit_policy.config import load_config, require_training_choices
from orbit_policy.io import read_json, write_json, fingerprint, sha256
from orbit_policy.pipeline import collection_config


def freeze(config_path,diagnostic_path):
    config=load_config(config_path)
    require_training_choices(config)
    directory=Path(config['output_dir'])
    if any((directory/'models').rglob('*.pt')):
        raise ValueError('weights already exist; preserve this experiment and use a new output')
    saved=read_json(directory/'config.resolved.json')
    if collection_config(saved)!=collection_config(config):
        raise ValueError('only position-loss choices can be frozen after collection')
    report=read_json(diagnostic_path)
    if (report.get('schema')!=config['schema'] or report.get('backend')!=config['backend']
            or not report.get('validation_only')
            or report.get('collection_identity')!=fingerprint(collection_config(config))):
        raise ValueError('diagnostics do not belong to this validation collection')
    loss=config['position_loss']
    matching=[r for r in report['samples'] if r['delta_m']==loss['position_huber_delta_m']
              and r['h']==loss['finite_difference_h']]
    if not matching or any(r['status']!='stable' for r in matching):
        raise ValueError('selected delta/h have failed or missing stability diagnostics')
    archive=directory/'config.before_training_choices.json'
    if archive.exists():raise FileExistsError('choices already frozen; preserve the existing record')
    write_json(archive,saved)
    write_json(directory/'position_choices.json',dict(delta_m=loss['position_huber_delta_m'],
        h=loss['finite_difference_h'],diagnostic_sha256=sha256(diagnostic_path),
        validation_contexts=len(matching),old_config_fingerprint=fingerprint(saved)))
    write_json(directory/'config.resolved.json',config)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--diagnostics',required=True,type=Path)
    a=p.parse_args();freeze(a.config,a.diagnostics)
    print('Training choices frozen; collected trajectories preserved')
