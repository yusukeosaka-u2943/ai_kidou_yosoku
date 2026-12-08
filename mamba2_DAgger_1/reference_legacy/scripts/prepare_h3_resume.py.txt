"""Validate h=3 before migrating an untrained h=.01 teacher collection."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orbit_policy.config import load_config
from orbit_policy.io import read_json
from orbit_policy.pipeline import collection_config
from orbit_policy.diagnose_position import diagnose
from scripts.check_position_diagnostics import check
from scripts.freeze_position_training import freeze


def prepare(config_path):
    config = load_config(config_path)
    directory = Path(config['output_dir'])
    saved_path = directory / 'config.resolved.json'
    if not saved_path.exists():
        return 'fresh collection'
    saved = read_json(saved_path)
    if saved == config:
        return 'configuration already matches'
    if collection_config(saved) != collection_config(config):
        raise ValueError('collection changed; preserve existing run and select a new output')
    before, after = deepcopy(saved['position_loss']), deepcopy(config['position_loss'])
    old_h, new_h = before.pop('finite_difference_h'), after.pop('finite_difference_h')
    before.pop('selection', None)
    after.pop('selection', None)
    if before != after or old_h != .01 or new_h != 3.:
        raise ValueError('only the reviewed h=.01 to h=3 migration is supported')
    if any((directory / 'models').rglob('*.pt')):
        raise ValueError('weights already exist; preserve this experiment and use a new output')
    if (directory / 'config.before_training_choices.json').exists():
        raise FileExistsError('training choices already archived; inspect before retrying')
    checks = directory.parent.parent / 'checks'
    checks.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='h3_resume_', dir=checks)) / 'report'
    report = diagnose(config, output, case_count=15, points=16, deltas=(1.,), widths=(3.,))
    check(config, report)
    freeze(config_path, output / 'diagnostics.json')
    return 'h=3 validated and frozen; initial teacher trajectories preserved'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    print(prepare(parser.parse_args().config))
