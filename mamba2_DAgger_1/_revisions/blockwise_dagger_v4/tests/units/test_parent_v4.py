"""Parent boundary/preservation checks only; no workflow, model fit or E2E."""
from pathlib import Path
from copy import deepcopy
import ast,hashlib,json,importlib,io,contextlib
import pytest
import numpy as np
from orbit_policy import SCHEMA
from orbit_policy.config import load_config,validate
from orbit_policy.contracts import PROJECT_ROOT,RAID_NAMESPACE

@pytest.fixture(autouse=True)
def forbid_stages(monkeypatch):
    def fail(*a,**k):raise AssertionError('FORBIDDEN real/mock workflow in parent v4 checks')
    for module,names in [('blockwise',['train_block','collect_dagger_block','run_block','run_all','evaluate_final']),('collection',['collect_case','collect_cases','generate_reference','generate_episode']),('ml',['train_policies','_fit','_make_policy']),('evaluation',['evaluate','validate_policy']),('rollout',['policy_rollout'])]:
        obj=importlib.import_module('orbit_policy.'+module)
        for name in names:monkeypatch.setattr(obj,name,fail)


def test_pure_configuration_currentblock_scope_no_old_replay_or_final_fit(monkeypatch):
    monkeypatch.setattr(np.random,'default_rng',lambda *a,**k:pytest.fail('config must not draw'))
    before=RAID_NAMESPACE.exists();c=load_config(PROJECT_ROOT/'configs/production_50s.json')
    assert c['schema']==SCHEMA and c['random']['split_counts']==dict(train=200000,validation=100,test=100)
    assert c['blockwise']==dict(enabled=True,block_cases=2000,carry_optimizer=True,normalization='first_block_initial_train_frozen',replay_previous_blocks=False,final_cumulative_training=False,handoff='previous_block_post_dagger_best',dagger_scope='current_block_only',evaluation_policy='last_block_post_dagger_best')
    assert 'blockwise_dagger_v4/runs/' in c['output_dir'] and c['native']['sampled_propagation']
    assert c['duration_sec']==6000 and c['history_points']==60 and c['update_interval_sec']==50
    assert RAID_NAMESPACE.exists()==before


@pytest.mark.parametrize('key,value',[('replay_previous_blocks',True),('final_cumulative_training',True),('normalization','per_block_refit')])
def test_configuration_rejects_cumulative_or_refit_modes(key,value):
    c=load_config(PROJECT_ROOT/'configs/production_50s.json');c['blockwise'][key]=value
    with pytest.raises(ValueError,match='current-block-only'):validate(c)


def test_v3_source_and_physics_loss_models_remain_unchanged():
    snapshot=json.loads((PROJECT_ROOT/'_checks/blockwise_v4/source_before.json').read_text());src=Path(snapshot['source'])
    for row in snapshot['files']:
        assert hashlib.sha256((src/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
        rel=row['path']
        if rel.startswith('source/') or rel.startswith('history_mlp/') or rel in ['orbit_policy/models.py','orbit_policy/features.py','orbit_policy/losses.py','orbit_policy/position_response.py','orbit_policy/search.py','orbit_policy/teacher.py','orbit_policy/native.py','orbit_policy/timing.py','orbit_policy/space_weather.py','orbit_policy/central_drag.py']:
            assert hashlib.sha256((PROJECT_ROOT/rel).read_bytes()).hexdigest()==row['sha256'],rel
    old=json.loads((src/'configs/production_50s.json').read_text());new=load_config(PROJECT_ROOT/'configs/production_50s.json')
    for key in ['random','loss','search','space_weather','model']:assert old[key]==new[key],key


def test_old_cumulative_pipeline_entry_is_disabled_without_running_it():
    tree=ast.parse((PROJECT_ROOT/'orbit_policy/pipeline.py').read_text())
    for name in ['train','dagger','evaluate']:
        f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert isinstance(f.body[0],ast.Raise) and len(f.body)==1


def test_cli_inspect_and_help_do_not_start_any_stage(capsys):
    from orbit_policy.__main__ import main
    main(['inspect','--config',str(PROJECT_ROOT/'configs/production_50s.json')])
    result=json.loads(capsys.readouterr().out)
    assert result['final_cumulative_training'] is False and result['blockwise']['replay_previous_blocks'] is False
    with pytest.raises(SystemExit) as e:main(['--help'])
    assert e.value.code==0


@pytest.mark.parametrize('command',['collect','train','dagger','run-block'])
def test_currentblock_cli_requires_explicit_block(command):
    from orbit_policy.__main__ import main
    with pytest.raises(SystemExit) as e:main([command,'--config',str(PROJECT_ROOT/'configs/production_50s.json'),'--execute'])
    assert e.value.code==2


def test_future_wrapper_has_no_old_all_train_or_automatic_data_deletion():
    text=(PROJECT_ROOT/'scripts/run_blockwise.sh').read_text()
    assert '-m orbit_policy run-all' in text and 'blockwise_dagger_v4' in text
    assert '-m orbit_policy train ' not in text and '-m orbit_policy dagger ' not in text
    assert 'cleanup' not in text and 'register-root' not in text and 'rm -' not in text
    assert '--execute' in text and 'check' in text


def test_stage_code_has_no_optimizer_or_full_dataset_fit_calls():
    tree=ast.parse((PROJECT_ROOT/'orbit_policy/blockwise.py').read_text())
    final=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_final')
    for node in ast.walk(final):
        if isinstance(node,ast.Call):
            assert not(isinstance(node.func,ast.Name) and node.func.id in ['train_policies','train_block','_fit'])
            assert not(isinstance(node.func,ast.Attribute) and node.func.attr in ['train','train_policies','_fit'])
