"""Isolated100s fake rollout, tiny metric arrays, persistence, and AST checks.

No evaluate/validate_policy/collection/training/pipeline stage is executed.
The common guard rejects real native/process/stage entry. All temporary files
are inside this project's _checks/tmp and no device/model is constructed.
"""
import ast
from contextlib import contextmanager
from pathlib import Path
import tempfile

import numpy as np
import pytest

from orbit_policy import evaluation, metrics, rollout, verify_saved
from orbit_policy.io import load_episode, save_episode, iter_records, write_json
from orbit_policy.checkpoints import EpisodeJournal
from orbit_policy.artifacts import discover_store


class TinySimulator:
    def __init__(self):
        self.initial_state = np.array([7e6, 0., 0., 0., 7500., 0.])
        self.total_seconds = 100
        self.manifests = [{"backend": "analytic_mock_TEST_ONLY", "id": "isolated-evaluation-unit"}]
        self.queries, self.intervals = [], []
        self.calls, self.request_seconds = 0, 0.

    def feature_observation(self, t, state):
        self.queries.append((t, state.copy()))
        return {"t": t, "raw_density": 1e-12, "atmosphere": [12., 140., 3., 4.], "audit": {"source": "tiny-fake-current-state"}}


@pytest.fixture
def small():
    config = {"duration_sec": 100, "history_points": 60, "warmup_sec": 0,
              "history_startup": "repeat_initial_v1", "update_interval_sec": 50,
              "feature_interval_sec": 50, "position_sample_interval_sec": 1,
              "initial_scale": 1., "rho_ref": 1e-12, "execution": {"max_abs_scale": None}}
    sim = TinySimulator()
    case = {"id": "fake_eval", "split": "test", "split_index":0,"block_id":"test-00000", "patch": {"utc_start":"2024-01-01T00:00:00Z","utc_end":"2024-01-01T00:01:41Z"}}
    reference = np.repeat(sim.initial_state[None], 101, axis=0)
    return config, case, reference, sim


@pytest.fixture
def fake_interval(monkeypatch):
    def held(sim, t0, t1, state, S, sample_interval_sec=1):
        assert t1-t0 == 50 and sample_interval_sec == 1
        sim.intervals.append((t0, t1, state.copy(), S))
        sim.calls+=1;sim.request_seconds+=.05
        values = np.repeat(state[None], 50, axis=0)
        values[:, 0] += np.arange(1, 51)*S
        return values
    monkeypatch.setattr(rollout, "propagate_interval", held)
    return held


@contextmanager
def _temporary():
    root = Path(__file__).resolve().parents[2] / "_checks" / "tmp"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="evaluation-unit-", dir=root) as path:
        yield Path(path)


def load_rollout_checkpoint(path):
    return EpisodeJournal(path.parent/'_resume'/path.stem,store=discover_store(path)).resume(restore_rng=False)


def test_rollout_two_held_actions_and_no_endpoint_decision(small, fake_interval):
    config, case, reference, sim = small
    histories, outputs = [], iter([-2., 0.])
    def policy(history):
        histories.append(history.copy())
        return next(outputs)
    episode = rollout.policy_rollout(config, case, reference, sim, policy=policy, generation=3, policy_identity="frozen-fake")
    assert episode["complete"] and episode["data_role"] == "evaluation"
    np.testing.assert_array_equal(episode["decision_times"], [0, 50])
    np.testing.assert_array_equal(episode["feature_times"], [0, 50, 100])
    np.testing.assert_array_equal(episode["applied_S"], [-2., 0.])
    np.testing.assert_array_equal(episode["history_valid_points"], [1, 2, 3])
    np.testing.assert_array_equal(episode["history_padded_points"], [59, 58, 57])
    assert episode["states"].shape == (101, 6) and episode["features"].shape == (3, 19)
    assert len(histories) == 2 and all(h.shape == (60, 19) for h in histories)
    np.testing.assert_array_equal(histories[0], np.repeat(episode["features"][:1], 60, axis=0))
    np.testing.assert_array_equal(histories[1][-2:], episode["features"][:2])
    assert [item[0] for item in sim.queries] == [0, 50, 100]
    np.testing.assert_array_equal(sim.intervals[1][2], episode["states"][50])
    assert not np.array_equal(sim.intervals[1][2], reference[50])
    assert not any(key.startswith("teacher_") for key in episode)
    with _temporary() as root:
        save_episode(root / "trace.npz", episode)
        loaded = verify_saved.verify_episode(root / "trace.npz")
        np.testing.assert_array_equal(loaded["applied_S"], [-2., 0.])


def test_positive_signed_control_and_restart_are_identical(small, fake_interval):
    config, case, reference, sim = small
    full = rollout.policy_rollout(config, case, reference, sim, constant=3.5)
    with _temporary() as root:
        path = root / "checkpoint.npz"
        first = rollout.policy_rollout(config, case, reference, TinySimulator(), constant=3.5, checkpoint_path=path, stop_after_sec=50)
        assert not first["complete"] and len(first["applied_S"]) == 1
        resumed_sim = TinySimulator()
        resumed = rollout.policy_rollout(config, case, reference, resumed_sim, constant=3.5, checkpoint_path=path)
        np.testing.assert_array_equal(resumed["states"], full["states"])
        np.testing.assert_array_equal(resumed["features"], full["features"])
        assert resumed_sim.intervals[0][0] == 50
        assert [t for t, _ in resumed_sim.queries] == [100]
        np.testing.assert_array_equal(load_rollout_checkpoint(path)["applied_S"], [3.5, 3.5])
        with pytest.raises(ValueError, match="differs"):
            rollout.policy_rollout(config, case, reference, TinySimulator(), constant=-3.5, checkpoint_path=path)


def test_failed_interval_keeps_only_committed_prefix(small, fake_interval, monkeypatch):
    config, case, reference, sim = small
    def fail_second(sim, t0, t1, state, S, **kwargs):
        if t0 == 50:
            raise RuntimeError("deliberate isolated fake interval failure")
        return fake_interval(sim, t0, t1, state, S, **kwargs)
    monkeypatch.setattr(rollout, "propagate_interval", fail_second)
    episode = rollout.policy_rollout(config, case, reference, sim, constant=-8.)
    assert not episode["complete"] and episode["status"] == "failed"
    assert len(episode["times"]) == 51 and len(episode["applied_S"]) == 1
    score = evaluation.score_episode(config, episode)
    assert score["available_prefix_metric_only"] and score["n_points"] == 50


def test_endpoint_observation_failure_does_not_commit_dense_prefix(small, fake_interval, monkeypatch):
    config, case, reference, sim = small
    original = sim.feature_observation
    def observation(t, state):
        if t == 100:
            raise ValueError("fake endpoint observation unavailable")
        return original(t, state)
    monkeypatch.setattr(sim, "feature_observation", observation)
    episode = rollout.policy_rollout(config, case, reference, sim, constant=0.)
    assert len(episode["times"]) == 51 and episode["features"].shape == (2, 19)
    assert episode["failures"][0]["t_TCG"] == 50


def test_invalid_bound_nonfinite_and_endpoint_rules(small, fake_interval):
    config, case, reference, sim = small
    with pytest.raises(ValueError, match="boundary"):
        rollout.policy_rollout(config, case, reference, sim, constant=1., stop_after_sec=1)
    with pytest.raises(ValueError, match="identity"):
        rollout.policy_rollout(config, case, reference, sim, policy=lambda _: 0., checkpoint_path="unused")
    config["execution"]["max_abs_scale"] = 10
    with pytest.raises(ValueError, match="bound"):
        rollout.policy_rollout(config, case, reference, sim, constant=1.)
    config["execution"]["max_abs_scale"] = None
    episode = rollout.policy_rollout(config, case, reference, sim, policy=lambda _: float("nan"))
    assert not episode["complete"] and len(episode["applied_S"]) == 0


def test_startup_boundary_2950_2951_uses_dense_endpoints():
    reference = np.repeat(np.array([[7e6, 0., 0., 0., 7500., 0.]]), 4, axis=0)
    predicted = reference.copy()
    predicted[:, 0] += [1., 2., 3., 4.]
    score = metrics.metric_values(predicted, reference, np.array([2949, 2950, 2951, 2952]))
    assert score["startup"]["n_points"] == score["full_history"]["n_points"] == 2
    assert score["startup"]["last_evaluation_TCG_sec"] == 2950
    assert score["full_history"]["first_evaluation_TCG_sec"] == 2951
    assert score["rmse_3d_m"] == pytest.approx(np.sqrt(30/4))
    assert score["startup"]["rmse_3d_m"] == pytest.approx(np.sqrt(5/2))
    assert score["full_history"]["rmse_3d_m"] == pytest.approx(np.sqrt(25/2))


def test_stream_pool_does_not_average_case_rmse_or_hide_failures():
    reference = np.repeat(np.array([[7e6, 0., 0., 0., 7500., 0.]]), 4, axis=0)
    a, b = reference.copy(), reference[:2].copy()
    a[1:, 0] += 2.
    b[1:, 0] += 4.
    rows = [{**metrics.metric_values(a, reference), "case_id": "a", "complete": True},
            {**metrics.metric_values(b, reference[:2]), "case_id": "b", "complete": False}]
    pooled = metrics.pool_metrics(iter(rows), expected_cases=3)
    assert pooled["n_points"] == 4 and pooled["rmse_3d_m"] == pytest.approx(np.sqrt(28/4))
    assert pooled["complete_cases"] == 1 and pooled["failed_or_incomplete_cases"] == 2
    assert pooled["available_prefix_metric_only"]
    assert metrics.improvements(pooled, pooled)["rmse_3d_improvement_percent"] is None
    stats = metrics.scale_statistics(np.array([-3., 0., 4.]))
    assert [stats[f"{name}_count"] for name in ("negative", "zero", "positive")] == [1, 1, 1]


def test_validation_source_has_no_teacher_or_search_import_and_no_stage_test():
    source = Path(evaluation.__file__).read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    imports = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(name.endswith(("teacher", "search", "collection")) for name in imports)
    validation = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "validate_policy")
    calls = [node for node in ast.walk(validation) if isinstance(node, ast.Call)]
    splits = [node.args[0].value for node in calls if isinstance(node.func, ast.Attribute) and node.func.attr == "iter_split"]
    assert splits == ["validation"]
    # This check reads code only; it does not execute a validation/evaluation job.
    assert "save_validation_traces" in ast.get_source_segment(source, validation)


def test_metric_stream_restart_rebuilds_without_duplicates_and_keeps_old_on_error(tmp_path):
    path=tmp_path/'case_metrics.jsonl.gz'
    with evaluation._metric_stream(path) as stream:stream({'case':'old'})
    before=path.read_bytes()
    with pytest.raises(RuntimeError,match='unit interruption'):
        with evaluation._metric_stream(path) as stream:
            stream({'case':'partial'});raise RuntimeError('unit interruption')
    assert path.read_bytes()==before
    with evaluation._metric_stream(path) as stream:
        stream({'case':'a'});stream({'case':'b'})
    assert list(iter_records([path]))==[{'case':'a'},{'case':'b'}]


def test_large_finite_S_statistics_record_overflow_without_clipping(tmp_path):
    values=np.array([-1e200,0.,1e200])
    stats=metrics.scale_statistics(values)
    assert stats['minimum_S']==-1e200 and stats['maximum_S']==1e200
    assert stats['sum_squared_S'] is None and stats['sum_squared_S_overflow']
    acc=metrics.MetricAccumulator();acc.update(dict(complete=True,S=stats,n_points=0))
    combined=acc.result(1)['S']
    assert combined['sum_squared_S'] is None and combined['sum_squared_S_overflow']
    write_json(tmp_path/'large_finite_S_statistics.json',combined)
    np.testing.assert_array_equal(values,[-1e200,0.,1e200])


def test_completed_rollout_restore_preserves_cumulative_cost(small,fake_interval):
    config,case,reference,sim=small
    with _temporary() as root:
        path=root/'checkpoint.npz'
        rollout.policy_rollout(config,case,reference,sim,constant=1.,checkpoint_path=path,stop_after_sec=50)
        first=load_rollout_checkpoint(path)['performance'];assert first['native_calls']==1
        rollout.policy_rollout(config,case,reference,TinySimulator(),constant=1.,checkpoint_path=path)
        complete=load_rollout_checkpoint(path)['performance']
        assert complete['native_calls']==2 and complete['request_seconds']==pytest.approx(.1)
        assert complete['wall_seconds']>=first['wall_seconds']
        fresh=TinySimulator()
        again=rollout.policy_rollout(config,case,reference,fresh,constant=1.,checkpoint_path=path)['performance']
        assert again['restored_without_propagation'] and not fresh.intervals and not fresh.queries
        assert again['wall_seconds']==complete['wall_seconds'] and again['native_calls']==2


def test_empty_saved_run_and_missing_train_audit_are_not_verified(tmp_path):
    with pytest.raises(FileNotFoundError):verify_saved.verify(tmp_path)
    with pytest.raises(ValueError,match='audit is missing'):
        verify_saved._verify_teacher_records(tmp_path/'absent.jsonl.gz',dict(split='train',data_role='collection'))
    assert verify_saved._verify_teacher_records(tmp_path/'absent.jsonl.gz',dict(split='validation',data_role='collection'))==0


def test_position_statistics_overflow_is_explicit_numeric_failure():
    ref=np.repeat(np.array([[7e6,0.,0.,0.,7500.,0.]]),2,axis=0)
    states=ref.copy();states[1,0]=1e200
    with pytest.raises(FloatingPointError):metrics.metric_values(states,ref)


def test_time_aggregated_position_SSE_overflow_is_explicit():
    ref=np.repeat(np.array([[7e6,0.,0.,0.,7500.,0.]]),4,axis=0)
    states=ref.copy();states[1:,0]=1e154
    with pytest.raises(FloatingPointError):metrics.metric_values(states,ref)


def test_case_aggregated_SSE_overflow_keeps_previous_accumulator():
    accumulator=metrics.MetricAccumulator()
    row=dict(n_points=1,complete=True,sum_squared_xyz_m2=[1e308,0.,0.],sum_squared_rtn_m2=[1e308,0.,0.])
    accumulator.update(row)
    with pytest.raises(FloatingPointError):accumulator.update(row)
    assert accumulator.reported==1 and accumulator.n==1 and accumulator.sse_xyz[0]==1e308
