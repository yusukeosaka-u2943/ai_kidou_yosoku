"""Limited artificial-array/network units. No training/collection/evaluation jobs.

The default native entry and legacy native constructor always fail in this file.
PositionOracle is tested only with a tiny explicitly injected fake propagator.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from orbit_policy import SCHEMA
from orbit_policy import datasets, native
from orbit_policy.contracts import PROJECT_ROOT
from orbit_policy.datasets import PositionDataset, CaseBatchSampler, validate_episode, dataset_fingerprint
from orbit_policy.features import (FEATURE_NAMES, HISTORY_STARTUP, OnlineHistory,
                                   fit_scaler, make_features)
from orbit_policy.io import save_episode, sha256, fingerprint, load_episode
from orbit_policy.ml import (policy_batch_loss, save_epoch_checkpoints, restore_training_state,
                             _optimizer, _rng_state, _validate_resume_checkpoint, _load_checkpoint,
                             _make_policy, _initial_train_episodes)
from orbit_policy.position_loss import PositionOracle, central_difference, position_huber
from orbit_policy.storage import EpisodeCatalog


@pytest.fixture(autouse=True)
def forbid_real_calculation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("real Fortran/job entry forbidden in limited units")
    monkeypatch.setattr(native, "open_session", forbidden)
    monkeypatch.setattr(native.NativeSession, "__init__", forbidden)
    monkeypatch.setattr(native._ExistingSession, "__init__", forbidden)
    # These units run a CPU Linear only, even on a host with CUDA available.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def artificial_episode(case_id="train1", split="train", generation=0, offset=0.):
    features = np.arange(3 * 19, dtype=float).reshape(3, 19) + offset
    states = np.arange(18, dtype=float).reshape(3, 6)
    reference = states + np.r_[10., 20., 30., 0., 0., 0.]
    reference[0] = states[0]
    features[0, 13] = 1.
    features[1:, 13] = 1. if generation == 0 else 2.
    return dict(schema=SCHEMA, id=case_id, case_id=case_id,
                split=split, generation=generation, complete=True,
                case=dict(id=case_id, split=split, patch={}),
                collection_kind="initial_S1" if generation == 0 else "self_rollout",
                model_identity=None if generation == 0 else "frozen_best_mock",
                native_identity="artificial-native", native_manifests=[{"mock": True}],
                history_startup=HISTORY_STARTUP, duration_sec=2,
                times=np.arange(3, dtype=np.int64), decision_times=np.arange(2, dtype=np.int64),
                states=states, reference=reference,
                features=features, applied_S=np.ones(2) if generation == 0 else np.full(2, 2.))


def register(catalog, episode):
    path = catalog.root / (episode["id"] + "_g" + str(episode["generation"]) + ".npz")
    save_episode(path, episode)
    catalog.register(dict(case_id=episode["case_id"], split=episode["split"],
                          generation=episode["generation"], path=str(path), sha256=sha256(path),
                          rows=3, intervals=2, identity=fingerprint({"id": episode["id"]}),
                          native_identity=episode["native_identity"],
                          collection_kind=episode["collection_kind"]))
    return path


def test_lazy_label_free_dataset_timing_cache_sampler(tmp_path, monkeypatch):
    assert tmp_path.resolve().is_relative_to(PROJECT_ROOT / "_checks" / "tmp")
    catalog = EpisodeCatalog(tmp_path / "catalog", create=True)
    first, second = artificial_episode(), artificial_episode("train2", offset=2.)
    register(catalog, first); register(catalog, second)
    scaler = fit_scaler(iter([first, second]))
    loaded = []
    original = datasets.load_episode
    def counted(path):
        loaded.append(str(path)); return original(path)
    monkeypatch.setattr(datasets, "load_episode", counted)
    dataset = PositionDataset(catalog, scaler, "train", cache_cases=1)
    assert not loaded and len(dataset) == 4 and not hasattr(dataset, "rows")
    assert dataset.offsets.tolist() == [0, 2, 4]
    history, index = dataset[0]
    assert history.shape == (60, 19) and index == 0
    assert torch.equal(history[0], history[-1])  # repeat-initial, no warm-up
    context = dataset.context(1)
    assert context["t_TCG"] == 1
    np.testing.assert_array_equal(context["state_si"], first["states"][1])
    np.testing.assert_array_equal(context["reference_position_next_m"], first["reference"][2, :3])
    assert len(loaded) == 1
    dataset[2]; assert len(dataset._cache) == 1
    dataset[0]; assert len(loaded) == 3
    sampler = CaseBatchSampler(dataset, 1, torch.Generator().manual_seed(9))
    assert sorted(i for batch in sampler for i in batch) == list(range(4))
    assert len(sampler) == 4
    with pytest.raises(ValueError, match="test cannot"):
        PositionDataset(catalog, scaler, "test")


def test_schema_no_labels_and_train_only_additional():
    episode = artificial_episode()
    validate_episode(episode)
    episode["actions"] = np.ones(2)
    with pytest.raises(ValueError, match="label"):
        validate_episode(episode)
    episode = artificial_episode("v", "validation", generation=1)
    with pytest.raises(ValueError, match="train only"):
        validate_episode(episode)
    episode = artificial_episode(); episode["schema"] = "old-19-feature-schema"
    with pytest.raises(ValueError, match="schema"):
        validate_episode(episode)
    episode = artificial_episode(); episode["times"] = np.array([0, 2, 3])
    with pytest.raises(ValueError, match="align"):
        validate_episode(episode)


def test_streaming_scaler_unique_observed_gen0_train_rows(tmp_path):
    train1, train2 = artificial_episode(), artificial_episode("b", offset=100.)
    later = artificial_episode("train1", generation=1, offset=1e8)
    validation = artificial_episode("v", "validation", offset=1e9)
    scaler = fit_scaler((e for e in [train1, later, validation, train2]))
    expected = np.concatenate([train1["features"][:2], train2["features"][:2]])
    assert scaler["count"] == 4 and scaler["case_count"] == 2 and scaler["generation"] == 0
    np.testing.assert_allclose(scaler["mean"], expected.mean(0), atol=1e-12)
    expected_std = expected.std(0); expected_std[expected_std == 0] = 1.
    np.testing.assert_allclose(scaler["std"], expected_std, atol=1e-12)
    catalog = EpisodeCatalog(tmp_path / "initial_only", create=True)
    register(catalog, train1); register(catalog, later); register(catalog, validation)
    assert [e["generation"] for e in _initial_train_episodes(catalog, 60)] == [0]
    dataset = PositionDataset(catalog, scaler, "train", maximum_generation=1)
    assert len(dataset) == 4
    assert len(PositionDataset(catalog, scaler, "validation", maximum_generation=0)) == 2


def test_training_identity_never_reads_test_catalog():
    class CatalogSpy:
        def __init__(self):
            self.calls = []
        def iter_refs(self, split=None, maximum_generation=0):
            assert split in ("train", "validation")
            self.calls.append((split, maximum_generation))
            yield dict(case_id=split, generation=0, split=split, sha256="artificial-hash",
                       intervals=2, native_identity="mock")
        def data_identity(self, *args):
            raise AssertionError("all-split identity must not be used for learning")
    catalog = CatalogSpy()
    assert len(dataset_fingerprint(catalog, 60, 2)) == 64
    assert catalog.calls == [("train", 2), ("validation", 0)]


def test_feature19_and_lmst_period_boundary():
    state = np.array([7e6, 0., 0., 0., 7500., 0.])
    rows = [make_features(state, state, 1e-12, 1., 0., atmosphere=(L, 100., 3., 4.))
            for L in (0.001, 23.999)]
    assert len(FEATURE_NAMES) == 19
    np.testing.assert_allclose(rows[0][15], rows[1][15], atol=1e-12)
    assert rows[0][14] == pytest.approx(-rows[1][14], abs=1e-12)
    assert rows[0][17:].tolist() == [3., 4.]
    online = OnlineHistory(); online.append(rows[0], 0)
    assert online.array().shape == (60, 19)
    with pytest.raises(ValueError):
        online.append(np.zeros(15), 1)


class TinyPhysicalMock:
    """Artificial x_next=S, all calls must restore the exact same context."""
    def __init__(self):
        self.calls = []
    def propagate(self, t0, t1, state, scale):
        self.calls.append((t0, t1, state.copy(), scale))
        output = state.copy(); output[:3] = [scale, 0., 0.]
        return output
    def close(self):
        pass


def oracle_config():
    return dict(backend="analytic_mock_TEST_ONLY", execution={"max_abs_scale": None},
                position_loss=dict(workers=1, finite_difference_h=3., position_huber_delta_m=1.,
                                   stability_factors=[.5, 1., 2.], check_every_batches=100,
                                   stability_rtol=.2, stability_atol=1e-12))


class OneContext:
    def context(self, index):
        return dict(case={"id": "tiny"}, t_TCG=11, state_si=np.arange(6, dtype=float),
                    reference_position_next_m=np.zeros(3), native_identity="unused_mock")


def test_current_s_fd_autograd_adamw_and_validation_no_update(tmp_path):
    fake = TinyPhysicalMock()
    oracle = PositionOracle(oracle_config(), tmp_path / "oracle", opener=lambda *args: fake)
    model = nn.Linear(1, 1, bias=False)
    # SignedSPolicy normally returns [batch]; squeeze makes this tiny model equivalent.
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__(); self.linear = model
        def forward(self, values):
            return self.linear(values).squeeze(-1)
    tiny = Tiny()
    with torch.no_grad():
        model.weight.fill_(10.)
    optimizer = _optimizer(tiny, {"learning_rate": .1, "weight_decay": 0.})
    batch = (torch.ones(1, 1), torch.tensor([0]))
    try:
        optimizer.zero_grad(set_to_none=True)
        loss = policy_batch_loss(tiny, batch, OneContext(), oracle, "cpu", training=True)
        assert float(loss.detach()) == pytest.approx(9.5)
        loss.backward()
        assert float(model.weight.grad.item()) == pytest.approx(1.)
        optimizer.step()
        assert model.weight.item() < 10.
        assert [c[3] for c in fake.calls] == [10., 11.5, 8.5, 13., 7., 16., 4.]
        assert all(c[:2] == (11, 12) for c in fake.calls)
        assert all(np.array_equal(c[2], np.arange(6)) for c in fake.calls)
        before = {k: v.clone() for k, v in tiny.state_dict().items()}
        count = len(fake.calls)
        validation = policy_batch_loss(tiny, batch, OneContext(), oracle, "cpu", training=False)
        assert not validation.requires_grad and not tiny.training
        assert len(fake.calls) == count + 1
        assert fake.calls[-1][3] == pytest.approx(model.weight.item())
        assert all(torch.equal(before[k], v) for k, v in tiny.state_dict().items())
    finally:
        oracle.close()


def test_fd_failure_and_radial_huber():
    assert float(position_huber(np.sqrt(3.), 1.)) == pytest.approx(np.sqrt(3.) - .5)
    def fail_one_side(S):
        if S < 10.:
            raise RuntimeError("minus probe failed")
        return S
    with pytest.raises(RuntimeError, match="minus probe"):
        central_difference(fail_one_side, 10., 3., 1.)
    with pytest.raises(FloatingPointError):
        central_difference(lambda S: np.nan if S < 10. else S, 10., 3., 1.)
    with pytest.raises(FloatingPointError, match="unstable"):
        central_difference(lambda S: S ** 4, 1., 3., 1., check=True)


def test_best_last_and_resume_current_optimizer_rng(tmp_path):
    model = nn.Linear(1, 1, bias=False)
    optimizer = _optimizer(model, {"learning_rate": .01, "weight_decay": 0.})
    generator = torch.Generator().manual_seed(13)
    base = dict(schema=SCHEMA, checkpoint_version=2)
    def state(epoch, validation):
        return {**base, "epoch": epoch, "history": [{}] * epoch,
                "state_dict": deepcopy(model.state_dict()),
                "optimizer_state_dict": deepcopy(optimizer.state_dict()),
                "rng_state": _rng_state(), "sampler_rng_state": generator.get_state(),
                "validation_loss": validation}
    optimizer.zero_grad(); model(torch.ones(1, 1)).sum().backward(); optimizer.step()
    best1 = state(1, 1.)
    best_path, last_path = tmp_path / "best.pt", tmp_path / "last.pt"
    selected = save_epoch_checkpoints(best_path, last_path, best1, None, improved=True)
    optimizer.zero_grad(); model(torch.ones(1, 1)).sum().backward(); optimizer.step()
    torch.randperm(8, generator=generator)
    current2 = state(2, 2.)
    save_epoch_checkpoints(best_path, last_path, current2, selected, improved=False)
    disk_best = torch.load(best_path, weights_only=True)
    disk_last = torch.load(last_path, weights_only=True)
    assert disk_best["epoch"] == 1 and disk_last["epoch"] == 2
    assert torch.equal(disk_best["state_dict"]["weight"], best1["state_dict"]["weight"])
    assert torch.equal(model.weight, current2["state_dict"]["weight"])
    assert not torch.equal(disk_best["state_dict"]["weight"], disk_last["state_dict"]["weight"])
    _validate_resume_checkpoint(disk_last, base)
    restored = nn.Linear(1, 1, bias=False)
    restored_optimizer = _optimizer(restored, {"learning_rate": .01, "weight_decay": 0.})
    restored_generator = torch.Generator()
    restore_training_state(restored, restored_optimizer, restored_generator, disk_last)
    assert torch.equal(restored.weight, disk_last["state_dict"]["weight"])
    assert restored_optimizer.state_dict()["state"][0]["step"] == 2
    assert torch.equal(restored_generator.get_state(), disk_last["sampler_rng_state"])
    old = tmp_path / "old.pt"; torch.save({"schema": "old"}, old)
    with pytest.raises(ValueError, match="schema"):
        _load_checkpoint(old, None, "policy")
    with pytest.raises(ValueError, match="Mamba"):
        _make_policy({"kind": "history_mlp"})
