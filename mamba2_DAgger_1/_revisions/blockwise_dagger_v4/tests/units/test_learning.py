"""Artificial arrays and CPU Linear units only; no native or stage execution."""
from copy import deepcopy
import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from orbit_policy import SCHEMA
from orbit_policy import datasets, features, ml
from orbit_policy.datasets import TeacherDataset, CaseBatchSampler, teacher_rows, validate_evaluation_episode
from orbit_policy.features import history_window, history_reference, OnlineHistory, fit_scaler, transform
from orbit_policy.losses import teacher_regression_loss, require_loss_configuration
from orbit_policy.models import architecture
from orbit_policy.io import write_json


@pytest.fixture(autouse=True)
def guard_direct_stages(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("FORBIDDEN real collection/validation/evaluation/rollout entry")
    for module, names in (("orbit_policy.evaluation", ("validate_policy", "evaluate")),
                          ("orbit_policy.collection", ("collect_case", "collect_cases")),
                          ("orbit_policy.rollout", ("policy_rollout",))):
        loaded = importlib.import_module(module)
        for name in names:
            monkeypatch.setattr(loaded, name, forbidden, raising=False)


def episode(case_id="a", split="train", generation=0, base=1.):
    values = np.vstack([np.full(19, base), np.full(19, base+2), np.full(19, 100000.)])
    states = np.zeros((101, 6))
    states[:, 0] = 3.
    e = dict(schema=SCHEMA, id=case_id, case_id=case_id, split=split, generation=generation,
             data_role="collection", features=values, feature_times=np.arange(0, 101, 50),
             decision_times=np.array([0, 50]), times=np.arange(101), states=states,
             reference=np.zeros((101, 6)), applied_S=np.array([1., -2.]))
    if split == "train":
        e.update(teacher_generation_complete=True, teacher_S=np.array([-5., 7.]),
                 teacher_valid=np.ones(2, dtype=bool), teacher_identifiable=np.ones(2, dtype=bool),
                 teacher_status=np.array([json.dumps(dict(status="converged", failures=0))]*2, dtype="U4096"))
    return e


class FakeCatalog:
    def __init__(self, episodes):
        self.episodes = {str(i): deepcopy(e) for i, e in enumerate(episodes)}
    def iter_refs(self, split=None, maximum_generation=0):
        for path, e in self.episodes.items():
            if (split is None or e["split"] == split) and e["generation"] <= maximum_generation:
                yield dict(path=path, case_id=e["case_id"], split=e["split"], generation=e["generation"],
                           intervals=2, rows=3, identity=path)


def fake_dataset(monkeypatch, episodes, **kwargs):
    catalog = FakeCatalog(episodes)
    monkeypatch.setattr(datasets, "load_episode", lambda path: deepcopy(catalog.episodes[str(path)]))
    scaler = fit_scaler([e for e in episodes if e["split"] == "train" and e["generation"] == 0])
    return TeacherDataset(catalog, scaler, **kwargs)


def loss_config():
    # Test-only explicit numbers, not adopted experiment defaults.
    return dict(mode="teacher_regression_weighted", weighting="prestate_position_error_detached",
                s_loss="mse", s_scale=2., position_scale_m=3., position_weight_power=1.,
                position_weight_max=5., reject_failed_teacher=True, allow_budget_limited_teacher=True)


def test_history_is_row_index_on50second_grid():
    rows = np.arange(121*19).reshape(121, 19)
    first = history_window(rows, 0)
    assert first.shape == (60, 19)
    np.testing.assert_array_equal(first, np.repeat(rows[:1], 60, axis=0))
    np.testing.assert_array_equal(history_window(rows, 59), rows[:60])
    np.testing.assert_array_equal(history_window(rows, 60), rows[1:61])
    assert history_reference(59)["last_TCG"] == 2950
    assert history_reference(60)["first_TCG"] == 50
    assert history_reference(0)["padded_points"] == 59
    with pytest.raises(ValueError):
        history_window(rows, 2950)


def test_online19features50seconds_preserves_historical_weather():
    online = OnlineHistory()
    row = np.zeros(19)
    row[-3:] = [100., 2., 3.]
    online.append(row, 0)
    row[-3:] = [200., 4., 5.]
    online.append(row, 50)
    np.testing.assert_array_equal(online.array()[-2, -3:], [100., 2., 3.])
    assert online.reference()["last_TCG"] == 50
    with pytest.raises(ValueError):
        online.append(row, 51)
    with pytest.raises(ValueError):
        OnlineHistory().append(np.zeros(15), 0)


def test_original19feature_equations_and_frozen_architecture():
    ref = np.array([7000000., 0., 0., 0., 7000., 0.])
    value = features.make_features(ref, ref, 1e-12, -7., 0, atmosphere=[6., 100., 2., 3.])
    assert value.shape == (19,)
    np.testing.assert_allclose(value[12:], [0., -7., 1., 0., 100., 2., 3.], atol=1e-14)
    assert architecture({})["d_model"] == 32
    assert architecture({})["n_layers"] == 2
    with pytest.raises(ValueError, match="frozen"):
        architecture(dict(d_model=64))


def test_stream_scaler_only_initial_train_decisions(monkeypatch):
    initial = episode()
    later = episode(generation=1, base=999.)
    validation = episode(split="validation", base=-999.)
    def stream():
        yield initial
        yield validation
        yield later
    scaler = fit_scaler(stream())
    assert scaler["count"] == 2 and scaler["case_count"] == 1
    np.testing.assert_allclose(scaler["mean"], np.full(19, 2.))
    np.testing.assert_allclose(scaler["std"], np.ones(19))
    eval_trace = deepcopy(initial)
    eval_trace["data_role"] = "evaluation"
    with pytest.raises(ValueError, match="evaluation"):
        fit_scaler([eval_trace])
    assert transform(np.full((60, 19), 2.), scaler).shape == (60, 19)


def test_lazy_teacher_masks_case_isolation_and_bounded_cache(monkeypatch):
    first, second = episode("a"), episode("b", base=10.)
    first["teacher_S"][1] = np.nan
    first["teacher_valid"][1] = False
    first["teacher_identifiable"][1] = False
    first["teacher_status"][1] = json.dumps(dict(status="unidentifiable", failures=0))
    ds = fake_dataset(monkeypatch, [first, second, episode("v", "validation")], cache_cases=1)
    assert len(ds) == 3 and ds.offsets == [0, 1, 3]
    assert not hasattr(ds, "rows") and not hasattr(ds, "features")
    assert ds.counts["unidentifiable_rows"] == 1
    assert float(ds[0]["teacher_S"]) == -5.
    assert ds.context(0)["t_TCG"] == 0
    ds[2]
    assert len(ds.cache) == 1
    assert ds.context(2)["case_id"] == "b" and ds.context(2)["t_TCG"] == 50
    np.testing.assert_array_equal(ds[1]["history"][0], ds[1]["history"][-1])


def test_failed_teacher_rejected_and_budget_limited_counted():
    e = episode()
    e["teacher_status"][0] = json.dumps(dict(status="failed", failures=1))
    e["teacher_S"][0] = np.nan
    e["teacher_valid"][0] = False
    e["teacher_identifiable"][0] = False
    with pytest.raises(ValueError, match="failed teacher rows"):
        teacher_rows(e)
    rows, count = teacher_rows(e, reject_failed_teacher=False)
    assert rows.tolist() == [1] and count["failed_rows"] == 1
    e = episode()
    e["teacher_status"][0] = json.dumps(dict(status="budget_limited", failures=2))
    rows, count = teacher_rows(e)
    assert rows.tolist() == [0, 1] and count["candidate_failures"] == 2
    assert teacher_rows(e, allow_budget_limited_teacher=False)[0].tolist() == [1]


def test_evaluation_labels_not_required_and_not_allowed(monkeypatch):
    e = episode(split="validation")
    assert validate_evaluation_episode(e) is e
    e["teacher_S"] = np.zeros(2)
    with pytest.raises(ValueError, match="no teacher"):
        validate_evaluation_episode(e)
    with pytest.raises(ValueError, match="train-only"):
        TeacherDataset(None, None, split="validation")
    train = episode()
    train["data_role"] = "evaluation"
    with pytest.raises(ValueError, match="evaluation"):
        teacher_rows(train)


def test_case_sampler_offsets_cover_each_eligible_sample(monkeypatch):
    ds = fake_dataset(monkeypatch, [episode("a"), episode("b")])
    sampler = CaseBatchSampler(ds, 1, torch.Generator().manual_seed(7))
    batches = list(sampler)
    assert len(sampler) == 4
    assert sorted(i for batch in batches for i in batch) == list(range(4))
    assert all(len(batch) == 1 for batch in batches)


def test_unresolved_launch_stops_before_access_or_output(tmp_path):
    with pytest.raises(ValueError, match="unresolved"):
        ml.train_policies(object(), dict(loss=dict(mode="unresolved")), tmp_path/"must_not_exist")
    assert not (tmp_path/"must_not_exist").exists()
    config = loss_config()
    config["s_scale"] = None
    with pytest.raises(ValueError, match="explicit"):
        require_loss_configuration(config)
    config = loss_config()
    config["mode"] = "B"
    with pytest.raises(ValueError, match="surrogate"):
        require_loss_configuration(config)


def test_teacher_autograd_gradient_and_detached_position_weights():
    prediction = torch.tensor([-3., 0., 4.], requires_grad=True)
    target = torch.tensor([-5., 0., 8.])
    position = torch.tensor([0., 3., 6.], requires_grad=True)
    loss = teacher_regression_loss(prediction, target, position, loss_config())
    loss.backward()
    expected = 2*(prediction.detach()-target)/4*torch.tensor([1., 2., 3.])/3
    torch.testing.assert_close(prediction.grad, expected)
    assert position.grad is None


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(19, 1)
    def forward(self, history):
        return self.head(history[:, -1]).squeeze(-1)


class TinyTrainingSet:
    refs = [dict(case_id="tiny")]
    offsets = [0, 2]
    counts = dict(included_rows=2)
    def __len__(self):
        return 2
    def __getitem__(self, index):
        return dict(history=torch.full((60, 19), float(index+1)), teacher_S=torch.tensor(float(index-2)),
                    prestate_position_error_m=torch.tensor(0.))


def test_tiny_linear_checkpoint_resume_current_not_best(tmp_path):
    config = dict(loss=loss_config(), model=dict(device="cpu", epochs=3, patience=5, batch_size=1,
                                                learning_rate=.01, weight_decay=0., seed=8))
    base = dict(schema=SCHEMA, task="tiny_unit_only")
    def validation(epoch_start=0, interrupt=False):
        counter = [epoch_start]
        def callback(model, device):
            assert not model.training and not torch.is_grad_enabled()
            counter[0] += 1
            if interrupt and counter[0] == 3:
                raise RuntimeError("test-only interruption")
            return dict(validation_position_rmse_m=float(counter[0]), failures=[])
        return callback
    ml._seed(config["model"])
    full_model = TinyPolicy()
    full = ml._fit(full_model, TinyTrainingSet(), config, tmp_path/"full", base, validate=validation())
    ml._seed(config["model"])
    with pytest.raises(RuntimeError, match="test-only"):
        ml._fit(TinyPolicy(), TinyTrainingSet(), config, tmp_path/"resume", base, validate=validation(interrupt=True))
    partial = torch.load(tmp_path/"resume"/"last.pt", map_location="cpu", weights_only=True)
    assert partial["epoch"] == 2 and partial["best_epoch"] == 1
    assert not ml._same_weights(partial["state_dict"], partial["best_checkpoint"]["state_dict"])
    resumed = ml._fit(TinyPolicy(), TinyTrainingSet(), config, tmp_path/"resume", base, validate=validation(epoch_start=2))
    left = torch.load(tmp_path/"full"/"last.pt", map_location="cpu", weights_only=True)
    right = torch.load(tmp_path/"resume"/"last.pt", map_location="cpu", weights_only=True)
    assert full["best_epoch"] == resumed["best_epoch"] == 1
    assert ml._same_weights(left["state_dict"], right["state_dict"])
    torch.testing.assert_close(left["sampler_rng_state"], right["sampler_rng_state"])
    torch.testing.assert_close(left["rng_state"]["torch"], right["rng_state"]["torch"])
    for pid, state in left["optimizer_state_dict"]["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(value, right["optimizer_state_dict"]["state"][pid][key])
    assert ml._fit(TinyPolicy(), TinyTrainingSet(), config, tmp_path/"resume", base,
                   validate=lambda *_: pytest.fail("completed fit must not validate"))["reused_completed"]


def test_raw_signed_output_and_frozen_predictor_persistence(tmp_path, monkeypatch):
    scaler = fit_scaler([episode()])
    model = TinyPolicy()
    with torch.no_grad():
        model.head.weight.zero_()
    policy = ml.RawPolicy(model, scaler, "cpu")
    for absolute in (-10000., 0., 10000.):
        with torch.no_grad():
            model.head.bias.fill_(absolute)
        assert policy(np.zeros((60, 19))) == absolute
    spec = ml._model_architecture("mamba2", {}, 60)
    checkpoint = ml._checkpoint_base(spec, scaler, "tiny", dict(model={}, loss=loss_config()))
    checkpoint["state_dict"] = model.state_dict()
    (tmp_path/"mamba2").mkdir()
    ml._atomic_torch_save(tmp_path/"mamba2"/"best.pt", checkpoint)
    write_json(tmp_path/"scaler.json", scaler)
    monkeypatch.setattr(ml, "_make_policy", lambda spec: TinyPolicy())
    frozen = ml.PolicyPredictor(tmp_path/"mamba2"/"best.pt", device="cpu")
    assert frozen(np.zeros((60, 19))) == 10000.
    assert not frozen.model.training and all(not p.requires_grad for p in frozen.model.parameters())

