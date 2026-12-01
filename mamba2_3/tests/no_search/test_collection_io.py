"""Tiny collector/I/O units only: injected 2-interval fake sessions, no jobs."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest

from orbit_policy import SCHEMA
from orbit_policy.collection import collect_case
from orbit_policy.io import atomic_npz, load_episode, read_json, save_episode, validate_episode
from orbit_policy.storage import EpisodeCatalog


def case(split="train", name="tiny_case"):
    return dict(id=name, split=split, patch=dict(utc_start="2018-01-01 00:00:00",
        utc_end="2018-01-01 00:00:03", a_km=6878.137, rishin_e=0., i_rad=0.,
        LargeOmega_rad=0., small_omega_rad=0., heikin_M0_rad=0.), draw_index=0)


def config(root):
    return dict(output_dir=str(root), duration_sec=2, history_points=60,
        history_startup="repeat_initial_v1", warmup_sec=0, rho_ref=1e-12,
        backend="mock", native={}, collection_resource_identity="fixture-resources-v1",
        execution=dict(case_workers=1, checkpoint_every_sec=1, resume=True))


class FakeSession:
    def __init__(self, factory, model, one_case):
        self.factory, self.model = factory, model
        self.total_seconds = 3.00000001  # UTC envelope may exceed integrated TCG duration.
        self.epoch_utc = one_case["patch"]["utc_start"]
        self.initial_state = np.array([6878137., 0., 0., 0., 7500., 0.])
        self.manifests = [dict(backend="analytic_mock_TEST_ONLY", model=model,
                               fixture="two-interval-collector", epoch_utc=self.epoch_utc)]
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def feature_observation(self, t, state):
        self.factory.feature_calls.append((self.model, t, state.copy()))
        assert self.model == "DTM2020"
        return dict(t=t, raw_density=1e-12, atmosphere=[23.99 if t==0 else .01, 100., 2., 3.])
    def propagate(self, t0, t1, state, S):
        assert t1 == t0+1
        self.factory.calls.append((self.model, t0, t1, state.copy(), S))
        if self.model == "DTM2020" and t0 == self.factory.fail_t:
            self.factory.fail_t = None
            raise RuntimeError("artificial one-sided propagation failure")
        result = state.copy()
        result[1] += state[4]
        result[0] += .1 if self.model.lower().startswith("nrl") else S
        return result


class FakeFactory:
    def __init__(self, fail_t=None):
        self.calls, self.feature_calls, self.opened = [], [], []
        self.fail_t = fail_t
    def __call__(self, cfg, one_case, work, model="DTM2020"):
        self.opened.append(model)
        return FakeSession(self, model, one_case)


def deny_open(*args, **kwargs):
    raise AssertionError("real calculation entry reached")


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_initial_is_exact_s1_and_no_label_dependencies(tmp_path, split):
    cfg = config(tmp_path/split)
    catalog = EpisodeCatalog(cfg["output_dir"], create=True)
    fake = FakeFactory()
    result = collect_case(cfg, case(split), catalog, opener=fake)
    assert result["status"] == "complete"
    assert fake.opened == ["nrlmsis2.1", "DTM2020"]
    ep = load_episode(result["path"])
    assert ep["states"].shape == ep["reference"].shape == (3, 6)
    assert ep["features"].shape == (3, 19)
    assert np.array_equal(ep["times"], [0, 1, 2])
    assert np.array_equal(ep["decision_times"], [0, 1])
    assert np.array_equal(ep["applied_S"], [1., 1.])
    assert np.array_equal(ep["states"][0], ep["reference"][0])
    assert all(row[4] == 1. for row in fake.calls)
    assert not {"actions", "teacher_S", "behavior_actions", "candidates"}.intersection(ep)
    assert not any("candidate" in p.name or "teacher" in p.name for p in Path(cfg["output_dir"]).rglob("*"))
    # Correct features are observed at the evolving DTM states, including t0.
    for _, t, state in fake.feature_calls:
        assert np.array_equal(state, ep["states"][t])
    cached = collect_case(cfg, case(split), catalog, opener=deny_open)
    assert cached["cached"]


def test_failure_preserves_prefix_and_resumes_same_interval(tmp_path):
    cfg = config(tmp_path/"resume")
    catalog = EpisodeCatalog(cfg["output_dir"], create=True)
    fake = FakeFactory(fail_t=1)
    failed = collect_case(cfg, case(), catalog, opener=fake)
    assert failed["status"] == "failed" and failed["t_TCG"] == 1
    folder = Path(cfg["output_dir"])/"collections/000/train/tiny_case"
    prefix = read_json(folder/"checkpoint.json")["episode"]
    assert prefix["times"] == [0, 1]
    assert prefix["applied_S"] == [1.]
    before = len(fake.calls)
    result = collect_case(cfg, case(), catalog, opener=fake)
    assert result["status"] == "complete"
    assert [(x[0], x[1]) for x in fake.calls[before:]] == [("DTM2020", 1)]
    assert len(list(folder.glob("failure_*.json"))) == 1
    assert catalog.lookup("tiny_case", 0)["status"] == "complete"


def test_fixed_policy_self_rollout_is_train_only_and_no_nrl_reset(tmp_path):
    cfg = config(tmp_path/"self")
    catalog = EpisodeCatalog(cfg["output_dir"], create=True)
    fake = FakeFactory()
    collect_case(cfg, case(), catalog, opener=fake)
    seen = []
    def policy(history):
        seen.append(history.copy())
        return -4.25  # Outside the retired search bounds; must remain unchanged.
    before = len(fake.calls)
    result = collect_case(cfg, case(), catalog, generation=1, policy=policy,
                          policy_identity="fixed-best-test-v1", opener=fake)
    assert result["status"] == "complete"
    ep = load_episode(result["path"])
    assert ep["collection_kind"] == "self_rollout"
    assert np.array_equal(ep["applied_S"], [-4.25, -4.25])
    assert all(row[0] == "DTM2020" for row in fake.calls[before:])
    assert np.array_equal(fake.calls[before+1][3], ep["states"][1])
    assert not np.array_equal(ep["states"][1], ep["reference"][1])
    assert np.array_equal(seen[0], np.repeat(ep["features"][:1], 60, axis=0))
    assert seen[1][-1, 13] == -4.25
    for split in ("validation", "test"):
        with pytest.raises(ValueError, match="train"):
            collect_case(cfg, case(split), catalog, generation=1, policy=policy,
                         policy_identity="fixed-best-test-v1", opener=deny_open)


def fixture_episode():
    c = case()
    features = np.zeros((3, 19)); features[:, 13] = [1., 1., -2.]
    return dict(schema=SCHEMA, case=c, case_id=c["id"], id=c["id"], split="train",
        generation=0, complete=True, collection_kind="self_rollout", native_identity="fake-native",
        duration_sec=2, times=np.arange(3), reference_times=np.arange(3),
        states=np.ones((3, 6)), reference=np.ones((3, 6)), features=features,
        applied_S=np.array([1., -2.]), decision_times=np.arange(2))


def test_strict_npz_roundtrip_and_old_format_rejection(tmp_path):
    ep = fixture_episode()
    path = tmp_path/"episode.npz"
    save_episode(path, ep)
    actual = load_episode(path)
    for key in ("states", "reference", "features", "applied_S", "times", "decision_times"):
        assert np.array_equal(ep[key], actual[key])
    for field in ("actions", "teacher_S", "behavior_actions", "candidates"):
        bad = deepcopy(ep); bad[field] = np.empty(0)
        with pytest.raises(ValueError, match="forbidden"):
            save_episode(path, bad)
    bad = deepcopy(ep); bad["schema"] = "old-19-feature-schema"
    with pytest.raises(ValueError, match="schema"):
        save_episode(path, bad)
    old = tmp_path/"old.npz"
    atomic_npz(old, metadata_json=np.array('{"schema":"old"}'), features=np.zeros((3, 19)))
    with pytest.raises(ValueError, match="schema"):
        load_episode(old)


@pytest.mark.parametrize("change", ["times", "previous_S", "reference_time", "initial_state"])
def test_time_state_previous_action_alignment_is_strict(change):
    ep = fixture_episode()
    if change == "times": ep["times"][1] = 2
    elif change == "previous_S": ep["features"][1, 13] = 0.
    elif change == "reference_time": ep["reference_times"] = np.array([0, 2, 3])
    else: ep["reference"][0, 0] = 2.
    with pytest.raises(ValueError):
        validate_episode(ep)
