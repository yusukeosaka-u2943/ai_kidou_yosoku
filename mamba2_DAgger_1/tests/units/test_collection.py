"""Tiny isolated functions only: no native/session/stage/job or mock E2E.

Real entries are forbidden by the parent conftest. Only one four-case metadata
fixture is drawn. All persistence is confined to pytest's _checks/tmp basetemp.
"""
from copy import deepcopy
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from orbit_policy import SCHEMA
from orbit_policy import cases, collection, search, teacher
from orbit_policy.io import load_episode, save_episode


def tiny_config():
    return {"schema": SCHEMA, "duration_sec": 100, "warmup_sec": 0,
            "history_points": 60, "update_interval_sec": 50, "initial_scale": 1.0,
            "rho_ref": 1e-12, "native": {}, "collection_resource_identity": "fixture-resources",
            "search": {"candidate_budget": 9, "max_expansions": 2, "initial_step": 1.0,
                       "expansion_factor": 2.0, "scale_tol": 1e-3, "horizon_sec": 50,
                       "sample_interval_sec": 1},
            "random": {"period_start": "2015-03-01T00:00:00Z", "period_end": "2026-03-01T00:00:00Z",
                       "earth_radius_km": 6378.137, "orbit_seed": 11, "epoch_seed": 12, "split_seed": 13,
                       "split_counts": {"train": 2, "validation": 1, "test": 1},
                       "elements": {"a_km": [6778.137, 6978.137], "rishin_e": [0, .015],
                                    "i_rad": [0, np.pi], "LargeOmega_rad": [0, 2*np.pi],
                                    "small_omega_rad": [0, 2*np.pi], "heikin_M0_rad": [0, 2*np.pi]}}}


def case(split="train"):
    return {"id": "fixture_0", "split": split, "split_index":0,"block_id":split+"-00000", "patch": {"utc_start": "2015-04-01T00:00:00Z",
                                                            "utc_end": "2015-04-01T00:01:41Z"}}


def test_four_case_metadata_transaction_resume_and_immutable(tmp_path):
    config = tiny_config()
    path = tmp_path / "cases.sqlite3"
    first = cases.load_or_create_case_store(config, path, batch_size=1, max_new_cases=2)
    prefix = list(first)
    assert first.count == 2 and not first.complete
    saved = cases.CaseStore(path)
    assert list(saved) == prefix
    final = cases.load_or_create_case_store(config, path, batch_size=1)
    assert final.count == 4 and final.complete
    assert final.counts == {"train": 2, "validation": 1, "test": 1}
    assert list(final)[:2] == prefix
    assert list(final.iter_split("train")) == [row for row in final if row["split"] == "train"]
    assert final.get(prefix[0]["id"]) == prefix[0]
    assert final.identity == first.identity
    with sqlite3.connect(path) as db:
        with pytest.raises(sqlite3.DatabaseError, match="immutable"):
            db.execute("UPDATE cases SET split='test'")
    changed = deepcopy(config)
    changed["random"]["epoch_seed"] += 1
    with pytest.raises(ValueError, match="differs"):
        cases.load_or_create_case_store(changed, path)
    assert list(cases.CaseStore(path))[:2] == prefix


@pytest.mark.parametrize("optimum", [-21.0, 21.0])
def test_signed_search_expands_beyond_legacy_bounds(optimum):
    config = {"candidate_budget": 41, "max_expansions": 8, "scale_tol": 1e-3}
    chosen, payload, record = search.scalar_search(lambda value: ((value-optimum)**2, value, {}), config)
    assert abs(chosen - optimum) < .03
    assert payload == chosen
    assert record["identifiable"] and record["valid"]
    assert record["search_extent"][0] <= -32 and record["search_extent"][1] >= 32
    assert record["attempts"] <= 41 and record["optimality"].startswith("numerical best")
    assert all(item["left_evaluated"] and item["right_evaluated"] for item in record["expansions"])


def test_search_flat_and_failed_do_not_fabricate_labels():
    config = {"candidate_budget": 7, "max_expansions": 1}
    label, _, flat = search.scalar_search(lambda value: (10., None, {}), config)
    assert np.isnan(label) and not flat["valid"] and flat["status"] == "unidentifiable"
    def fail(value):
        raise RuntimeError("fixture candidate fails")
    label, _, failure = search.scalar_search(fail, config)
    assert np.isnan(label) and failure["status"] == "failed" and failure["failures"] == failure["attempts"]
    with pytest.raises(ValueError, match="bounds"):
        search.scalar_search(lambda value: (0., None, {}), {**config, "bounds": [-2, 3]})


def test_expansion_limit_is_explicit_finite_budget_best():
    label, _, record = search.scalar_search(lambda value: ((value-1000.)**2, None, {}),
                                             {"candidate_budget": 9, "max_expansions": 2})
    assert record["status"] == "budget_limited" and record["stop_reason"] == "expansion_limit"
    assert label == 2.0 and record["selected_at_search_edge"] and record["valid"]


def test_teacher_uses_all_fifty_positions_and_restores_branch_audit(monkeypatch):
    import orbit_policy.native as native
    sim = SimpleNamespace(total_seconds=100, last_audit={"fixture": "original"},
                          last_feature_audit={"fixture": "observation"})
    start = np.asarray([7000000., 0, 0, 0, 7500, 0])
    calls = []
    def propagate(sim, t0, t1, state, scale, sample_interval_sec=1):
        calls.append((t0, t1, state.copy(), scale))
        sim.last_audit = {"fixture": "candidate"}
        out = np.repeat(state[None], 50, axis=0)
        out[:, 0] += np.arange(1, 51) * scale
        state[0] = -999  # A malicious branch cannot mutate the original input.
        return out
    monkeypatch.setattr(native, "propagate_interval", propagate)
    refs = np.repeat(start[None], 101, axis=0)
    refs[:, 0] += np.arange(101) * 2.0
    chosen, _, record = search.teacher_step(sim, 0, start, 1., lambda t: refs[int(t)],
                          {"candidate_budget": 5, "max_expansions": 1, "initial_step": 2., "horizon_sec": 50})
    one = next(row for row in record["candidates"] if row["S"] == 1.)
    assert one["objective"] == pytest.approx(np.mean(np.arange(1, 51)**2))
    assert one["objective"] != 2500.
    assert all(np.array_equal(row[2], start) and row[:2] == (0, 50) for row in calls)
    assert start[0] == 7000000. and sim.last_audit == {"fixture": "original"}
    assert sim.last_feature_audit == {"fixture": "observation"}
    assert chosen == 2.0


def fake_collection(monkeypatch):
    import orbit_policy.native as native
    sim = SimpleNamespace(initial_state=np.asarray([7000000., 0, 0, 0, 7500., 0]), total_seconds=100,
                          last_feature_audit={}, manifests=[], calls=0,request_seconds=0.)
    calls = []
    def propagate(sim, t0, t1, state, scale, sample_interval_sec=1):
        calls.append((t0, t1, state.copy(), scale))
        sim.calls+=t1-t0;sim.request_seconds+=(t1-t0)*.001
        out = np.repeat(state[None], t1-t0, axis=0)
        out[:, 0] += np.arange(1, t1-t0+1) * scale
        return out
    def feature(sim, state, reference, previous, t, rho_ref):
        sim.last_feature_audit = {"t_TCG": t, "fixture": True}
        row = np.zeros(19)
        row[0], row[13] = state[0], previous
        return row
    monkeypatch.setattr(native, "propagate_interval", propagate)
    monkeypatch.setattr(collection, "observe_features", feature)
    reference = np.repeat(sim.initial_state[None], 101, axis=0)
    return sim, reference, calls


def teacher_stub(seen):
    def label(config, case, sim, t, state, previous, reference_at, *, history=None):
        seen.append((t, state.copy(), history.copy()))
        return {"teacher_S": -7., "teacher_valid": True, "teacher_identifiable": True,
                "record": {"status": "budget_limited", "valid": True, "identifiable": True,
                           "t_TCG": t, "failures": 0, "stop_reason": "candidate_budget", "candidates": []}}
    return label


def test_two_interval_s1_prefix_save_resume_keeps_teacher_separate(monkeypatch, tmp_path):
    sim, reference, calls = fake_collection(monkeypatch)
    seen = []
    monkeypatch.setattr(teacher, "label_interval", teacher_stub(seen))
    first = collection.generate_episode(tiny_config(), case(), reference, sim, stop_after_sec=50)
    saved = tmp_path / "checkpoint.npz"
    from orbit_policy.artifacts import ArtifactStore
    from orbit_policy.reference_store import ReferenceStore
    store=ArtifactStore(tmp_path,create=True)
    descriptor=ReferenceStore(store).put(case(),reference,provenance=dict(duration_sec=100,resource_identity='fixture-resources',model='nrlmsis2.1'))
    save_episode(saved,first,store=store,reference_descriptor=descriptor)
    resumed = collection.generate_episode(tiny_config(), case(), reference, sim, resume=load_episode(saved))
    assert resumed["complete"] and resumed["states"].shape == (101, 6)
    assert resumed["features"].shape == (3, 19) and len(resumed["feature_audits"]) == 3
    assert resumed["decision_times"].tolist() == [0, 50]
    assert resumed["feature_times"].tolist() == [0, 50, 100]
    assert resumed["applied_S"].tolist() == [1., 1.] and resumed["teacher_S"].tolist() == [-7., -7.]
    assert [entry[0] for entry in seen] == [0, 50]
    assert seen[1][1][0] == 7000050. and resumed["states"][-1, 0] == 7000100.
    assert len(calls) == 2 and all(entry[3] == 1. for entry in calls)
    assert first["performance"]["native_calls"]==50 and resumed["performance"]["native_calls"]==100
    assert resumed["performance"]["request_seconds"]==pytest.approx(.1)
    assert resumed["performance"]["wall_seconds"]>=first["performance"]["wall_seconds"]
    assert resumed["history_valid_points"].tolist() == [1, 2, 3]
    assert "actions" not in resumed and "behavior_actions" not in resumed


@pytest.mark.parametrize("split", ["validation", "test"])
def test_two_interval_nontrain_save_resume_calls_no_teacher(monkeypatch, tmp_path, split):
    sim, reference, calls = fake_collection(monkeypatch)
    def forbidden(*args, **kwargs):
        raise AssertionError("teacher must never be called on validation/test")
    monkeypatch.setattr(teacher, "label_interval", forbidden)
    config = tiny_config()
    del config["search"]  # Nontrain code must not even require teacher settings.
    first = collection.generate_episode(config, case(split), reference, sim, stop_after_sec=50,
                                         record_callback=forbidden)
    path = tmp_path / (split + ".npz")
    from orbit_policy.artifacts import ArtifactStore
    from orbit_policy.reference_store import ReferenceStore
    store=ArtifactStore(tmp_path,create=True)
    descriptor=ReferenceStore(store).put(case(split),reference,provenance=dict(duration_sec=100,resource_identity='fixture-resources',model='nrlmsis2.1'))
    save_episode(path,first,store=store,reference_descriptor=descriptor)
    result = collection.generate_episode(config, case(split), reference, sim, resume=load_episode(path),
                                          record_callback=forbidden)
    assert result["complete"] and len(calls) == 2
    assert not any(key.startswith("teacher_") for key in result)
    assert result["applied_S"].tolist() == [1., 1.]
    completed=tmp_path/(split+"_complete.npz")
    save_episode(completed,result,store=store,reference_descriptor=descriptor)
    assert not any(key.startswith("teacher_") for key in load_episode(completed))


def test_two_interval_fixed_policy_train_uses_actual_history(monkeypatch):
    sim, reference, calls = fake_collection(monkeypatch)
    seen, history = [], []
    monkeypatch.setattr(teacher, "label_interval", teacher_stub(seen))
    def policy(rows):
        history.append(rows.copy())
        return [-3., 4.][len(history)-1]
    result = collection.generate_episode(tiny_config(), case(), reference, sim, generation=1,
                                          policy=policy, policy_identity="fixed-best-fixture")
    assert result["applied_S"].tolist() == [-3., 4.]
    assert result["teacher_S"].tolist() == [-7., -7.]
    assert history[0].shape == (60, 19) and history[1][-1, 13] == -3.
    assert seen[1][1][0] == 6999850. and result["states"][-1, 0] == 7000050.
    assert result["policy_identity"] == "fixed-best-fixture" and len(calls) == 2


def test_preflight_streams_missing_resources_without_redraw(tmp_path):
    from orbit_policy.preflight import inspect_data
    class Store:
        identity, complete = "fixed-fixture-store", True
        def __iter__(self):
            for index in range(4):
                value = case("train" if index < 2 else ("validation" if index == 2 else "test"))
                value["id"] = f"fixture_{index}"
                yield value
    config = tiny_config()
    config["native"] = {"data_dir": str(tmp_path / "absent"), "repo": str(tmp_path / "absent")}
    report = inspect_data(config, Store(), tmp_path / "preflight.json")
    assert not report["all_cases_ready"] and report["case_count"] == 4
    assert report["unavailable_case_count"] == 4 and report["no_case_resampling"]
    assert len((tmp_path / "preflight.cases.jsonl").read_text().splitlines()) == 4


@pytest.fixture
def helper_guards(monkeypatch):
    """The follow-up helper units cannot enter any collection/native flow."""
    def forbidden(*args, **kwargs):
        raise AssertionError("FORBIDDEN collection/native flow in helper unit")
    for name in ("collect_case", "collect_cases", "_collect_locked_case", "generate_reference", "generate_episode"):
        monkeypatch.setattr(collection, name, forbidden)
    return forbidden


def test_helper_incomplete_catalog_progress_is_never_loaded(monkeypatch, helper_guards):
    monkeypatch.setattr(collection, "load_episode", helper_guards)
    monkeypatch.setattr(collection, "sha256", helper_guards)
    for status in ("pending", "running", "failed"):
        progress = {"status": status, "case_id": "fixture", "t_TCG": 50}
        assert collection._load_catalog_episode(progress) is None
        with pytest.raises(ValueError, match="completed catalog"):
            collection._load_catalog_episode(progress, require_complete=True)
    assert collection._load_catalog_episode(None) is None


def test_helper_catalog_hash_is_checked_before_deserialization(monkeypatch, tmp_path, helper_guards):
    path = tmp_path / "authenticated-cache.npz"
    path.write_bytes(b"tiny inert cache bytes; no episode flow")
    episode = {"complete": True, "case_id": "fixture", "split": "train", "generation": 0,
               "identity": "fixed-plan", "native_identity": "fixed-resources"}
    record = {**episode, "status": "complete", "path": str(path), "sha256": collection.sha256(path)}
    events = []
    real_hash = collection.sha256
    def hash_file(value):
        events.append("hash")
        return real_hash(value)
    def load(value):
        events.append("load")
        return episode.copy()
    monkeypatch.setattr(collection, "sha256", hash_file)
    monkeypatch.setattr(collection, "load_episode", load)
    assert collection._load_catalog_episode(record, run_root=tmp_path) == episode
    assert events == ["hash", "load"]
    path.write_bytes(b"changed bytes")
    events.clear()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        collection._load_catalog_episode(record, run_root=tmp_path)
    assert events == ["hash"]
    with pytest.raises(ValueError, match="explicit SHA-256"):
        collection._load_catalog_episode({**record, "sha256": None}, run_root=tmp_path)


def test_helper_catalog_metadata_must_match_completed_episode(monkeypatch, tmp_path, helper_guards):
    path = tmp_path / "wrong-case-cache.npz"
    path.write_bytes(b"inert fixture")
    record = {"status": "complete", "path": str(path), "sha256": collection.sha256(path),
              "case_id": "expected", "split": "train", "generation": 0,
              "identity": "plan", "native_identity": "resources"}
    monkeypatch.setattr(collection, "load_episode", lambda path: {**record, "complete": False})
    with pytest.raises(ValueError, match="incomplete episode"):
        collection._load_catalog_episode(record, run_root=tmp_path)
    monkeypatch.setattr(collection, "load_episode", lambda path: {**record, "complete": True, "case_id": "another"})
    with pytest.raises(ValueError, match="metadata mismatch: case_id"):
        collection._load_catalog_episode(record, run_root=tmp_path)


def test_helper_native_runtime_caches_and_training_choices_do_not_change_identity(helper_guards):
    config = tiny_config()
    config["native"] = {"sampled_propagation": False, "required_force_flags": {"drag": True}}
    reference = np.zeros((101, 6))
    baseline, common = collection._identity(config, case(), reference, 0, None)
    changed = deepcopy(config)
    changed["native"].update(verified_resource_hashes={"same.dat": {"sha256": "same", "stat": [1, 999, 4, 7]}},
                              resource_cache={"mtime": 555}, _session={"pid": 789}, cache_epoch=123)
    changed.update(loss={"mode": "A", "huber_delta": 2.}, model={"learning_rate": .123},
                   config_path="another-config.json")
    assert collection._identity(changed, case(), reference, 0, None)[0] == baseline
    assert common["native_identity"] == config["collection_resource_identity"]
    changed["native"]["required_force_flags"]["drag"] = False
    assert collection._identity(changed, case(), reference, 0, None)[0] != baseline


def test_helper_reference_receipt_rejects_changed_bytes_before_numpy_load(monkeypatch, tmp_path, helper_guards):
    path = tmp_path / "reference.npz"
    plan = {"fixture": "no propagation, one inert initial state"}
    payload = {"schema": SCHEMA, "case_id": "fixture", "signature": "fixture-signature",
               "t_TCG": 0, "complete": False, "reference": np.zeros((1, 6))}
    collection._save_reference(path, payload, plan)
    loaded = collection._load_reference(path, plan)
    assert np.array_equal(loaded["reference"], payload["reference"])
    assert loaded["complete"] is False
    with path.open("ab") as handle:
        handle.write(b"tampered trailing bytes")
    monkeypatch.setattr(collection.np, "load", helper_guards)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        collection._load_reference(path, plan)


def test_helper_orphan_episode_cache_requires_matching_integrity_receipt(monkeypatch, tmp_path, helper_guards):
    path = tmp_path / "orphan-episode.npz"
    path.write_bytes(b"inert cache fixture; never generated a trajectory")
    monkeypatch.setattr(collection, "load_episode", helper_guards)
    with pytest.raises(FileNotFoundError):
        collection._load_episode_cache(path)
    collection._write_receipt(path, identity="fixed", complete=True)
    episode = {"identity": "fixed", "complete": True}
    monkeypatch.setattr(collection, "load_episode", lambda path: episode.copy())
    assert collection._load_episode_cache(path) == episode
    monkeypatch.setattr(collection, "load_episode", lambda path: {"identity": "changed", "complete": True})
    with pytest.raises(ValueError, match="receipt metadata mismatch"):
        collection._load_episode_cache(path)


def test_helper_case_lock_keeps_existing_lock_and_releases_only_owner(tmp_path, helper_guards):
    directory = tmp_path / "locked-case"
    lock = directory / ".collection.lock"
    with collection._case_write_lock(directory, "fixture", 0):
        original = lock.read_bytes()
        with pytest.raises(collection.CaseLockedError, match="existing lock retained"):
            with collection._case_write_lock(directory, "fixture", 0):
                pytest.fail("a second owner entered")
        assert lock.read_bytes() == original
    assert not lock.exists()
    lock.write_text("pre-existing lock requires review", encoding="utf-8")
    with pytest.raises(collection.CaseLockedError, match="existing lock retained"):
        with collection._case_write_lock(directory, "fixture", 0):
            pytest.fail("an existing lock was cleared")
    assert lock.read_text(encoding="utf-8") == "pre-existing lock requires review"


def test_helper_case_lock_changed_owner_does_not_hide_original_error(tmp_path, helper_guards):
    directory = tmp_path / "changed-owner"
    lock = directory / ".collection.lock"
    with pytest.raises(ValueError, match="original checkpoint error") as raised:
        with collection._case_write_lock(directory, "fixture", 0):
            lock.write_text(json.dumps({"token": "another-owner"}), encoding="utf-8")
            raise ValueError("original checkpoint error")
    assert lock.exists()
    assert json.loads(lock.read_text())["token"] == "another-owner"
    assert any("lock release failed" in note for note in raised.value.__notes__)


def test_helper_target_guard_precedes_any_case_directory_creation(tmp_path, helper_guards):
    from orbit_policy.contracts import PROJECT_ROOT
    outside = PROJECT_ROOT.parent / ("do-not-create-" + tmp_path.name)
    with pytest.raises(ValueError, match="inside the new project"):
        collection._case_directory(outside, case(), 0)
    with pytest.raises(ValueError, match="unsafe case path"):
        collection._case_directory(tmp_path, {**case(), "id": "../escape"}, 0)
    assert not (tmp_path / "collections").exists()


def test_helper_failure_reporting_preserves_original_without_checkpoint_reload(monkeypatch, helper_guards):
    calls = []
    def fail_report(*args, **kwargs):
        calls.append((args, kwargs))
        raise RuntimeError("catalog unavailable")
    catalog = SimpleNamespace(set_progress=fail_report)
    original = ValueError("corrupt checkpoint remains original")
    monkeypatch.setattr(collection, "load_episode", helper_guards)
    monkeypatch.setattr(collection.np, "load", helper_guards)
    collection._record_failure(catalog, case(), 0, 50, original)
    assert calls[0][0][3:5] == ("failed", 50)
    assert "ValueError: corrupt checkpoint remains original" == calls[0][1]["error"]
    assert str(original) == "corrupt checkpoint remains original"
    assert any("catalog unavailable" in note for note in original.__notes__)


def test_helper_existing_dangling_symlink_lock_is_not_followed(tmp_path, helper_guards):
    directory = tmp_path / "symlink-lock"
    directory.mkdir()
    target = directory / "must-not-create"
    lock = directory / ".collection.lock"
    lock.symlink_to(target)
    with pytest.raises(collection.CaseLockedError, match="existing lock retained"):
        with collection._case_write_lock(directory, "fixture", 0):
            pytest.fail("an existing symlink lock was followed")
    assert lock.is_symlink() and not target.exists()
