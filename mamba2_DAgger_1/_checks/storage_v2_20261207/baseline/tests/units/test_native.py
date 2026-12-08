"""Tiny isolated transport checks; no process, Fortran or stage may start."""
from collections import deque
import io
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

import history_mlp.native_pool as native_pool
import history_mlp.simulator as transport
import orbit_policy.native as native


def forbidden(*args, **kwargs):
    raise AssertionError("real process/native/session entry is forbidden in unit checks")


@pytest.fixture(autouse=True)
def forbid_real_native(monkeypatch):
    monkeypatch.setattr(transport.subprocess, "Popen", forbidden)
    monkeypatch.setattr(transport.FortranSimulator, "__init__", forbidden)
    monkeypatch.setattr(native.NativeSession, "__init__", forbidden)
    monkeypatch.setattr(native, "open_session", forbidden)
    monkeypatch.setattr(native_pool, "FortranSimulator", forbidden)


class HeldFixture:
    total_seconds = 6000
    supports_sampled = False

    def __init__(self):
        self.calls = []

    def propagate(self, t0, t1, state, S):
        self.calls.append((t0, t1, state.copy(), S))
        state[:] += S
        return state


@pytest.mark.parametrize("S", [-1.0e6, -2.5, 0.0, 4.25, 1.0e6])
def test_interval_holds_signed_absolute_S_for_fifty_steps(S):
    sim = HeldFixture()
    initial = np.arange(6.0)
    result = native.propagate_interval(sim, 5950, 6000, initial, S)
    assert result.shape == (50, 6)
    np.testing.assert_array_equal(initial, np.arange(6.0))
    assert [(row[0], row[1]) for row in sim.calls] == [(t, t + 1) for t in range(5950, 6000)]
    assert [row[3] for row in sim.calls] == [S] * 50
    np.testing.assert_allclose(result[-1], initial + 50 * S)


def test_zero_then_nonzero_and_candidate_state_are_independent():
    sim = HeldFixture()
    initial = np.arange(6.0)
    zero = native.propagate_interval(sim, 20, 22, initial, 0.0)
    positive = native.propagate_interval(sim, 20, 22, initial, 3.0)
    negative = native.propagate_interval(sim, 20, 22, initial, -4.0)
    np.testing.assert_array_equal(zero[-1], initial)
    np.testing.assert_array_equal(positive[-1], initial + 6)
    np.testing.assert_array_equal(negative[-1], initial - 8)
    for row in (sim.calls[0], sim.calls[2], sim.calls[4]):
        assert row[0] == 20
        np.testing.assert_array_equal(row[2], initial)


@pytest.mark.parametrize("t0,t1,S,sampling", [
    (-1, 1, 1, 1), (0, 6001, 1, 1), (2, 1, 1, 1),
    (0.5, 1.5, 1, 1), (0, 1, float("nan"), 1), (0, 1, 1, 2),
])
def test_invalid_interval_never_reaches_transport(t0, t1, S, sampling):
    sim = HeldFixture()
    with pytest.raises(ValueError):
        native.propagate_interval(sim, t0, t1, np.zeros(6), S, sampling)
    assert not sim.calls


def test_terminal_empty_interval_does_not_generate_control_request():
    sim = HeldFixture()
    assert native.propagate_interval(sim, 6000, 6000, np.zeros(6), 2).shape == (0, 6)
    assert not sim.calls


def test_sampled_transport_requires_explicit_session_capability():
    sim = HeldFixture()
    sim.supports_sampled = True
    seen = []
    sim.propagate_sampled = lambda t0, t1, state, S: seen.append((t0, t1, S)) or np.full((t1 - t0, 6), S)
    result = native.propagate_interval(sim, 10, 12, np.zeros(6), -7.0)
    assert seen == [(10, 12, -7.0)]
    assert not sim.calls
    np.testing.assert_array_equal(result, np.full((2, 6), -7.0))
    session = object.__new__(native.NativeSession)
    session.supports_sampled = False
    with pytest.raises(ValueError, match="opt-in"):
        session.propagate_sampled(0, 1, np.zeros(6), 1)


def test_failed_candidate_reopens_from_explicit_state_and_time():
    session = object.__new__(native.NativeSession)
    session.sim = None
    session.total_seconds = 6000
    session.model = "DTM2020"
    session.calls = session.starts = 0
    session.request_seconds = 0.0
    session.last_audit = {}
    seen, closed = [], []

    class TinyTransport:
        def _request(self, t0, t1, state, S):
            seen.append((t0, t1, state.copy(), S))
            if S == -9:
                state[:] = -999
                raise RuntimeError("isolated candidate failure")
            self.last_audit = {"effective_density": S * 1e-12}
            return state + S, 1e-12

        def close(self, error=None):
            closed.append(True)

    def reopen():
        session.starts += 1
        session.sim = TinyTransport()

    session._open = reopen
    initial = np.arange(6.0)
    with pytest.raises(RuntimeError, match="candidate failure"):
        session.request(50, 51, initial, -9)
    assert session.sim is None
    zero, _ = session.request(50, 51, initial, 0)
    positive, _ = session.request(50, 51, initial, 3)
    assert session.starts == 2 and len(closed) == 1
    for t0, t1, state, S in seen:
        assert (t0, t1) == (50, 51)
        np.testing.assert_array_equal(state, initial)
    np.testing.assert_array_equal(zero, initial)
    np.testing.assert_array_equal(positive, initial + 3)
    session.close()


@pytest.mark.parametrize("S", [-3.0, 0.0, 2.0])
def test_low_level_request_serializes_absolute_S_and_full_SI_state(S):
    sim = object.__new__(transport.FortranSimulator)
    sim.total_seconds = 6000
    sim.calls = 0
    sim.process = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
    state = np.array([7e6, 2e3, -1e3, 0, 7500, -1], dtype=float)
    row = np.r_[51, state / 1000, 1e-12, S * 1e-12, S]
    sim._receive = lambda prefix, count: row.copy()
    result, raw = sim._request(50, 51, state, S)
    sent = np.array([float(value) for value in sim.process.stdin.getvalue().split()])
    np.testing.assert_array_equal(sent[:3], [50, 51, S])
    np.testing.assert_array_equal(sent[3:], state / 1000)
    np.testing.assert_allclose(result, state)
    assert raw == 1e-12


def owned_fixture(tmp_path):
    sim = object.__new__(transport.FortranSimulator)
    sim.config, sim.case, sim.model = {}, {"id": "unit"}, "DTM2020"
    sim.process = None
    sim.manifest = {"case_id": "unit"}
    sim._failure = None
    sim._close_complete = False
    sim._tail = deque(maxlen=sim._TAIL_LINES)
    sim._work_root = tmp_path.resolve()
    sim._owner_token = uuid.uuid4().hex
    sim.work = tmp_path / ("owned_" + sim._owner_token)
    sim.work.mkdir()
    sim._owned_path = sim.work.resolve()
    stat = sim.work.stat()
    sim._owned_inode = (stat.st_dev, stat.st_ino)
    sim._owner = {"schema": "orbit-native-owned-work-v1", "token": sim._owner_token,
                  "work": str(sim._owned_path), "root": str(sim._work_root)}
    (sim.work / sim._OWNER_FILE).write_text(json.dumps(sim._owner), encoding="utf-8")
    return sim


def test_owned_cleanup_closes_first_and_preserves_shared_symlink_target(tmp_path, monkeypatch):
    shared = tmp_path / "shared-old.dat"
    shared.write_text("immutable old input", encoding="utf-8")
    events = []
    real_rmtree = transport.shutil.rmtree

    def cleanup(path):
        events.append("cleanup")
        assert events[:2] == ["stdin_closed", "waited"]
        return real_rmtree(path)

    monkeypatch.setattr(transport.shutil, "rmtree", cleanup)
    for unused in range(2):
        sim = owned_fixture(tmp_path)
        (sim.work / "input.dat").symlink_to(shared)
        active = [True]
        sim.process = SimpleNamespace(
            stdin=SimpleNamespace(close=lambda: events.append("stdin_closed")),
            stdout=SimpleNamespace(close=lambda: None),
            poll=lambda: None if active[0] else 0,
            wait=lambda timeout: (events.append("waited"), active.__setitem__(0, False)),
        )
        sim.close()
        sim.close()
        assert not sim.work.exists()
        events.clear()
    assert shared.read_text(encoding="utf-8") == "immutable old input"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["shared-old.dat"]


def test_cleanup_refuses_unowned_marker(tmp_path):
    sim = owned_fixture(tmp_path)
    marker = sim.work / sim._OWNER_FILE
    marker.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="marker mismatch"):
        sim.close()
    assert sim.work.is_dir()
    marker.write_text(json.dumps(sim._owner), encoding="utf-8")
    sim.close()


def test_failure_keeps_only_small_diagnostics_and_removes_work(tmp_path):
    sim = owned_fixture(tmp_path)
    sim._tail.extend(["bounded tail"] * 40)
    (sim.work / "generated.bin").write_bytes(b"x" * 128)
    sim.close(error=RuntimeError("unit-only failure"))
    assert not sim.work.exists()
    record = json.loads(Path(sim.failure_record).read_text(encoding="utf-8"))
    assert record["error"]["type"] == "RuntimeError"
    assert len(record["tail"]) == 20
    assert record["private_work_retained"] is False
    assert Path(sim.failure_record).stat().st_size < 10000


def test_failure_log_write_error_still_removes_owned_work(tmp_path, monkeypatch):
    sim = owned_fixture(tmp_path)
    original_open = Path.open

    def disk_full(path, *args, **kwargs):
        if path.parent.name == "failure":
            raise OSError("isolated simulated full disk")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", disk_full)
    sim.close(error=RuntimeError("unit-only failure"))
    assert not sim.work.exists()
    assert "full disk" in sim.failure_record_error


def test_shared_resource_is_symlink_without_copy_fallback(tmp_path, monkeypatch):
    source = tmp_path / "shared.dat"
    source.write_bytes(b"tiny fixture")
    destination = tmp_path / "linked.dat"
    transport._link_readonly_resource(source, destination)
    assert destination.is_symlink() and destination.resolve() == source.resolve()
    monkeypatch.setattr(Path, "symlink_to", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("no symlink")))
    monkeypatch.setattr(transport.shutil, "copy2", forbidden)
    monkeypatch.setattr(transport.os, "link", forbidden)
    with pytest.raises(OSError, match="no symlink"):
        transport._link_readonly_resource(source, tmp_path / "unavailable.dat")
    assert not (tmp_path / "unavailable.dat").exists()
    assert source.read_bytes() == b"tiny fixture"


def test_resource_hash_reuse_requires_matching_stat(tmp_path, monkeypatch):
    source = tmp_path / "shared.dat"
    source.write_bytes(b"tiny")
    stat = source.stat()
    sim = object.__new__(transport.FortranSimulator)
    sim.config = {"verified_resource_hashes": {
        "shared.dat": {"sha256": "a" * 64, "stat": [stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev]}}}
    monkeypatch.setattr(transport, "sha256", forbidden)
    assert sim._resource_hash(source, "shared.dat") == "a" * 64
    source.write_bytes(b"changed size")
    with pytest.raises(ValueError, match="resource changed"):
        sim._resource_hash(source, "shared.dat")


def test_nrl_model_and_input_patch_preserve_other_physics():
    assert transport.canonical_model("NRLMSIS2.1") == "nrlmsis2.1"
    assert transport.canonical_model("nrlmsis2.1") == "nrlmsis2.1"
    source = "&a\nmojiretsu_air_model='DTM2020:HWM14'\nrtol=1d-12 ! keep\nuse_tides=.true.\n/\n"
    patched = transport.patch_namelist(source, {"mojiretsu_air_model": "nrlmsis2.1:HWM14"})
    assert patched == source.replace("'DTM2020:HWM14'", "'nrlmsis2.1:HWM14'")

