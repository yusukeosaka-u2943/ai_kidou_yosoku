"""Restricted fixture checks: four artificial conditions, never orbit/E2E jobs."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3

import pytest

from orbit_policy import cases
from orbit_policy.config import DEFAULTS, load_config
from orbit_policy.preflight import inspect_data

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def forbid_native_and_processes(monkeypatch):
    import subprocess
    import orbit_policy.native as native
    def forbidden(*args, **kwargs):
        raise AssertionError("real native/process entry forbidden in this unit test")
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(native, "open_session", forbidden)
    monkeypatch.setattr(native.NativeSession, "__init__", forbidden)


def fixture_config(tmp_path):
    c = load_config(ROOT/"configs/mock_unit.json")
    c["output_dir"] = str(tmp_path/"fixture_output")
    return c


def test_production_config_is_pure_and_explicit(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("config loading must never draw cases")
    monkeypatch.setattr(cases.np.random, "default_rng", forbidden)
    c = load_config(ROOT/"configs/production_120s_no_search.json")
    assert c["duration_sec"] == 120
    assert c["random"]["split_counts"] == {"train": 200000, "validation": 10000, "test": 10000}
    assert sum(c["random"]["split_counts"].values()) == 220000
    assert c["history_points"] == 60 and c["warmup_sec"] == 0
    assert c["history_startup"] == "repeat_initial_v1"
    assert c["model"]["kinds"] == ["mamba2"]
    assert c["position_loss"]["finite_difference_h"] == 3
    assert c["position_loss"]["position_huber_delta_m"] == 1
    assert not any(key in c for key in ("search", "constant_search", "sensitivity"))
    assert Path(c["output_dir"]).is_relative_to(ROOT)
    assert Path(c["native"]["data_dir"]) == ROOT.parent/"mamba2_2/runtime_data"


def test_retired_schema_and_search_settings_are_rejected(tmp_path):
    p = tmp_path/"retired.json"
    p.write_text(json.dumps({"search": {"bounds": [-2, 3]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="retired"):
        load_config(p)
    p.write_text(json.dumps({"schema": "orbit-policy-position-fd-history60x19-v3"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_config(p)


def test_four_case_store_resume_immutability_and_seed_identity(tmp_path, monkeypatch):
    c = fixture_config(tmp_path)
    path = tmp_path/"cases.sqlite3"
    draw = cases._draw_case
    def fail_after_first_commit(config, index, *args):
        if index == 2:
            raise RuntimeError("intentional interrupted artificial fixture")
        return draw(config, index, *args)
    with monkeypatch.context() as patch:
        patch.setattr(cases, "_draw_case", fail_after_first_commit)
        with pytest.raises(RuntimeError, match="intentional"):
            cases.load_or_create_case_store(c, path)
    partial = cases.CaseStore(path)
    assert partial.count == 2 and not partial.complete
    changed = deepcopy(c)
    changed["random"]["orbit_seed"] += 1
    with pytest.raises(ValueError, match="different seed"):
        cases.load_or_create_case_store(changed, path)
    resumed = cases.load_or_create_case_store(c, path)
    fresh = cases.load_or_create_case_store(c, tmp_path/"same_seed.sqlite3")
    assert resumed.complete and resumed.count == 4
    assert resumed.counts == {"train": 2, "validation": 1, "test": 1}
    assert list(resumed) == list(fresh) and resumed.identity == fresh.identity
    assert len(list(resumed.iter_split("train"))) == 2
    first = next(iter(resumed))
    assert resumed.get(first["id"]) == first
    for case in resumed:
        start, end = (cases.parse_utc(case["patch"][k]) for k in ("utc_start", "utc_end"))
        assert (end-start).total_seconds() == c["duration_sec"] + 1
        assert cases.parse_utc(c["random"]["period_start"]) <= start < end < cases.parse_utc(c["random"]["period_end"])
    with sqlite3.connect(path) as con:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            con.execute("DELETE FROM cases WHERE draw_index=0")
    before = path.read_bytes()
    assert cases.load_or_create_case_store(c, path).identity == resumed.identity
    assert path.read_bytes() == before


def test_mock_preflight_streams_without_resource_or_orbit_access(tmp_path, monkeypatch):
    import orbit_policy.preflight as preflight
    c = fixture_config(tmp_path)
    store = cases.load_or_create_case_store(c, tmp_path/"cases.sqlite3")
    def forbidden(*args, **kwargs):
        raise AssertionError("real resource audit is forbidden in mock unit fixture")
    monkeypatch.setattr(preflight, "_coverage_inputs", forbidden)
    report = inspect_data(c, store, output=tmp_path/"coverage.json")
    assert report["case_count"] == 4 and report["unavailable_case_count"] == 0
    assert report["all_cases_ready"] and not report["scientific_coverage_checked"]
    assert "case_status" not in report
    assert len(Path(report["case_status_jsonl"]).read_text(encoding="utf-8").splitlines()) == 4
