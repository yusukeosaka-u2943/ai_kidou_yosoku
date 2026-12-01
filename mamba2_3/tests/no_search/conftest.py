"""Safety boundary for explicitly selected, tiny unit tests only."""
import importlib
import pytest
# Torch may perform read-only dynamic-library discovery during its first import.
# Import it before forbidding all later subprocesses; no model/job is created.
import torch


def forbidden(*args,**kwargs):
    raise AssertionError("FORBIDDEN: real native/process/stage entry reached by unit test")


@pytest.fixture(autouse=True)
def guard_real_computation(monkeypatch):
    import subprocess
    for name in ("Popen","run","call","check_call","check_output"):
        monkeypatch.setattr(subprocess,name,forbidden)
    for module,name in (("orbit_policy.native","NativeSession"),
                        ("history_mlp.native_pool","NativeSession"),
                        ("history_mlp.simulator","FortranSimulator")):
        monkeypatch.setattr(getattr(importlib.import_module(module),name),"__init__",forbidden)
    monkeypatch.setattr(importlib.import_module("orbit_policy.native"),"open_session",forbidden)
    monkeypatch.setattr(importlib.import_module("orbit_policy.mock_native").MockSession,"__init__",forbidden)
    monkeypatch.setattr(importlib.import_module("orbit_policy.collection"),"collect_cases",forbidden)
    cases=importlib.import_module("orbit_policy.cases")
    create=cases.load_or_create_case_store
    def tiny_cases_only(config,*args,**kwargs):
        if sum(config["random"]["split_counts"].values())>16:
            raise AssertionError("FORBIDDEN: non-tiny case drawing")
        return create(config,*args,**kwargs)
    monkeypatch.setattr(cases,"load_or_create_case_store",tiny_cases_only)
    pipeline=importlib.import_module("orbit_policy.pipeline")
    for name in ("plan","collect","train","dagger","evaluate"):
        monkeypatch.setattr(pipeline,name,forbidden)
    monkeypatch.setattr(importlib.import_module("orbit_policy.ml"),"train_policies",forbidden)
