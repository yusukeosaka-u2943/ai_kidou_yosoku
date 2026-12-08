"""Restricted tiny units. Real native/process/stage entry always fails."""
import importlib
import pytest
# Torch uses read-only dynamic-loader discovery at first import. No model/job.
import torch

def forbidden(*args,**kwargs):
    raise AssertionError("FORBIDDEN real process/native/stage entry in unit tests")

@pytest.fixture(autouse=True)
def guard_computation(monkeypatch):
    import subprocess
    for name in ('Popen','run','call','check_call','check_output'):monkeypatch.setattr(subprocess,name,forbidden)
    for module,name in (('orbit_policy.native','NativeSession'),('history_mlp.native_pool','NativeSession'),('history_mlp.simulator','FortranSimulator')):
        monkeypatch.setattr(getattr(importlib.import_module(module),name),'__init__',forbidden)
    monkeypatch.setattr(importlib.import_module('orbit_policy.native'),'open_session',forbidden)
    cases=importlib.import_module('orbit_policy.cases')
    original=cases.load_or_create_case_store
    def only_tiny(config,*args,**kwargs):
        if sum(config['random']['split_counts'].values())>16:raise AssertionError('FORBIDDEN non-tiny case drawing')
        return original(config,*args,**kwargs)
    monkeypatch.setattr(cases,'load_or_create_case_store',only_tiny)
    pipeline=importlib.import_module('orbit_policy.pipeline')
    for name in ('plan','collect','train','dagger','evaluate'):monkeypatch.setattr(pipeline,name,forbidden)
