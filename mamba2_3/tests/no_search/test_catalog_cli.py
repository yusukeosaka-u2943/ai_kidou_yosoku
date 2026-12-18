"""Small persistence/CLI contracts, never a stage or end-to-end test."""
import sqlite3
from pathlib import Path
import pytest
from orbit_policy import SCHEMA
from orbit_policy.contracts import PROJECT_ROOT, REFERENCE_ROOT, ensure_output_path
from orbit_policy.storage import EpisodeCatalog
from orbit_policy.io import sha256


def test_catalog_no_labels_resume_and_split_guard(tmp_path):
    catalog=EpisodeCatalog(tmp_path,create=True)
    path=tmp_path/"tiny.bin";path.write_bytes(b"not an episode, catalog metadata fixture only")
    record=dict(case_id="tiny",split="train",generation=0,path=str(path),
        sha256=sha256(path),rows=3,intervals=2,identity="fixture",native_identity="mock",collection_kind="initial_S1")
    catalog.register(record);catalog.register(record)
    reopened=EpisodeCatalog(tmp_path)
    assert reopened.count()==1 and reopened.lookup("tiny")["path"]==str(path)
    assert reopened.data_identity()==catalog.data_identity()
    assert not list(tmp_path.glob("*candidate*"))
    with pytest.raises(ValueError,match="split"):
        reopened.set_progress("tiny","validation",0,"running",0)
    reopened.set_progress("other","train",1,"failed",1,error="forced tiny failure")
    assert reopened.lookup("other",1)["t_TCG"]==1
    reopened.set_progress("other","train",1,"running",1)
    with pytest.raises(ValueError):reopened.set_progress("v","validation",1,"running",0)


def test_old_catalog_schema_and_source_output_rejected(tmp_path):
    catalog=EpisodeCatalog(tmp_path,create=True)
    with sqlite3.connect(catalog.path) as db:db.execute("UPDATE meta SET value='old' WHERE key='schema'")
    with pytest.raises(ValueError,match="schema"):EpisodeCatalog(tmp_path)
    with pytest.raises(ValueError):ensure_output_path(REFERENCE_ROOT/"runs"/"forbidden")


def test_inspect_and_unconfirmed_entry_do_not_start_stages(monkeypatch,capsys):
    import orbit_policy.cases as cases
    from orbit_policy.__main__ import main
    def fail(*a,**k):raise AssertionError("case drawing reached")
    monkeypatch.setattr(cases,"_draw_case",fail)
    config=PROJECT_ROOT/"configs"/"production_120s_no_search.json"
    main(["inspect","--config",str(config)])
    output=capsys.readouterr().out
    assert '220000' in output and '120' in output and 'mamba2' in output
    with pytest.raises(SystemExit) as exc:main(["plan","--config",str(config)])
    assert exc.value.code==2
    assert not (PROJECT_ROOT/"runs").exists()


def test_resource_cache_checks_readonly_identity(tmp_path):
    from history_mlp.simulator import resource_sha256
    file=tmp_path/"read.txt";file.write_text("tiny")
    stat=file.stat();config={"verified_resource_hashes":{"read.txt":{"sha256":sha256(file),
        "stat":[stat.st_size,stat.st_mtime_ns,stat.st_ino,stat.st_dev]}}}
    assert resource_sha256(config,tmp_path,"read.txt")==sha256(file)
    file.write_text("changed tiny")
    with pytest.raises(ValueError,match="changed"):resource_sha256(config,tmp_path,"read.txt")


def test_preserved_weather_definition_time_and_periodicity():
    import numpy as np
    from orbit_policy.space_weather import local_mean_solar_time, validate_observation
    assert local_mean_solar_time(0.,-15.)==23.
    assert local_mean_solar_time(86400.,0.)==0.
    row=np.array([10.,1e-12,1.,100.,2.,3.,3600.,0.,0.,86400.,0.,10800.,10/86400.,10/10800.])
    obs=validate_observation(row,10.)
    assert obs["atmosphere"]==[1.,100.,2.,3.]
    assert obs["audit"]["information_regime"]=="historical_reanalysis"
    with pytest.raises(ValueError,match="wrong time"):validate_observation(row,11.)
    row[13]=.5
    with pytest.raises(ValueError,match="fraction"):validate_observation(row,10.)


def test_completed_summary_verifies_last_as_well_as_best(tmp_path):
    from orbit_policy.io import fingerprint,write_json
    from orbit_policy.pipeline import _summary
    config={"output_dir":str(tmp_path)}
    paths=[tmp_path/name for name in ("best.mock","last.mock","scaler.mock")]
    for p in paths:p.write_bytes(b"tiny checkpoint checksum fixture")
    write_json(tmp_path/"models/000/training_summary.json",dict(schema=SCHEMA,
        config_fingerprint=fingerprint(config),checkpoint_sha256={str(p):sha256(p) for p in paths}))
    assert _summary(config,0)["schema"]==SCHEMA
    paths[1].write_bytes(b"changed last snapshot")
    with pytest.raises(ValueError,match="checkpoint"):_summary(config,0)
