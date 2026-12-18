"""Read-only syntax/import/CLI audit. No pipeline stage or native calculation."""
import ast
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
# Read-only loader discovery must happen before process denial.
import torch
import numpy as np


def deny(*a,**k):raise AssertionError("FORBIDDEN native/process/case/stage entry in static audit")
for name in ("run","Popen","call","check_call","check_output"):setattr(subprocess,name,deny)


def audit(event,args):
    if event in ("subprocess.Popen","os.system","os.fork","os.exec"):
        deny()
    if event=="open" and len(args)>2:
        mode=args[1];flags=args[2]
        writing=(isinstance(mode,str) and any(c in mode for c in "wax+")) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing:
            path=Path(args[0]).resolve() if isinstance(args[0],(str,bytes,os.PathLike)) else None
            if path is not None and not path.is_relative_to(root/"_checks"):raise AssertionError("static audit attempted a write: "+str(path))
sys.addaudithook(audit)
parsed=[]
for base in (root/"orbit_policy",root/"history_mlp",root/"scripts",root/"tests/no_search"):
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:continue
        ast.parse(path.read_text(encoding="utf-8-sig"),filename=str(path));parsed.append(str(path.relative_to(root)))
# Cases must not draw even when later modules are imported.
cases=importlib.import_module("orbit_policy.cases")
cases._draw_case=deny;cases.load_or_create_case_store=deny
native=importlib.import_module("orbit_policy.native")
native.open_session=deny;native.NativeSession.__init__=deny
native._ExistingSession.__init__=deny
importlib.import_module("history_mlp.simulator").FortranSimulator.__init__=deny
pipeline=importlib.import_module("orbit_policy.pipeline")
for name in ("plan","collect","train","dagger","evaluate"):setattr(pipeline,name,deny)
importlib.import_module("orbit_policy.ml").train_policies=deny
imported=[]
for path in sorted((root/"orbit_policy").glob("*.py")):
    name="orbit_policy" if path.stem=="__init__" else "orbit_policy."+path.stem
    importlib.import_module(name);imported.append(name)
for path in sorted((root/"scripts").glob("*.py")):
    spec=importlib.util.spec_from_file_location("audit_"+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    imported.append(str(path.relative_to(root)))
from orbit_policy.config import load_config
config=load_config(root/"configs/production_120s_no_search.json")
assert config["random"]["split_counts"]==dict(train=200000,validation=10000,test=10000)
assert config["duration_sec"]==120
from orbit_policy.__main__ import main
main(["inspect","--config",str(root/"configs/production_120s_no_search.json")])
assert not (root/"runs").exists()
report=dict(schema=config["schema"],syntax_files=len(parsed),syntax_paths=parsed,
            imported=imported,configuration_only=True,case_draws=0,native_calls=0,jobs_started=0,
            guarded="subprocess/native/stages fail; writes outside _checks fail",
            real_fortran_checked=False,gpu_training_checked=False,closed_loop_checked=False)
(root/"_checks/static_import_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print("Static/import audit:",len(parsed),"Python files;",len(imported),"imports; no jobs")
