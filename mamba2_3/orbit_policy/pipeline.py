"""Explicit stages for 120-second S=1/self-rollout data and local position loss.

Import is inert. No run-all function, search dependency or teacher-label API.
"""
from pathlib import Path
from . import SCHEMA
from .contracts import ensure_output_path, native_identity as _native_identity
from .io import fingerprint, read_json, sha256, write_json


def root(config):return ensure_output_path(config["output_dir"])


def _source_hashes():
    base=Path(__file__).parent
    return {str(p.relative_to(base)):sha256(p) for p in sorted(base.rglob("*.py"))
            if "__pycache__" not in p.parts}


def _same_config(config):
    path=root(config)/"config.resolved.json"
    if not path.is_file() or read_json(path)!=config:
        raise ValueError("run configuration differs or is unplanned; preserve existing outputs")


def plan(config):
    """Expensive case drawing is explicit and resumable; never called by inspect."""
    from .cases import load_or_create_case_store
    from .features import FEATURE_NAMES, FEATURE_UNITS, HISTORY_STARTUP
    from .preflight import inspect_data
    directory=root(config); saved=directory/"config.resolved.json"
    if saved.exists():_same_config(config)
    elif directory.exists() and any(directory.iterdir()):
        raise FileExistsError("nonempty unrecognized run directory; refusing to overwrite")
    else:write_json(saved,config)
    store=load_or_create_case_store(config,directory/"cases.sqlite3")
    report=inspect_data(config,store,output=directory/"data_coverage.json")
    write_json(directory/"feature_schema.json",dict(schema=SCHEMA,
        feature_names=FEATURE_NAMES,feature_units=FEATURE_UNITS,
        sequence_shape=[60,19],history_startup=HISTORY_STARTUP,
        warmup_sec=0,update_interval_TCG_sec=1,intervals=120,state_points=121,
        action="finite signed absolute S, applied control only; no teacher label",
        target="reference[t+1,:3] m; recompute predicted state with current model S",
        source_sha256=_source_hashes()))
    return {"case_count":store.count,"split_counts":store.counts,"data":report}


def _manifest(config):
    from .cases import CaseStore, validate_case_store
    _same_config(config)
    store=validate_case_store(config,CaseStore(root(config)/"cases.sqlite3"))
    if store.counts!=config["random"]["split_counts"]:
        raise ValueError("incomplete or incompatible case store; resume explicit plan")
    return store


def _ready(config):
    from .preflight import require_ready
    return require_ready(read_json(root(config)/"data_coverage.json"))


def _collect(config,store,catalog,generation=0,policy=None,policy_identity=None):
    from .collection import collect_cases
    from .resources import prepare_resources
    c=prepare_resources(config)
    iterator=store.iter_split("train") if generation else iter(store)
    done=failed=0
    for row in collect_cases(c,iterator,catalog,generation=generation,
                             policy=policy,policy_identity=policy_identity):
        if row["status"]=="complete":done+=1
        else:failed+=1
        if done%100==0 or failed:
            print(f"collection generation={generation}: complete={done}, failed={failed}",flush=True)
    write_json(root(config)/f"collection_{generation:03d}_status.json",
               dict(schema=SCHEMA,generation=generation,complete=done,failed=failed))
    if failed:raise RuntimeError("failed cases retained for resume; no resampling or training")
    expected=store.counts["train"] if generation else store.count
    if done!=expected:raise ValueError("collection count differs from the fixed case store")
    return dict(complete=done,failed=failed,generation=generation)


def collect(config):
    from .storage import EpisodeCatalog
    store=_manifest(config);_ready(config)
    return _collect(config,store,EpisodeCatalog(root(config),create=True))


def _require_collections(store,catalog,generation):
    for split,count in store.counts.items():
        if catalog.count(split=split,generation=0)!=count:
            raise ValueError(f"initial {split} collection incomplete")
    for g in range(1,generation+1):
        if catalog.count(split="train",generation=g)!=store.counts["train"]:
            raise ValueError(f"additional train generation {g} incomplete")
        if any(catalog.count(split=s,generation=g) for s in ("validation","test")):
            raise ValueError("additional generation must be train only")


def _summary(config,generation):
    summary=read_json(root(config)/"models"/f"{generation:03d}"/"training_summary.json")
    if summary.get("schema")!=SCHEMA or summary["config_fingerprint"]!=fingerprint(config):
        raise ValueError("old or incompatible training generation")
    for path,digest in summary["checkpoint_sha256"].items():
        if sha256(ensure_output_path(path))!=digest:raise ValueError("checkpoint/scaler changed")
    return summary


def train(config,generation=0):
    from .config import require_training_choices
    from .ml import train_policies
    from .datasets import dataset_fingerprint
    from .storage import EpisodeCatalog
    from .resources import prepare_resources
    require_training_choices(config)
    if generation<0:raise ValueError("generation must be nonnegative")
    store=_manifest(config);_ready(config);catalog=EpisodeCatalog(root(config))
    _require_collections(store,catalog,generation)
    data_identity=dataset_fingerprint(catalog,config["history_points"],generation)
    directory=root(config)/"models"/f"{generation:03d}"
    if (directory/"training_summary.json").exists():
        summary=_summary(config,generation)
        if summary["dataset_identity"]!=data_identity:raise ValueError("training data changed")
        return summary
    previous=None if generation==0 else _summary(config,generation-1)["policy_result"]
    result=train_policies(catalog,prepare_resources(config),directory,previous=previous,
                          maximum_generation=generation)
    paths=[result["mamba2"],result["scaler_path"],
           result["models"]["mamba2"]["last_checkpoint_path"]]
    summary=dict(schema=SCHEMA,generation=generation,policy_result=result,
        dataset_identity=data_identity,config_fingerprint=fingerprint(config),
        checkpoint_sha256={str(p):sha256(ensure_output_path(p)) for p in paths},source_sha256=_source_hashes())
    write_json(directory/"training_summary.json",summary)
    write_json(root(config)/"training_index.json",dict(generation=generation))
    return summary


def dagger(config,generation=1):
    """One fixed-best self-rollout generation, then position-loss retraining."""
    from .ml import PolicyPredictor
    from .storage import EpisodeCatalog
    if not 1<=generation<=config["dagger"]["rounds"]:
        raise ValueError("generation outside the configured additional rounds")
    store=_manifest(config);_ready(config)
    previous=_summary(config,generation-1);path=previous["policy_result"]["mamba2"]
    predictor=PolicyPredictor(path)
    identity=dict(kind="mamba2",generation=generation-1,checkpoint=str(path),
        sha256=sha256(path),scaler_sha256=sha256(previous["policy_result"]["scaler_path"]))
    catalog=EpisodeCatalog(root(config));_require_collections(store,catalog,generation-1)
    _collect(config,store,catalog,generation,predictor,fingerprint(identity))
    return train(config,generation)


def evaluate(config,generation=None):
    from .evaluate_no_search import evaluate as evaluate_stage
    from .resources import prepare_resources
    from .storage import EpisodeCatalog
    store=_manifest(config);_ready(config)
    if generation is None:generation=read_json(root(config)/"training_index.json")["generation"]
    summary=_summary(config,generation)
    return evaluate_stage(prepare_resources(config),store,EpisodeCatalog(root(config)),summary,generation)
