"""Read-only numerical verification of saved no-search data, with an optional report.

No native call, teacher labels, candidate files, NN inference or job dispatch.
"""
import argparse
from pathlib import Path
import numpy as np
from . import SCHEMA
from .contracts import ensure_output_path
from .evaluation import METHODS
from .io import fingerprint,load_episode,read_json,sha256,write_json
from .metrics import metric_values


def verify_episode(path,duration_sec=None):
    episode=load_episode(path)
    if duration_sec is not None:
        if episode.get("duration_sec")!=duration_sec:raise ValueError("saved duration differs from this experiment")
        if episode["complete"] and len(episode["times"])!=duration_sec+1:raise ValueError("wrong full interval count")
    if episode["collection_kind"]=="initial_S1":
        if episode["generation"]!=0 or episode.get("model_identity") is not None or not np.all(episode["applied_S"]==1.):
            raise ValueError("initial collection is S=1 behavior without a model/teacher label")
    if episode["generation"]>0 and episode["collection_kind"]=="initial_S1":raise ValueError("initial collection cannot be an additional generation")
    return dict(case_id=episode["case_id"],split=episode["split"],generation=episode["generation"],
        collection_kind=episode["collection_kind"],complete=episode["complete"],
        intervals=len(episode["applied_S"]),state_points=len(episode["states"]),sha256=sha256(path))


def verify_metric_csv(path,score,duration_sec):
    values=np.loadtxt(path,delimiter=",",skiprows=1,ndmin=2)
    if values.shape[1]!=24:raise ValueError("wrong evaluation CSV shape")
    times=values[:,0]
    if not np.array_equal(times,np.arange(len(values))):raise ValueError("CSV epochs misaligned")
    if times[-1]>duration_sec:raise ValueError("CSV duration exceeds experiment")
    actual=metric_values(values[:,1:7],values[:,7:13],times,0)
    for key in ("rmse_3d_m","max_3d_m",*["rmse_"+axis+"_m" for axis in "RTN"]):
        if actual[key] is None or score.get(key) is None:
            if actual[key]!=score.get(key):raise ValueError("metric absence mismatch")
        elif not np.isclose(actual[key],score[key],rtol=1e-10,atol=1e-12):raise ValueError("CSV metric mismatch: "+key)
    if score["complete"] and len(values)!=duration_sec+1:raise ValueError("complete score has partial CSV")
    if len(values)>1 and not np.isfinite(values[:-1,23]).all():raise ValueError("nonfinite interval S")
    if not np.isnan(values[-1,23]):raise ValueError("last state must not imply an unexecuted S interval")
    return actual


def verify(directory):
    from .cases import CaseStore
    from .storage import EpisodeCatalog
    from .evaluate_no_search import saved_case_result
    directory=ensure_output_path(directory)
    config=read_json(directory/"config.resolved.json")
    if config.get("schema")!=SCHEMA:raise ValueError("old run schema is not accepted")
    if ensure_output_path(config["output_dir"])!=directory:raise ValueError("run output path mismatch")
    cases=CaseStore(directory/"cases.sqlite3");catalog=EpisodeCatalog(directory)
    episode_count=trajectory_count=0
    for record in catalog.iter_refs(maximum_generation=2**31-1):
        path=ensure_output_path(record["path"])
        if sha256(path)!=record["sha256"]:raise ValueError("episode checksum mismatch")
        result=verify_episode(path,config["duration_sec"])
        episode=load_episode(path);case=cases.get(record["case_id"])
        if episode["case"]!=case:raise ValueError("saved case differs from fixed case store")
        if result["generation"] and result["split"]!="train":raise ValueError("additional collection includes a non-train case")
        if result["generation"]!=record["generation"] or result["split"]!=record["split"]:raise ValueError("catalog split/generation mismatch")
        if record["rows"]!=result["state_points"] or record["intervals"]!=result["intervals"]:raise ValueError("catalog interval count mismatch")
        episode_count+=1
    for path in (directory/"models").glob("*/training_summary.json"):
        summary=read_json(path)
        if summary.get("schema")!=SCHEMA:raise ValueError("old model summary schema")
        if "history_mlp" in summary.get("policy_result",{}):raise ValueError("unexpected MLP model in Mamba-only run")
        for checkpoint,digest in summary["checkpoint_sha256"].items():
            if sha256(ensure_output_path(checkpoint))!=digest:raise ValueError("model/scaler checksum changed")
    for path in (directory/"evaluation").glob("*/*/case_result.json"):
        result=saved_case_result(path)
        if result.get("duration_sec")!=config["duration_sec"] or result.get("evaluation_kind")!="closed_loop":
            raise ValueError("mixed evaluation duration/kind")
        metrics=read_json(path.parent/"metrics.json")
        if set(metrics)!=set(METHODS):raise ValueError("unexpected evaluation method")
        if metrics!=result["scores"]:raise ValueError("saved score mismatch")
        for method,score in metrics.items():
            csv=path.parent/(method+".csv")
            if score["n_points"] or score["complete"]:
                verify_metric_csv(csv,score,config["duration_sec"]);trajectory_count+=1
        rollout=path.parent/"mamba2.npz"
        if rollout.exists():verify_episode(rollout,config["duration_sec"])
    report=dict(schema=SCHEMA,verified=True,episode_count=episode_count,
        evaluated_trajectory_count=trajectory_count,case_store_count=cases.count,
        split_counts=cases.counts,initial_complete_counts={split:catalog.count(split=split,generation=0) for split in cases.counts},
        checks="new schema; epoch/state/actual-S alignment; no labels/candidates; file hashes; SI 3D/RTN CSV metrics",
        native_recalculation=False,gpu_training_checked=False,closed_loop_accuracy_validated=False)
    write_json(directory/"saved_results_verification.json",report)
    print(report);return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args(argv)
    verify(args.directory)

if __name__=="__main__":main()
