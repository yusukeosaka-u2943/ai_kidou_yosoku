"""Per-case SI metrics and CSV export; no native calls, plots or search."""
from pathlib import Path
import numpy as np
from . import SCHEMA
from .contracts import ensure_output_path
from .io import write_json
from .metrics import improvements,metric_values,scale_statistics,trajectory_errors

METHODS=("uncorrected_dtm","mamba2")


def missing_score(duration,error="No trajectory supplied"):
    return dict(status="missing",complete=False,n_points=0,expected_points=duration,
        failure=error,sum_squared_3d_m2=0.,sum_squared_xyz_m2=[0.,0.,0.],
        sum_squared_rtn_m2=[0.,0.,0.],rmse_3d_m=None,max_3d_m=None,
        available_prefix_metric_only=True)


def compare_trajectories(config,reference,trajectories,outdir):
    if any(name not in METHODS for name in trajectories):raise ValueError("standard evaluation permits uncorrected DTM/Mamba-2 only")
    outdir=ensure_output_path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    duration=int(config["duration_sec"]);scores={}
    for method,episode in trajectories.items():
        if episode is None:
            scores[method]=missing_score(duration);continue
        if episode.get("schema")!=SCHEMA:raise ValueError("evaluation schema mismatch")
        states=np.asarray(episode["states"],dtype=float);times=np.asarray(episode["times"])
        if not np.array_equal(times,np.arange(len(states))):raise ValueError("evaluation requires contiguous one-second epochs")
        if np.any(times>duration):raise ValueError("trajectory exceeds configured duration")
        ref=np.asarray(reference,dtype=float)[:len(times)]
        score=metric_values(states,ref,times,0)
        complete=bool(episode["complete"]) and len(times)==duration+1
        S=np.asarray(episode["applied_S"],dtype=float)
        if S.shape!=(max(0,len(states)-1),):raise ValueError("S interval alignment mismatch")
        score.update(status="complete" if complete else "failed_or_incomplete",complete=complete,
            expected_points=duration,coverage_fraction=score["n_points"]/duration,
            available_prefix_metric_only=not complete,failures=episode.get("failures",[]),
            performance=episode.get("performance",{}),S=scale_statistics(S),
            comparison_role="uncorrected DTM S=1" if method=="uncorrected_dtm" else "causal closed-loop policy",
            evaluation_kind="closed_loop",duration_sec=duration)
        scores[method]=score
        error=trajectory_errors(states,ref)
        applied=np.r_[S,np.nan]
        values=np.column_stack((times,states,ref,error["position_xyz_m"],error["position_rtn_m"],
                                error["velocity_rtn_mps"],error["position_3d_m"],applied))
        header=("t_TCG_sec,rx_m,ry_m,rz_m,vx_mps,vy_mps,vz_mps,ref_rx_m,ref_ry_m,ref_rz_m,ref_vx_mps,ref_vy_mps,ref_vz_mps,"
                "error_x_m,error_y_m,error_z_m,error_R_m,error_T_m,error_N_m,error_vR_mps,error_vT_mps,error_vN_mps,error_3d_m,S_for_next_interval")
        np.savetxt(outdir/(method+".csv"),values,delimiter=",",header=header,comments="")
    baseline=scores.get("uncorrected_dtm")
    if baseline is not None:
        for score in scores.values():score.update(improvements(baseline,score))
    write_json(outdir/"metrics.json",scores)
    return scores
