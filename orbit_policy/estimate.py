"""Measured CPU-Fortran extrapolation, distinct from unmeasured CUDA training."""
from pathlib import Path
import math

import numpy as np

from .io import iter_records, read_json, write_json


def horizon_sum(decisions, horizon):
    tail = min(decisions, horizon - 1)
    return (decisions - tail) * horizon + tail * (tail + 1) // 2


def candidate_upper_bound(search):
    return search["coarse_points"] + 3 + search["refine_levels"] * search["refine_points"]


def estimate(config, smoke_results):
    smoke_results = Path(smoke_results).resolve()
    measured = read_json(smoke_results / "config.resolved.json")
    if config["search"].get("propagation", "one_second") != "one_second" or measured["search"].get("propagation", "one_second") != "one_second":
        raise ValueError("legacy per-request estimate does not apply to dense blocks; use the matching-horizon teacher benchmark instead")
    status = read_json(smoke_results / "run_status.json")
    if measured["backend"] != "fortran" or not measured["smoke_test"] or status["status"] != "complete":
        raise ValueError("a completed real-Fortran small experiment is required; mock timings cannot estimate scientific runs")
    manifests = [read_json(path) for path in sorted((smoke_results / "generations").glob("*/*/manifest.json"))]
    calls = sum(row["performance"]["native_calls"] for row in manifests)
    seconds = sum(row["performance"]["request_seconds"] for row in manifests)
    if calls <= 0 or seconds <= 0:
        raise ValueError("measured native requests and timings are required")
    rate = seconds / calls
    candidates, records, horizons = [], 0, []
    raw_bytes = 0
    files = list((smoke_results / "generations").glob("*/*/candidates.jsonl.gz"))
    for path in files:
        for record in iter_records([path]):
            records += 1
            candidates.append(len(record["candidates"]))
            horizons.append(record.get("effective_horizon_sec", config["search"]["horizon_sec"]))
    compressed = sum(path.stat().st_size for path in files)
    ncase = sum(config["random"]["split_counts"])
    ntrain = config["random"]["split_counts"][0]
    duration = config["duration_sec"]
    decisions = duration - config["warmup_sec"]
    horizon = config["search"]["horizon_sec"]
    maximum_candidates = candidate_upper_bound(config["search"])
    per_case_teacher = maximum_candidates * horizon_sum(decisions, horizon) + config["warmup_sec"] + 1
    constant_candidates = candidate_upper_bound(config["constant_search"])
    rounds = config["dagger"]["rounds"]
    phase_calls = dict(reference=ncase*duration, initial_teachers=ncase*per_case_teacher,
        optimal_constant_baseline=ncase*duration*constant_candidates,
        uncorrected_baseline=ncase*duration,
        learned_policy_rollouts=len(config["model"]["kinds"])*ncase*duration*(1+rounds),
        dagger_teachers=rounds*ntrain*(per_case_teacher+decisions))
    # Physical position training is not the former cheap S-label regression.
    epochs = config["model"]["epochs"]
    generations = rounds + 1
    train_rows = sum(ntrain*decisions*(g+1) for g in range(generations))
    validation_rows = generations*config["random"]["split_counts"][1]*decisions
    # Enabled model count, 3 propagations per train row, 1 per validation row.
    phase_calls["position_training_max_epochs"] = len(config["model"]["kinds"])*epochs*(3*train_rows+validation_rows)
    phase_calls["position_stability_extra_upper"] = len(config["model"]["kinds"])*epochs*train_rows*4
    training_calls = phase_calls["position_training_max_epochs"] + phase_calls["position_stability_extra_upper"]
    total = sum(phase_calls.values())
    expected_rows = (ncase + rounds*ntrain) * decisions
    # Candidate logs include full counterfactual states at each horizon. Scale
    # measured bytes by both candidate count and horizon, with a stated margin.
    mean_candidates = float(np.mean(candidates))
    mean_horizon = float(np.mean(horizons))
    scale = maximum_candidates / mean_candidates * horizon / mean_horizon
    candidate_bytes = compressed / max(1, records) * expected_rows * scale
    workers = config["execution"]["case_workers"]
    model_summary = read_json(smoke_results / "training_index.json")
    models = read_json(model_summary["summary_path"])
    training = {name: dict(measured_seconds=row["elapsed_training_sec"], device=row["device"],
                           train_samples=row["train_samples"], epochs_run=row["epochs_run"])
                for name, row in models["policy_result"]["models"].items()}
    result = dict(schema=config["schema"], measured_run=str(smoke_results), production_case_count=ncase,
        duration_TCG_sec=duration, teacher_horizon_sec=horizon,
        teacher_candidate_budget_upper_bound=maximum_candidates,
        measured_native_requests=calls, measured_sum_native_request_seconds=seconds,
        measured_mean_seconds_per_native_request=rate,
        measured_native_execution="one-second native propagation requests; CPU Fortran; includes concurrent workload effects",
        measured_mean_candidates=mean_candidates, measured_mean_effective_horizon_sec=mean_horizon,
        propagation_counts=phase_calls, total_request_upper_bound=total,
        serial_CPU_request_seconds=total*rate, serial_CPU_request_days=total*rate/86400,
        ideal_parallel_budget_days=((total-training_calls)*rate/workers+training_calls*rate/config["position_loss"]["workers"])/86400, requested_case_workers=workers,
        note_parallel="Ideal worker division of the upper request budget, not a bound on actual wall time or measured speedup. Candidate-count overestimate, CPU, memory, initialization and I/O change runtime.",
        candidate_log_storage_estimated_bytes=candidate_bytes,
        candidate_log_storage_safety_2x_bytes=candidate_bytes*2,
        storage_note="Compressed full-candidate logs only. Add arrays/models/temporary albedo tables and data copies when hardlinks are unavailable. Compression and failures may change size.",
        small_run_NN_training=training, CUDA_training_seconds=None,
        position_training_note="includes max epochs and conservative all-row stability probes; case-worker division does not apply to FD workers; measured native startup/data/model time must be added",
        CUDA_note="No CUDA training measurement on this CPU-only host; no GPU training time is inferred from CPU reference timings",
        production_executed=False,
        next_step="Run training-case sensitivity before freezing bounds/horizon; inspect this estimate before --allow-production")
    output = Path(config["output_dir"]) / "runtime_storage_estimate.json"
    write_json(output, result)
    print(f"Upper request budget={total:,}; CPU-serial budget time={result['serial_CPU_request_days']:.2f} days; ideal {workers}-worker budget={result['ideal_parallel_budget_days']:.2f} days", flush=True)
    return result
