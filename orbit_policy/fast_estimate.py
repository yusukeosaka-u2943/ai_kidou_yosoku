"""Project a strict sampled run from same-horizon real TRAIN benchmarks.

This is a scenario based on measured short probes, not a promised wall time.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .estimate import candidate_upper_bound
from .io import read_json, write_json


def project(config, benchmarks):
    horizon = config["search"]["horizon_sec"]
    candidate_rates, single_rates, provenance, builds = [], [], [], set()
    for filename in benchmarks:
        path = Path(filename).resolve()
        report = read_json(path)
        if not report["passed"] or report["backend"] != "real_Fortran":
            raise ValueError("only passed real-Fortran teacher benchmarks are usable")
        builds.add(report["optimized_sha256"])
        for case in report["cases"]:
            if case["case"]["split"] != "train":
                raise ValueError("timing probes must use TRAIN cases")
            for row in case["measurements"]:
                if not row["passed"] or not row["same_selected_S"]:
                    raise ValueError("failed numerical check")
                saved = read_json(path.parent / f"{case['case']['id']}_{row['method']}_{row['repeat']}.json")
                if saved["effective_horizon_sec"] != horizon:
                    raise ValueError("benchmark horizon must match target horizon")
                from .search import continuation_identity
                if saved["continuation_id"] != continuation_identity(config["search"]):
                    raise ValueError("benchmark continuation must match target continuation")
                if row["method"] == "optimized_dense_constant":
                    candidate_rates.append(row["wall_seconds"] / row["candidate_count"])
                elif row["method"] == "optimized_one_second":
                    single_rates.append(row["wall_seconds"] / row["native_requests"])
        provenance.append(str(path))
    if len(builds) != 1 or not candidate_rates or not single_rates:
        raise ValueError("matching optimized builds and both timing methods required")
    # Use the slowest observed TRAIN probe for the stated budget scenario. This
    # does not guarantee unmeasured epochs/geometries are no slower.
    candidate_rate, single_rate = max(candidate_rates), max(single_rates)
    ncase, ntrain = sum(config["random"]["split_counts"]), config["random"]["split_counts"][0]
    duration, warmup, rounds = config["duration_sec"], config["warmup_sec"], config["dagger"]["rounds"]
    decisions = duration-warmup
    budget = candidate_upper_bound(config["search"])
    constant_budget = candidate_upper_bound(config["constant_search"])
    teacher = decisions*budget*candidate_rate+(warmup+1)*single_rate
    phases = dict(reference=ncase*duration*single_rate,
                  initial_teachers=ncase*teacher,
                  optimal_constant_baseline=ncase*duration*constant_budget*single_rate,
                  uncorrected_baseline=ncase*duration*single_rate,
                  learned_policy_rollouts=len(config["model"]["kinds"])*ncase*duration*(1+rounds)*single_rate,
                  dagger_teachers=rounds*ntrain*(teacher+decisions*single_rate))
    total = sum(phases.values())
    workers = config["execution"]["case_workers"]
    return dict(schema=config["schema"], benchmark_paths=provenance,
        optimized_executable_sha256=next(iter(builds)), case_count=ncase,
        duration_TCG_sec=duration, horizon_sec=horizon, candidate_budget_upper=budget,
        timing_case_count=len(candidate_rates),
        sampled_candidate_seconds_measured=candidate_rates,
        one_second_request_seconds_measured=single_rates,
        scenario_uses="maximum observed train probe rates; full horizon cost even at shortened final decisions; upper candidate budget",
        phase_CPU_seconds=phases, CPU_serial_budget_days=total/86400,
        ideal_parallel_budget_days=total/workers/86400, workers=workers,
        production_executed=False,
        excluded="process/data initialization, candidate JSON/gzip/fsync/checkpoint/plot work, NN/CUDA training, CPU contention and nonideal scaling",
        limitations="short probes at the recorded start time only; not a bound on full-run wall time; repeat longer train-only probes before production; candidate storage unchanged")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    raise RuntimeError("This former teacher-only estimator excludes position-gradient training. Use orbit_policy estimate with a matching new real-Fortran smoke run.")
    if args.output.exists():
        raise FileExistsError("use a new estimate file")
    result = project(load_config(args.config), args.benchmarks)
    write_json(args.output, result)
    print(f"Measured-probe scenario: serial {result['CPU_serial_budget_days']:.2f} days; ideal {result['workers']} workers {result['ideal_parallel_budget_days']:.2f} days", flush=True)


if __name__ == "__main__":
    main()
