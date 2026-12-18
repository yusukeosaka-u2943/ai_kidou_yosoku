"""Explicit metadata coverage audit, with bounded per-case memory.

No orbit propagation, case resampling, or missing-data substitution occurs.
The inherited coverage parser is called with ZERO cases, only to inspect its
read-only resources; fixed CaseStore rows are then audited as a stream.
"""
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re

from . import SCHEMA
from .cases import parse_utc, validate_case_store
from .contracts import ensure_output_path
from .io import sha256, write_json

REQUIRED_RESOURCES = (
    "EGM2008_to2190_TideFree_n_le_200.txt", "finals.all.iau2000.txt",
    "fes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txt", "msis21.parm",
    "hwm123114.bin", "dwm07b104i.dat", "gd2qd.dat", "DTM_2020_F107_Kp.dat",
    "SW-All.csv", "extract_sw.py", "extract_albedo.py",
    "CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202602.nc",
    "data/kernels.txt", "data/naif0012.tls", "data/pck00011.tpc", "data/de442.bsp",
    "data/earth_latest_high_prec.bpc", "data/gm_de440.tpc",
)


def _expand_ranges(ranges):
    days = set()
    for first, last in ranges:
        first, last = date.fromisoformat(first), date.fromisoformat(last)
        days.update(first + timedelta(days=i) for i in range((last-first).days + 1))
    return days


def _days(first, last):
    return (first + timedelta(days=i) for i in range((last-first).days + 1))


def _valid_months(path):
    # Needed only if the inherited all-cell audit found an invalid month.
    import warnings
    import numpy as np
    from netCDF4 import Dataset, num2date
    months = set()
    with Dataset(path) as ds:
        t = ds.variables["time"]
        dates = num2date(t[:], t.units, calendar=getattr(t, "calendar", "standard"))
        for i, d in enumerate(dates):
            valid = True
            for variable in ("toa_sw_all_mon", "toa_lw_all_mon"):
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="WARNING: valid_(min|max) not used.*")
                    values = ds.variables[variable][i]
                if np.ma.getmaskarray(values).any() or not np.isfinite(values).all():
                    valid = False
            if valid:
                months.add((d.year, d.month))
    return months


def _coverage_inputs(c):
    from history_mlp import coverage as inherited
    # Resource metadata only: never pass 220000 cases to its list-based code.
    metadata = inherited.inspect_data(c, {
        "cases": [], "calendar_period_start": c["random"]["period_start"],
        "calendar_period_end": c["random"]["period_end"]})
    metadata.pop("case_status", None)
    metadata.pop("all_cases_ready", None)
    sw_days = _expand_ranges(metadata["space_weather"]["usable_daily_ranges"])
    eop_days = _expand_ranges(metadata["EOP"]["usable_daily_ranges"])
    radiation = metadata["radiation"]
    if radiation["valid_month_count"] == radiation["month_count"]:
        first = date.fromisoformat(radiation["first_month"] + "-01")
        last = date.fromisoformat(radiation["last_month"] + "-01")
        months = {(d.year, d.month) for d in _days(first, last)}
    else:
        months = _valid_months(radiation["file"])
    intervals = []
    for kernel in metadata["SPICE"]:
        if Path(kernel["file"]).suffix != ".bsp":
            continue
        pattern = r"(\d{4} [A-Z]{3} \d{1,2} \d\d:\d\d:\d\d\.\d+)\s+(\d{4} [A-Z]{3} \d{1,2} \d\d:\d\d:\d\d\.\d+)"
        for first, last in re.findall(pattern, kernel["naif_brief_output"]):
            intervals.append(tuple(datetime.strptime(v, "%Y %b %d %H:%M:%S.%f").replace(tzinfo=timezone.utc) for v in (first, last)))
    metadata["coverage_reader"] = {"source": str(Path(inherited.__file__).resolve()),
                                    "sha256": sha256(inherited.__file__),
                                    "reuse": "read-only inherited parser, empty case list; streaming case checks"}
    return metadata, sw_days, eop_days, months, intervals


def _case_status(case, sw_days, eop_days, months, intervals, layout_ok):
    start, end = (parse_utc(case["patch"][key]) for key in ("utc_start", "utc_end"))
    required_months = {(d.year, d.month) for d in _days(start.date(), end.date())}
    missing = {
        "space_weather_dates": [d.isoformat() for d in _days(start.date()-timedelta(days=3), end.date()+timedelta(days=1)) if d not in sw_days],
        "EOP_dates": [d.isoformat() for d in _days(start.date()-timedelta(days=1), end.date()+timedelta(days=2)) if d not in eop_days],
        "radiation_months": [f"{y:04d}-{m:02d}" for y, m in sorted(required_months-months)],
    }
    kernel_ok = any(a+timedelta(days=1) <= start and end <= b-timedelta(days=1) for a, b in intervals)
    return {"case_id": case["id"], "split": case["split"], "utc_start": case["patch"]["utc_start"],
            "utc_end": case["patch"]["utc_end"], "missing": missing,
            "crosses_UTC_month": (start.year, start.month) != (end.year, end.month),
            "ephemeris_covered": kernel_ok, "radiation_layout_compatible": layout_ok,
            "executable_with_local_data": kernel_ok and layout_ok and not any(missing.values())}


def inspect_data(c, case_store, output=None):
    validate_case_store(c, case_store)
    report = {"schema": SCHEMA, "backend": c["backend"], "case_store_identity": case_store.identity,
              "case_count": case_store.count, "split_counts": case_store.counts,
              "scientific_coverage_checked": False, "scientific_orbit_validation": False,
              "missing_resources": [], "audit_error": None,
              "no_epoch_replacement": True, "no_case_resampling": True, "no_force_switch_changes": True}
    inputs = None
    if c["backend"] == "fortran":
        data = Path(c["native"]["data_dir"])
        missing = [name for name in REQUIRED_RESOURCES if not (data/name).is_file()]
        missing.extend(f"native.{key}: {c['native'].get(key)}" for key in ("repo", "template", "executable", "brief_executable") if not Path(c["native"][key]).exists())
        report["missing_resources"] = missing
        if not missing:
            try:
                metadata, *inputs = _coverage_inputs(c)
                report.update(metadata)
                report["scientific_coverage_checked"] = True
            except Exception as exc:
                report["audit_error"] = f"{type(exc).__name__}: {exc}"
                inputs = None
    elif not c["smoke_test"]:
        raise ValueError("mock coverage requires an explicit artificial fixture")
    if output is not None:
        output = ensure_output_path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        status_path = output.with_name(output.stem + ".cases.jsonl")
        temporary = status_path.with_suffix(status_path.suffix + ".tmp")
        handle = temporary.open("w", encoding="utf-8", newline="\n")
    else:
        status_path = None
        handle = None
    unavailable = 0
    samples = []
    split_unavailable = {s: 0 for s in ("train", "validation", "test")}
    try:
        for case in case_store:
            if c["backend"] == "mock":
                status = {"case_id": case["id"], "split": case["split"], "missing": {}, "executable_with_local_data": True}
            elif inputs is not None:
                sw_days, eop_days, months, intervals = inputs
                status = _case_status(case, sw_days, eop_days, months, intervals, report["radiation"]["layout_matches_inherited_extractor"])
            else:
                status = {"case_id": case["id"], "split": case["split"], "missing": {"resources": report["missing_resources"], "audit": report["audit_error"]}, "executable_with_local_data": False}
            if not status["executable_with_local_data"]:
                unavailable += 1
                split_unavailable[case["split"]] += 1
                if len(samples) < 20:
                    samples.append(case["id"])
            if handle is not None:
                handle.write(json.dumps(status, ensure_ascii=False, allow_nan=False) + "\n")
    finally:
        if handle is not None:
            handle.close()
    if status_path is not None:
        temporary.replace(status_path)
    report["unavailable_case_count"] = unavailable
    report["unavailable_split_counts"] = split_unavailable
    report["unavailable_case_samples"] = samples
    report["all_cases_ready"] = unavailable == 0
    report["case_status_jsonl"] = str(status_path) if status_path else None
    report["note"] = ("Case statuses stream to JSONL; no full case-status list is retained. Mock success is not scientific validation. "
                      "Radiation resources are still required by inherited initialization despite radiation force being off. "
                      "No dates, physics flags, or random cases are replaced for missing data.")
    if output is not None:
        write_json(output, report)
    return report


def require_ready(report):
    if not report.get("all_cases_ready", False):
        raise RuntimeError(f"fixed data coverage incomplete for {report.get('unavailable_case_count')} cases; examples={report.get('unavailable_case_samples')}; see coverage report; no resampling")
    return report


preflight = inspect_data
