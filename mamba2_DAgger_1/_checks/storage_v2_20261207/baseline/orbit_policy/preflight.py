"""Stream coverage decisions for fixed cases using the inherited data audit.

No draw, replacement, physics change, native integration, or model build occurs
here. The inherited reader audits actual read-only resources once; case records
are then checked one at a time and optionally written to a JSONL sidecar.
"""
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import uuid

from . import SCHEMA
from .cases import parse_utc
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


def _days(first, last):
    for index in range((last - first).days + 1):
        yield first + timedelta(days=index)


def _expand_ranges(ranges):
    return {day for first, last in ranges for day in _days(date.fromisoformat(first), date.fromisoformat(last))}


def _ranges(days):
    groups = []
    for day in sorted(set(days)):
        if not groups or (day - groups[-1][-1]).days != 1:
            groups.append([day, day])
        else:
            groups[-1][-1] = day
    return [[first.isoformat(), last.isoformat()] for first, last in groups]


def _coverage_index(config):
    """Reuse the exact source reader without asking it to accumulate cases."""
    from history_mlp import coverage as inherited
    report = inherited.inspect_data(config, {"cases": [],
        "calendar_period_start": config["random"]["period_start"],
        "calendar_period_end": config["random"]["period_end"]})
    intervals = []
    pattern = r"(\d{4} [A-Z]{3} \d{1,2} \d\d:\d\d:\d\d\.\d+)\s+(\d{4} [A-Z]{3} \d{1,2} \d\d:\d\d:\d\d\.\d+)"
    for resource in report["SPICE"]:
        if Path(resource["file"]).suffix == ".bsp":
            for first, last in re.findall(pattern, resource["naif_brief_output"]):
                intervals.append(tuple(datetime.strptime(value, "%Y %b %d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                                       for value in (first, last)))
    data = {"sw": _expand_ranges(report["space_weather"]["usable_daily_ranges"]),
            "eop": _expand_ranges(report["EOP"]["usable_daily_ranges"]), "intervals": intervals}
    # The inherited report gives valid month count but not their identities.
    # Read the same exact monthly validity definition to keep missing months
    # explicit rather than assuming that first/last dates imply full coverage.
    import warnings
    import numpy as np
    from netCDF4 import Dataset, num2date
    months = set()
    with Dataset(report["radiation"]["file"]) as dataset:
        axis = dataset.variables["time"]
        dates = num2date(axis[:], axis.units, calendar=getattr(axis, "calendar", "standard"))
        for index, value in enumerate(dates):
            good = True
            for name in ("toa_sw_all_mon", "toa_lw_all_mon"):
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="WARNING: valid_(min|max) not used.*")
                    values = dataset.variables[name][index]
                if np.ma.getmaskarray(values).any() or not np.isfinite(values).all():
                    good = False
            if good:
                months.add((value.year, value.month))
    data["months"] = months
    report.pop("case_status", None)
    report["coverage_reader"] = {"source": str(Path(inherited.__file__).resolve()),
                                 "sha256": sha256(inherited.__file__),
                                 "reuse": "read-only inherited resource audit; streamed fixed-case checks"}
    return report, data


def _case_status(case, index, missing_resources, error):
    first, last = (parse_utc(case["patch"][key]) for key in ("utc_start", "utc_end"))
    status = {"case_id": case["id"], "split": case["split"], "utc_start": case["patch"]["utc_start"],
              "utc_end": case["patch"]["utc_end"], "crosses_UTC_month": (first.year, first.month) != (last.year, last.month)}
    if missing_resources or error is not None:
        status.update(missing={"resources": missing_resources, "audit": [] if error is None else [error]},
                      executable_with_local_data=False)
        return status
    missing = {"space_weather_dates": [day.isoformat() for day in _days(first.date() - timedelta(days=3), last.date() + timedelta(days=1)) if day not in index["sw"]],
               "EOP_dates": [day.isoformat() for day in _days(first.date() - timedelta(days=1), last.date() + timedelta(days=2)) if day not in index["eop"]],
               "radiation_months": [f"{year:04d}-{month:02d}" for year, month in sorted(
                   {(day.year, day.month) for day in _days(first.date(), last.date())} - index["months"])]}
    kernel_ok = any(start + timedelta(days=1) <= first and last <= end - timedelta(days=1)
                    for start, end in index["intervals"])
    layout_ok = index["layout_ok"]
    status.update(missing=missing, ephemeris_covered=kernel_ok, radiation_layout_compatible=layout_ok,
                  executable_with_local_data=kernel_ok and layout_ok and not any(missing.values()))
    return status


def inspect_data(config, store, output=None):
    """Return a bounded summary; detailed case statuses stream to JSONL."""
    from .contracts import ensure_output_path
    if output is not None:
        output = ensure_output_path(output)
    backend = config.get("backend", "fortran")
    data = Path(config["native"]["data_dir"])
    missing = [name for name in REQUIRED_RESOURCES if not (data / name).is_file()]
    missing.extend(f"native.{key}: {config['native'].get(key)}" for key in ("repo", "template", "executable")
                   if not Path(config["native"].get(key, "__missing__")).exists())
    index, resource_report, error = None, {}, None
    if not missing:
        try:
            resource_report, index = _coverage_index(config)
            index["layout_ok"] = resource_report["radiation"]["layout_matches_inherited_extractor"]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    report = {**resource_report, "schema": SCHEMA, "backend": backend,
              "store_identity": store.identity, "store_complete": store.complete,
              "case_count": 0, "unavailable_case_count": 0, "counts": {},
              "missing_resources": missing, "audit_error": error,
              "scientific_coverage_checked": index is not None,
              "no_epoch_replacement": True, "no_case_resampling": True, "no_force_switch_changes": True,
              "case_status_sample": [], "case_status_sample_limit": 20,
              "radiation_treatment": "inherited start-epoch CERES month is held; UTC month crossings reported"}
    sidecar = Path(output).with_suffix(".cases.jsonl") if output is not None else None
    temporary, stream = None, None
    try:
        if sidecar is not None:
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            temporary = sidecar.with_name(sidecar.name + "." + uuid.uuid4().hex + ".tmp")
            stream = temporary.open("x", encoding="utf-8", newline="\n")
        for case in store:
            status = _case_status(case, index, missing, error)
            report["case_count"] += 1
            report["counts"][case["split"]] = report["counts"].get(case["split"], 0) + 1
            if not status["executable_with_local_data"]:
                report["unavailable_case_count"] += 1
                if len(report["case_status_sample"]) < report["case_status_sample_limit"]:
                    report["case_status_sample"].append(status)
            if stream is not None:
                stream.write(json.dumps(status, sort_keys=True, allow_nan=False) + "\n")
        if stream is not None:
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            stream = None
            os.replace(temporary, sidecar)
        report["all_cases_ready"] = store.complete and report["unavailable_case_count"] == 0 and index is not None
        report["case_status_path"] = None if sidecar is None else str(sidecar.resolve())
        if index is not None:
            first = parse_utc(config["random"]["period_start"]).date()
            last = (parse_utc(config["random"]["period_end"]) - timedelta(microseconds=1)).date()
            report["calendar_audit"] = {
                "requested_UTC_period": [config["random"]["period_start"], config["random"]["period_end"]],
                "space_weather_missing_daily_ranges_with_padding": _ranges(set(_days(first - timedelta(days=3), last + timedelta(days=1))) - index["sw"]),
                "EOP_missing_daily_ranges_with_padding": _ranges(set(_days(first - timedelta(days=1), last + timedelta(days=2))) - index["eop"])}
        if output is not None:
            write_json(output, report)
        return report
    finally:
        if stream is not None:
            stream.close()
        if temporary is not None and temporary.exists():
            temporary.unlink()


def require_ready(report):
    if not report.get("all_cases_ready", False):
        raise RuntimeError(f"fixed case coverage incomplete: {report.get('unavailable_case_count')} unavailable; "
                           "see streamed preflight report; no cases were replaced")
    return report


preflight = inspect_data

