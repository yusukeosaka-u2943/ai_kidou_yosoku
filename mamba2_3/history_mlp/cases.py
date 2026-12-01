"""Independent uniform random elements and epochs; random case-level split."""
from datetime import datetime, timedelta, timezone
import numpy as np
from .io import fingerprint


def utc_string(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S:") + f"{t.microsecond*1000:09d}"


def parse_utc(s):
    return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc, microsecond=int(s[20:29])//1000)


def sample_cases(c):
    r = c["random"]
    now = datetime.fromisoformat(r["reference_now"]) if r["reference_now"] else datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("reference_now requires a timezone")
    now = now.astimezone(timezone.utc)
    try:
        first = now.replace(year=now.year-r["years"])
    except ValueError:
        first = now.replace(year=now.year-r["years"], day=28)
    # A TCG second is used by the integrator. UTC envelope is conservative:
    # reserve duration+1 UTC seconds and let SOFA determine the exact TCG length.
    latest = now-timedelta(seconds=c["duration_sec"]+1)
    orng, erng = np.random.default_rng(r["orbit_seed"]), np.random.default_rng(r["epoch_seed"])
    n = sum(r["split_counts"])
    split_labels = np.repeat(["train", "validation", "test"], r["split_counts"])
    split_labels = np.random.default_rng(r["split_seed"]).permutation(split_labels)
    cases, seen = [], set()
    for i in range(n):
        # Draws are never selected according to error, date coverage or label.
        elements = {key: float(orng.uniform(*bounds)) for key, bounds in r["elements"].items()}
        start = first+timedelta(microseconds=int(erng.integers(0, int((latest-first).total_seconds()*1e6)+1)))
        end = start+timedelta(seconds=c["duration_sec"]+1)
        patch = {**elements, "utc_start": utc_string(start), "utc_end": utc_string(end)}
        signature = fingerprint(patch)
        if signature in seen:
            raise ValueError("duplicate random case; change seeds explicitly")
        seen.add(signature)
        cases.append({"id": f"case_{i:02d}", "split": str(split_labels[i]), "patch": patch,
                      "condition_fingerprint": signature, "draw_index": i,
                      "orbit_seed": r["orbit_seed"], "epoch_seed": r["epoch_seed"], "split_seed": r["split_seed"]})
    return {"sampled_at_utc": now.isoformat(), "calendar_period_start": first.isoformat(),
            "calendar_period_end": now.isoformat(), "latest_start_utc": latest.isoformat(),
            "sampling": "independent uniform in each element and UTC microseconds; no stratification, filtering or date replacement",
            "cases": cases}


def smoke_cases(c):
    if not c.get("smoke_test"):
        raise ValueError("fixed smoke cases are forbidden in production")
    return {"purpose": "explicit short real-Fortran integration test; not the 20-case experiment",
            "cases": [{"id": f"smoke_{split}", "split": split,
                       "patch": {"heikin_M0_rad": phase,
                                 "utc_start": "2024-08-10T12:00:00:000000000",
                                 "utc_end": "2024-08-10T12:02:00:000000000"}}
                      for split, phase in zip(("train", "validation", "test"), (.5, 1.5, 2.5))]}


def validate_manifest(c, manifest):
    cases = manifest["cases"]
    expected = dict(zip(("train","validation","test"),c["random"]["split_counts"]))
    actual = {s:sum(x["split"]==s for x in cases) for s in expected}
    if len(cases) != sum(expected.values()) or actual != expected:
        raise ValueError("case-level split counts do not match the configuration")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("duplicate case id")
    for case in cases:
        cid = case["id"]
        if not isinstance(cid,str) or not cid or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in cid):
            raise ValueError("case id must contain only letters, digits, underscore or hyphen")
    signatures = [fingerprint(case["patch"]) for case in cases]
    if len(set(signatures)) != len(cases):
        raise ValueError("duplicate physical conditions in case manifest")
    if not c.get("smoke_test"):
        lo,hi = [datetime.fromisoformat(manifest[k]) for k in ("calendar_period_start","calendar_period_end")]
        for case in cases:
            start,end = [parse_utc(case["patch"][key]) for key in ("utc_start","utc_end")]
            if not lo <= start < end <= hi or (end-start).total_seconds() < c["duration_sec"]:
                raise ValueError("saved case does not fit the saved calendar sampling period")
    return manifest
