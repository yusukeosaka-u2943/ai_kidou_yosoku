"""Audit actual local data, including all required columns and daily padding.

No missing period is replaced by climatology, a different epoch or new samples.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import subprocess
import os
import warnings
import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date
from .cases import parse_utc
from .simulator import sha256

SW_COLUMNS = ["F10.7_OBS_CENTER81", "F10.7_OBS", "AP_AVG", "KP_SUM", "F10.7_OBS_LAST81"] + [f"{p}{i}" for p in ("AP", "KP") for i in range(1, 9)]


def _ranges(days):
    days = sorted(set(days))
    groups = []
    for day in days:
        if not groups or (day-groups[-1][-1]).days != 1:
            groups.append([day])
        else:
            groups[-1].append(day)
    return [[g[0].isoformat(), g[-1].isoformat()] for g in groups]


def inspect_data(c, manifest):
    data = Path(c["native"]["data_dir"])
    df = pd.read_csv(data / "SW-All.csv")
    sw_good = np.isfinite(df[SW_COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy()).all(1)
    duplicate = df.DATE.duplicated(keep=False).to_numpy()
    sw_days = set(pd.to_datetime(df.loc[sw_good & ~duplicate, "DATE"]).dt.date)
    sw = {"file": str(data/"SW-All.csv"), "sha256": sha256(data/"SW-All.csv"),
          "raw_range": [df.DATE.min(), df.DATE.max()], "usable_daily_ranges": _ranges(sw_days),
          "required_columns": SW_COLUMNS, "padding_days": [-3, 1],
          "invalid_or_duplicate_rows": int((~sw_good | duplicate).sum())}
    eop_days = set()
    all_eop = []
    # The same preferred Bulletin B/fallback A fixed columns as eopdataclass.f90.
    fields = [(154,165,58,68), (134,144,18,27), (144,154,37,46),
              (79,86,79,86), (165,175,97,106), (175,185,116,125)]
    for line in (data/"finals.all.iau2000.txt").read_text().splitlines():
        try:
            mjd = float(line[7:15])
            day = (datetime(1858,11,17)+timedelta(days=mjd)).date()
            all_eop.append(day)
            values = [float(line[a:b] if line[a:b].strip() else line[x:y]) for a,b,x,y in fields]
            if np.isfinite(values).all():
                eop_days.add(day)
        except ValueError:
            continue
    eop = {"file": str(data/"finals.all.iau2000.txt"), "sha256": sha256(data/"finals.all.iau2000.txt"),
           "raw_range": [min(all_eop).isoformat(), max(all_eop).isoformat()],
           "usable_daily_ranges": _ranges(eop_days), "padding_days": [-1, 2],
           "requires": ["xp", "yp", "DUT1", "LOD", "dX", "dY"]}
    nc_path = data/"CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202602.nc"
    months = set()
    with Dataset(nc_path) as ds:
        t = ds.variables["time"]
        dates = num2date(t[:], t.units, calendar=getattr(t,"calendar","standard"))
        layout_ok = all((d.year,d.month) == (2000+(i+2)//12,(i+2)%12+1) for i,d in enumerate(dates))
        for i, d in enumerate(dates):
            # Every cell is used by the inherited radiation integration.
            valid = True
            for var in ("toa_sw_all_mon", "toa_lw_all_mon"):
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="WARNING: valid_(min|max) not used.*")
                    a = ds.variables[var][i]
                if np.ma.getmaskarray(a).any() or not np.isfinite(a).all():
                    valid = False
            if valid:
                months.add((d.year, d.month))
        radiation = {"file": str(nc_path), "sha256": sha256(nc_path),
                     "first_month": f"{dates[0].year:04d}-{dates[0].month:02d}",
                     "last_month": f"{dates[-1].year:04d}-{dates[-1].month:02d}",
                     "valid_month_count": len(months), "month_count": len(dates),
                     "layout_matches_inherited_extractor":layout_ok}
    # Use the installed NAIF primary tool, so coverage is obtained from the
    # actual kernel, rather than a guessed filename date.
    repo = Path(c["native"]["repo"])
    brief = Path(c["native"]["brief_executable"]) if c["native"].get("brief_executable") else repo/(
        "J2000_SunMoon/toolkit/exe/brief.exe" if os.name=="nt" else "J2000_SunMoon/toolkit/exe/brief")
    if not brief.is_file():
        raise FileNotFoundError(f"NAIF brief missing: {brief}; build the Linux bridge or set native.brief_executable")
    kernels = list((data/"data").glob("*.bsp"))+list((data/"data").glob("*.bpc"))
    spice = []
    intervals = []
    for kernel in kernels:
        result = subprocess.run([str(brief), "-n", str(kernel)], capture_output=True, text=True, check=True)
        rows = re.findall(r"(\d{4} [A-Z]{3} \d{1,2} \d\d:\d\d:\d\d\.\d+)\s+(\d{4} [A-Z]{3} \d{1,2} \d\d:\d\d:\d\d\.\d+)", result.stdout)
        for a,b in rows:
            if kernel.suffix == ".bsp":
                intervals.append((datetime.strptime(a, "%Y %b %d %H:%M:%S.%f").replace(tzinfo=timezone.utc),
                                  datetime.strptime(b, "%Y %b %d %H:%M:%S.%f").replace(tzinfo=timezone.utc)))
        spice.append({"file": str(kernel), "sha256": sha256(kernel), "naif_brief_output": result.stdout,
                      "role": "planetary positions (required)" if kernel.suffix==".bsp" else "loaded by original meta-kernel; Earth rotation uses SOFA/EOP, no binary-PCK orientation query"})
    leap = (data/"data/naif0012.tls").read_text()
    leap_last = re.findall(r"@([0-9]{4}-[A-Z]{3}-[0-9]+)", leap)[-1]
    statuses = []
    for case in manifest["cases"]:
        start, end = [parse_utc(case["patch"][key]) for key in ("utc_start", "utc_end")]
        required_sw = pd.date_range(start.date()-timedelta(days=3), end.date()+timedelta(days=1)).date
        required_eop = pd.date_range(start.date()-timedelta(days=1), end.date()+timedelta(days=2)).date
        required_months = {(d.year, d.month) for d in pd.date_range(start.date(), end.date())}
        missing = {"space_weather_dates": [d.isoformat() for d in required_sw if d not in sw_days],
                   "EOP_dates": [d.isoformat() for d in required_eop if d not in eop_days],
                   "radiation_months": [f"{y:04d}-{m:02d}" for y,m in sorted(required_months-months)]}
        # ET and UTC differ by minutes, so require an extra day at both kernel
        # boundaries. All requested years are far inside DE442 in this installation.
        kernel_ok = any(a+timedelta(days=1) <= start and end <= b-timedelta(days=1) for a,b in intervals)
        statuses.append({"case_id": case["id"], "split": case["split"], "missing": missing,
                         "ephemeris_covered": kernel_ok,
                         "radiation_layout_compatible":layout_ok,
                         "executable_with_local_data": kernel_ok and layout_ok and not any(missing.values())})
    return {"schema": c["schema"], "requested_period": [manifest.get("calendar_period_start"), manifest.get("calendar_period_end")],
            "space_weather": sw, "EOP": eop, "radiation": radiation, "SPICE": spice,
            "leap_seconds": {"last_entry": leap_last, "file": str(data/"data/naif0012.tls"),
                             "note": "inherited SOFA and NAIF tables; future leap announcements are not inferred"},
            "case_status": statuses, "all_cases_ready": all(s["executable_with_local_data"] for s in statuses),
            "note": "No period shortening, epoch substitution, radiation disabling or case resampling. EOP requires all six finite fields, not merely a dated row."}
