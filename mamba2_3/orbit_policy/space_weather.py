"""Definition/audit boundary for existing Fortran SW-All.csv lookup.

Adopted candidate: DTM F10.7_OBS at t-86400 TCG seconds, interpolated between
the bounding UTC-day knots; ap interpolated between the current/next 3h knots;
Ap=AP_AVG of the current UTC day, held constant. Historical reanalysis only.
"""
import math
import numpy as np

POLICY = "dtm_observed_interp_ap_interp_daily_Ap"


def local_mean_solar_time(ut1_seconds, east_longitude_deg):
    if not math.isfinite(ut1_seconds) or not math.isfinite(east_longitude_deg):
        raise ValueError("nonfinite local-time input")
    return (ut1_seconds / 3600. + east_longitude_deg / 15.) % 24.


def validate_observation(row, t):
    values = np.asarray(row, dtype=np.float64)
    if values.shape != (14,) or not np.isfinite(values).all():
        raise ValueError("missing/nonfinite weather or old native feature protocol")
    now,rho,lmst,f107,ap,Ap,ut1,lon,d0,d1,s0,s1,fd,fs = values
    if now != t or rho <= 0 or f107 <= 0 or min(ap,Ap) < 0:
        raise ValueError("feature observation at wrong time or invalid weather")
    if not (d0 <= t < d1 and s0 <= t < s1 and 0 <= fd < 1 and 0 <= fs < 1):
        raise ValueError("weather day/slot association mismatch")
    if not (math.isclose(fd,(t-d0)/(d1-d0),rel_tol=0,abs_tol=1e-12)
            and math.isclose(fs,(t-s0)/(s1-s0),rel_tol=0,abs_tol=1e-12)):
        raise ValueError("weather interpolation fraction mismatch")
    expected = local_mean_solar_time(ut1,lon)
    if not 0 <= lmst < 24 or abs(math.remainder(lmst-expected,24)) > 1e-10:
        raise ValueError("native local-time definition mismatch")
    return dict(t=float(t),raw_density=float(rho),atmosphere=[float(v) for v in (lmst,f107,ap,Ap)],
                audit=dict(policy=POLICY,ut1_seconds=float(ut1),east_longitude_deg=float(lon),
                           UTC_day_knots_TCG=[float(d0),float(d1)],
                           UTC_3h_knots_TCG=[float(s0),float(s1)],
                           day_fraction=float(fd),slot_fraction=float(fs),
                           information_regime="historical_reanalysis"))
