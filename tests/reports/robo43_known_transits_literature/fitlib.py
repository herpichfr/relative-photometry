"""Helpers: load LC, reproduce the production trapezoid fit, quadratic-LD transit model (Mandel & Agol 2002 by numerical integration)."""
import pickle, math, numpy as np
from datetime import date
import importlib; A = importlib.import_module("relphot.db.analyze")
D = "/ssdsto1/data/mnt/wasp_lit/"

def load(name):
    d = pickle.load(open(D + f"{name}_data.pkl", "rb"))
    return d

def nightdata(d, night_id, night_date):
    return A._NightData(night_id=night_id, night_date=night_date, bjd=np.asarray(d["bjd"], float),
                        flux=np.asarray(d["flux"], float), flux_err=np.asarray(d["err"], float), telescope="ROBO43")

def prod_fit(bjd, flux, err, det_tc, det_depth, det_dur_h, night_id=0, force_complete=False):
    nd = A._NightData(night_id=night_id, night_date=date(2025, 9, 9), bjd=np.asarray(bjd, float),
                      flux=np.asarray(flux, float), flux_err=np.asarray(err, float), telescope="ROBO43")
    det = A._TransitDet(det_id=0, night_id=night_id, tc=det_tc, depth=det_depth, duration_h=det_dur_h)
    if force_complete:
        orig = A._incompleteness
        A._incompleteness = lambda t_night, tc, t14, det: (False, None, float(t14), True)
        try:
            return A._fit_transit_shape(nd, det, None, None)
        finally:
            A._incompleteness = orig
    return A._fit_transit_shape(nd, det, None, None)

# ---- quadratic LD transit model: flux = 1 - (blocked light)/(total light), numerical radial integration ----
_xg, _wg = np.polynomial.legendre.leggauss(400)

def _blocked(z, p, u1, u2):
    """Fractional flux blocked by an opaque disk radius p (stellar radii) at centre separation z."""
    z = np.atleast_1d(np.asarray(z, float))
    out = np.zeros_like(z)
    norm = math.pi * (1 - u1 / 3 - u2 / 6)
    for i, zi in enumerate(z):
        if zi >= 1 + p:
            continue
        lo, hi = max(0.0, zi - p), min(1.0, zi + p)
        if hi <= lo:
            continue
        # integrate in r over [lo,hi]; sqrt-singular endpoints -> substitute r = mid + half*sin(th)
        th = 0.5 * math.pi * _xg
        w = 0.5 * math.pi * _wg
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        r = mid + half * np.sin(th)
        jac = half * np.cos(th)
        if zi <= p:     # planet covers the star centre: annuli with r<=p-z are fully covered
            full = max(0.0, p - zi)
        else:
            full = 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            ca = (r * r + zi * zi - p * p) / (2 * r * max(zi, 1e-12))
        ca = np.clip(ca, -1, 1)
        alpha = np.where(r <= full, math.pi, np.arccos(ca))
        mu = np.sqrt(np.clip(1 - r * r, 0, 1))
        I = 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2
        val = np.sum(w * jac * I * 2 * r * alpha)
        if full > 0:   # fully covered inner disc r<full, handled separately (the substitution range starts at lo=0 anyway)
            pass
        out[i] = val / norm
    return out

def transit_flux(t, tc, P, p, aR, b, u1, u2, texp=0.0, nsub=1):
    """Quadratic-LD transit light curve, circular orbit; optional exposure-time integration (nsub sub-samples)."""
    t = np.asarray(t, float)
    if texp > 0 and nsub > 1:
        off = (np.arange(nsub) + 0.5) / nsub - 0.5
        tt = (t[:, None] + off[None, :] * texp / 86400.0).ravel()
    else:
        tt = t
    ph = 2 * math.pi * (tt - tc) / P
    ph = (ph + math.pi) % (2 * math.pi) - math.pi
    z = aR * np.sqrt(np.sin(ph) ** 2 + (b / aR) ** 2 * np.cos(ph) ** 2) if False else \
        np.sqrt((aR * np.sin(ph)) ** 2 + (b * np.cos(ph)) ** 2)
    z = np.where(np.abs(ph) < math.pi / 2, z, 10.0)
    f = 1 - _blocked(z, p, u1, u2)
    if texp > 0 and nsub > 1:
        f = f.reshape(len(t), nsub).mean(axis=1)
    return f

def contacts(P, p, aR, b):
    """T14, T23 (days) for a circular orbit; T23 = nan if grazing."""
    inc = math.acos(b / aR)
    s14 = (1 + p) ** 2 - b * b
    t14 = P / math.pi * math.asin(math.sqrt(s14) / (aR * math.sin(inc))) if s14 > 0 else float("nan")
    s23 = (1 - p) ** 2 - b * b
    t23 = P / math.pi * math.asin(math.sqrt(s23) / (aR * math.sin(inc))) if s23 > 0 else float("nan")
    return t14, t23
