"""Coast geometry and empirical-envelope calculations."""
from __future__ import annotations
from typing import Any
import numpy as np
NORMALS = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
EDGE_NORMALS = dict(zip(('+x','-x','+y','-y'),NORMALS))
CHECKS = ('along','+x','-x','+y','-y')
FORMS = ('L', 'C')

def coast_states(P: np.ndarray, V: np.ndarray, v_end: np.ndarray | None = None) -> dict[str, Any]:
    """Geometry of one coast at every recorded state, with no speed or edge-approach mask.

    P: (n, 2) positions from release to the endpoint (last row = endpoint); V: (n, 2) velocities
    at those rows. If `v_end` is given it replaces the endpoint row's velocity (the coast-margin
    check passes the recorded terminal velocity; the legacy check keeps the caller's row).
    Returns speed, `rem` (remaining path length along the motion) and, per counter edge, `vn`
    (velocity toward the edge) and `adv` (maximum future advance toward it, overshoot included).
    """
    P, V = np.asarray(P, dtype=float), np.array(V, dtype=float)
    if v_end is not None:
        V[-1] = np.asarray(v_end, dtype=float)
    speed = np.linalg.norm(V, axis=1)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    rem = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    edges = {}
    for name, n in EDGE_NORMALS.items():
        proj = P @ n
        edges[name] = {"vn": V @ n, "adv": np.maximum.accumulate(proj[::-1])[::-1] - proj}
    return {"speed": speed, "rem": rem, "edges": edges}


def underprediction(cs: dict[str, Any], mu_ref: float, g: float) -> tuple[np.ndarray, np.ndarray]:
    """(under, w), each (n, 5) in `CHECKS` order, for the states of `contact_diagnostic.coast_states`.

    Along the motion: w = ||v||, under = remaining path - ||v||^2 / (2 mu_ref g).
    Toward an edge:   w = a = max(v_n, 0), under = max future advance - ||v|| a / (2 mu_ref g).
    """
    speed = cs["speed"]
    under, w = [cs["rem"] - speed**2 / (2.0 * mu_ref * g)], [speed]
    for name in EDGE_NORMALS:
        a = np.maximum(cs["edges"][name]["vn"], 0.0)
        under.append(cs["edges"][name]["adv"] - speed * a / (2.0 * mu_ref * g))
        w.append(a)
    return np.stack(under, axis=1), np.stack(w, axis=1)


def make_source(sid: str, t: np.ndarray, P: np.ndarray, V: np.ndarray, mu_ref: float, g: float) -> dict[str, Any]:
    """One coast (release to rest endpoint) as fit / check input. The last row is the endpoint."""
    cs = coast_states(P, V)
    under, w = underprediction(cs, mu_ref, g)
    return {"id": sid, "t": np.asarray(t, dtype=float), "under": under, "w": w, "speed": cs["speed"],
            "mu_ref": float(mu_ref), "terminal_speed": float(cs["speed"][-1])}


def _stack(sources: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    under = np.concatenate([s["under"] for s in sources])
    w = np.concatenate([s["w"] for s in sources])
    src = np.concatenate([np.full(len(s["under"]), i) for i, s in enumerate(sources)])
    row = np.concatenate([np.arange(len(s["under"])) for s in sources])
    return under, w, src, row


def _state(sources: list[dict[str, Any]], src: np.ndarray, row: np.ndarray, under: np.ndarray, w: np.ndarray,
           flat: int) -> dict[str, Any]:
    i, j = divmod(int(flat), len(CHECKS))
    s = sources[int(src[i])]
    return {"source": s["id"], "check": CHECKS[j], "row": int(row[i]), "t": float(s["t"][int(row[i])]),
            "w": float(w[i, j]), "under": float(under[i, j])}


def fit_envelope(sources: list[dict[str, Any]], mcfg: dict[str, Any]) -> dict[str, Any]:
    """Fit eps, tau_h (form L) and c (form C) on every state of `sources`; all values >= 0.

    eps   = max(worst under among states with w < slow_speed, eps_allowance)
    tau_h = max(0, max over w > 0 of (under - eps) / w)
    c     = max(0, max under)
    States with w = 0 are in the slow set, so the floor covers them directly. Non-finite input
    raises ValueError (a fit on incomplete evidence is never produced).
    """
    under, w, src, row = _stack(sources)
    if under.size == 0 or not (np.all(np.isfinite(under)) and np.all(np.isfinite(w))):
        raise ValueError("fit data is empty or non-finite")
    allowance = float(mcfg["eps_allowance"])
    slow = w < float(mcfg["slow_speed"])
    set_by: dict[str, Any] = {}
    eps_data = None
    if slow.any():
        flat = int(np.argmax(np.where(slow, under, -np.inf)))
        set_by["eps_data"] = _state(sources, src, row, under, w, flat)
        eps_data = set_by["eps_data"]["under"]
    eps = allowance if eps_data is None else max(eps_data, allowance)
    tau_h = 0.0
    pos = w > 0
    if pos.any():
        slope = np.where(pos, (under - eps) / np.where(pos, w, 1.0), -np.inf)
        flat = int(np.argmax(slope))
        set_by["tau_h"] = _state(sources, src, row, under, w, flat)
        tau_h = max(0.0, float(slope.ravel()[flat]))
    flat = int(np.argmax(under))
    set_by["c"] = _state(sources, src, row, under, w, flat)
    c = max(0.0, set_by["c"]["under"])
    return {"eps": float(eps), "eps_data": eps_data, "eps_set_by": "allowance" if eps == allowance else "data",
            "tau_h": tau_h, "c": c, "set_by": set_by}


def margin_terms(form: str, fit: dict[str, Any], k: float) -> tuple[float, float]:
    """(M_fixed, extra lag) of a form: L -> (k eps, k tau_h); C -> (k c, 0); "none" -> (0, 0)."""
    if form == "L":
        return k * float(fit["eps"]), k * float(fit["tau_h"])
    if form == "C":
        return k * float(fit["c"]), 0.0
    if form == "none":
        return 0.0, 0.0
    raise ValueError(f"unknown form {form!r}")


def applied_margin(w: np.ndarray, form: str, fit: dict[str, Any], k: float) -> np.ndarray:
    """Applied margin M(w) = M_fixed + extra lag * w at each state."""
    m_fixed, tau_extra = margin_terms(form, fit, k)
    return m_fixed + tau_extra * np.asarray(w, dtype=float)


def strict_check(under: np.ndarray, w: np.ndarray, form: str, fit: dict[str, Any], k: float) -> dict[str, Any]:
    """Strict envelope check at every given state: no tolerance, no mask.

    A violation is under > applied margin. Ratio = under / applied; at zero applied margin the
    ratio is 0 for under <= 0 and a violation (inf) for under > 0. An entry is usable only if
    under, w and the applied margin are all finite (a NaN or infinite fitted term never reads as
    "within the envelope"). `conclusive` is False if any entry is not usable or there are no
    states; violations among the usable entries are still counted.
    """
    under, w = np.asarray(under, dtype=float), np.asarray(w, dtype=float)
    with np.errstate(invalid="ignore"):
        applied = np.broadcast_to(applied_margin(w, form, fit, k), under.shape)  # inf * 0 -> NaN: not usable
    finite = np.isfinite(under) & np.isfinite(w) & np.isfinite(applied)
    viol = finite & (under > applied)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(applied > 0, under / applied, np.where(under > 0, np.inf, 0.0))
    ratio = np.where(finite, ratio, np.nan)
    out = {"form": form, "conclusive": bool(under.size > 0 and finite.all()), "n_checks": int(under.size),
           "n_violations": int(viol.sum()), "max_ratio": None, "worst": None}
    if finite.any():
        flat = int(np.nanargmax(ratio))
        i, j = np.unravel_index(flat, ratio.shape) if ratio.ndim == 2 else (flat, 0)
        out["max_ratio"] = float(ratio.ravel()[flat])
        out["worst"] = {"row": int(i), "check": CHECKS[int(j)] if ratio.ndim == 2 else None,
                        "w": float(w.ravel()[flat]), "under": float(under.ravel()[flat]),
                        "applied": float(applied.ravel()[flat])}
    return out


def fit_self_check(sources: list[dict[str, Any]], fit: dict[str, Any], k: float, rel_tol: float) -> dict[str, Any]:
    """Self-check on the fit data (not evidence): zero violations and max ratio <= 1/k for both forms.

    `rel_tol` is a round-off allowance on the 1/k comparison only; the strict check has none.
    """
    under, w, _, _ = _stack(sources)
    out: dict[str, Any] = {"limit": 1.0 / k, "ok": True}
    for form in FORMS:
        res = strict_check(under, w, form, fit, k)
        ok = bool(res["conclusive"] and res["n_violations"] == 0 and res["max_ratio"] <= (1.0 / k) * (1.0 + rel_tol))
        out[form] = {"n_violations": res["n_violations"], "max_ratio": res["max_ratio"], "ok": ok}
        out["ok"] = out["ok"] and ok
    return out


def remaining_quantities(position):
    """Sampled path and maximum projected advance on all four normals."""
    p = np.asarray(position,dtype=float)
    if p.ndim!=2 or p.shape[1]!=2 or not np.all(np.isfinite(p)) or len(p)<1:
        raise ValueError('finite nonempty position(n,2) required')
    increments = np.linalg.norm(np.diff(p,axis=0),axis=1)
    remaining = np.r_[np.cumsum(increments[::-1])[::-1],0.]
    projected = p@NORMALS.T
    advance = np.maximum.accumulate(projected[::-1],axis=0)[::-1]-projected
    return np.column_stack((remaining,advance))


def remaining_rotation(time,angular_velocity):
    """Empirical rotation integral plus one maximal remaining sample increment."""
    t,w = np.asarray(time,dtype=float),np.asarray(angular_velocity,dtype=float)
    if t.ndim!=1 or w.shape!=(len(t),3) or not np.all(np.isfinite(t)) or not np.all(np.isfinite(w)) or np.any(np.diff(t)<=0):
        raise ValueError('increasing finite time and angular_velocity(n,3) required')
    speed = np.linalg.norm(w,axis=1)
    increment = np.diff(t)*(speed[:-1]+speed[1:])*.5
    total = np.r_[np.cumsum(increment[::-1])[::-1],0.]
    allowance = np.r_[np.maximum.accumulate(increment[::-1])[::-1],0.] if len(increment) else np.zeros(1)
    return total+allowance


def projected_rate(angular_velocity,tilt_limit):
    """Upper bound on planar rotation velocity divided by COM uncertainty radius."""
    w = np.asarray(angular_velocity,dtype=float)
    if w.ndim!=2 or w.shape[1]!=3 or not np.all(np.isfinite(w)) or not np.isfinite(tilt_limit) or not 0<=tilt_limit<=np.pi/2:
        raise ValueError('finite angular velocity(n,3), tilt limit in[0,pi/2] required')
    return abs(w[:,2])+np.sin(tilt_limit)*np.linalg.norm(w[:,:2],axis=1)


def rotation_tail(time,rate):
    """Integral of projected-rate upper bound, plus same finite-step allowance."""
    return remaining_rotation(time,np.column_stack((rate,np.zeros((len(rate),2)))))


def ratio_check(measured,predicted):
    ratios = (measured-predicted['base'])/predicted['correction']
    index = np.unravel_index(int(np.argmax(ratios)),ratios.shape)
    return {'max_ratio':float(ratios[index]),'n_checks':ratios.size,
            'applied_violations':int(np.sum(ratios>1.)),'reserve_violations':int(np.sum(ratios>.8)),
            'worst':{'row':int(index[0]),'check':CHECKS[index[1]],
                     'measured':float(measured[index]),'base':float(predicted['base'][index]),
                     'correction':float(predicted['correction'][index])}}


def coast_reference(d, velocity, mu, delta, p, rotation=None):
    """Separate vectorized algebra; does not call producer's barrier functions."""
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    a = np.maximum(velocity[:, 0], 0)
    if rotation is None:
        upper = speed*a/(2*mu*p.g)+p.k*(p.eps+p.tau_h*a)
    else:
        rho = np.sqrt(2)*rotation['com_offset_abs']
        omega = rotation['maximum_spin']+np.sin(rotation['maximum_tilt'])*rotation['roll_speed_cap']
        b = rho*omega
        upper = ((speed+b)*np.maximum(velocity[:, 0]+b, 0)/(2*mu*p.g)
                 +p.k*(p.eps+p.tau_h*np.maximum(velocity[:, 0]+b, 0))
                 +rho*min(rotation['theta_budget'], 2))
    return d-delta-upper-p.tau_eff*a


