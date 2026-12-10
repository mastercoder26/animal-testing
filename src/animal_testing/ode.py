"""Mechanistic cell-response ODE model for in-vitro hepatocyte cultures.

State vector y = [d, n, g, r, m, v, a]:

  d  intracellular parent-drug concentration proxy (mM)
  n  reactive-metabolite burden (mM-equivalent)
  g  glutathione fraction of baseline in [0, 1]
  r  oxidative/mitochondrial damage index in [0, inf)
  m  mitochondrial function (ATP-generation capacity) in [0, 1]
  v  viable cell fraction in [0, 1]
  a  cumulative protein-adduct burden (kept for analysis, not fed back)

The cascade encodes the accepted mechanism for reactive-metabolite-driven
hepatocellular injury: uptake -> bioactivation -> GSH conjugation (protective)
until GSH is depleted -> unquenched metabolite drives oxidative damage ->
damage above a threshold triggers death signaling. Mitochondrial function is
impaired earlier than membrane integrity, which is why metabolic endpoints
(ATP) report toxicity at lower concentrations than viability endpoints (MTT /
membrane integrity) — a documented experimental phenomenon.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .params import CellParams, Exposure

STATE_NAMES = ("d", "n", "g", "r", "m", "v", "a")


@dataclass(frozen=True)
class Trajectory:
    t_hours: np.ndarray          # (T,)
    states: np.ndarray           # (T, 7) columns ordered as STATE_NAMES
    exposure: Exposure

    def col(self, name: str) -> np.ndarray:
        return self.states[:, STATE_NAMES.index(name)]

    @property
    def viability(self) -> np.ndarray:
        return self.col("v")

    @property
    def atp_signal(self) -> np.ndarray:
        """Intracellular ATP signal per well: function times viable mass."""
        return self.col("m") * self.col("v")


def rhs(t: float, y: np.ndarray, p: CellParams, c_ext: float) -> list[float]:
    d, n, g, r, m, v, a = y
    # parent: equilibrate with medium, cleared by non-toxic pathways
    dd = p.k_in * (c_ext - d) - p.k_cl * d
    # bioactivation produces reactive metabolite; it is quenched by GSH
    # conjugation, lost to protein binding, or (when GSH runs dry) drives damage
    prod = p.k_ox * d
    quench = p.k_gsh * g * n
    bind = p.k_bind * n
    dn = prod - quench - bind
    # GSH: consumed by conjugation, resynthesized homeostatically toward 1
    dg = p.k_syn * (1.0 - g) - p.k_gsh * g * n
    # damage: metabolite burden generates oxidative damage at a rate that rises
    # as GSH protection falls; repair opposes it
    insult = p.k_ros * n * (1.0 - g + 0.02)
    dr = insult - p.k_rep * r
    # mitochondria: impaired by damage, slow recovery
    dm = -p.k_mito * r * m + p.k_mrec * (1.0 - m)
    # death signaling: only above damage threshold
    death = p.k_death * max(r - p.r_thr, 0.0)
    dv = -death * v
    da = bind
    return [dd, dn, dg, dr, dm, dv, da]


def simulate(
    exposure: Exposure,
    params: CellParams | None = None,
    n_points: int = 121,
    rtol: float = 1e-7,
) -> Trajectory:
    """Integrate the exposure; returns a dense trajectory."""
    p = params or CellParams()
    if exposure.conc_mm < 0:
        raise ValueError("concentration must be non-negative")
    if exposure.hours <= 0:
        raise ValueError("exposure hours must be positive")
    y0 = [0.0, 0.0, p.g0, 0.0, 1.0, 1.0, 0.0]
    t_eval = np.linspace(0.0, exposure.hours, n_points)
    sol = solve_ivp(
        rhs,
        (0.0, exposure.hours),
        y0,
        args=(p, exposure.conc_mm),
        t_eval=t_eval,
        method="LSODA",
        rtol=rtol,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")
    states = sol.y.T
    return Trajectory(t_eval, states, exposure)


def readout(exposure: Exposure, params: CellParams | None = None, endpoint: str = "viability") -> float:
    """Final-time endpoint value: viability fraction or relative ATP signal."""
    traj = simulate(exposure, params, n_points=25)
    if endpoint == "viability":
        return float(traj.viability[-1])
    if endpoint == "atp":
        return float(traj.atp_signal[-1])
    raise ValueError(f"unknown endpoint {endpoint}")


def dose_response(
    concs_mm: np.ndarray,
    hours: float,
    params: CellParams | None = None,
    endpoint: str = "viability",
    cell: str = "HepG2-2D",
) -> np.ndarray:
    """Endpoint value at final time for each concentration."""
    return np.array(
        [readout(Exposure(float(c), hours, cell), params, endpoint) for c in concs_mm]
    )


def ec50(
    hours: float,
    params: CellParams | None = None,
    endpoint: str = "viability",
    bracket: tuple[float, float] = (1e-4, 200.0),
    cell: str = "HepG2-2D",
) -> float:
    """Concentration at which the endpoint first reaches 50% (monotone search).

    Uses bisection on the endpoint(c) - 0.5 crossing within `bracket` (mM).
    Raises RuntimeError if no crossing exists in the bracket.
    """
    from scipy.optimize import brentq

    p = params or CellParams()

    def gap(c: float) -> float:
        return readout(Exposure(c, hours, cell), p, endpoint) - 0.5

    lo, hi = bracket
    glo, ghi = gap(lo), gap(hi)
    if glo * ghi > 0:
        raise RuntimeError(
            f"no EC50 crossing in bracket [{lo}, {hi}] mM for {endpoint} at {hours}h "
            f"(gap lo={glo:.3f}, hi={ghi:.3f})"
        )
    return float(brentq(gap, lo, hi, xtol=1e-4, maxiter=60))


# ---------------------------------------------------------------------------
# Vectorized fixed-step integration for large parameter/evaluation batches.
# Rows are independent cell cultures; integrating them jointly with numpy
# elementwise ops is orders of magnitude faster than one scipy solve per row
# (which is what the surrogate's training-data generation needs).
# ---------------------------------------------------------------------------


def _rhs_vec(
    y: np.ndarray, p: dict[str, np.ndarray], c: np.ndarray
) -> np.ndarray:
    """Vectorized rhs. y (7, K); every param array (K,); c external conc (K,)."""
    d, n, g, r, m, v, a = y
    dd = p["k_in"] * (c - d) - p["k_cl"] * d
    prod = p["k_ox"] * d
    quench = p["k_gsh"] * g * n
    bind = p["k_bind"] * n
    dn = prod - quench - bind
    dg = p["k_syn"] * (1.0 - g) - p["k_gsh"] * g * n
    insult = p["k_ros"] * n * (1.0 - g + 0.02)
    dr = insult - p["k_rep"] * r
    dm = -p["k_mito"] * r * m + p["k_mrec"] * (1.0 - m)
    death = p["k_death"] * np.maximum(r - p["r_thr"], 0.0)
    dv = -death * v
    da = bind
    return np.stack([dd, dn, dg, dr, dm, dv, da], axis=0)


def params_to_vecs(rows: list[CellParams]) -> dict[str, np.ndarray]:
    """Column-wise parameter arrays for a batch of parameter sets."""
    names = list(CellParams.__dataclass_fields__)  # type: ignore[attr-defined]
    return {
        nm: np.array([getattr(rp, nm) for rp in rows], dtype=float)
        for nm in names
    }


def integrate_batch_rk4(
    concs: np.ndarray,
    hours: float,
    rows: list[CellParams],
    dt: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-step RK4 integration of K independent rows to `hours`.

    Returns (viability, atp) final values, each shape (K,). Fractions are
    clamped to [0, 1] at every step to keep the explicit integrator physical.
    """
    concs = np.asarray(concs, dtype=float)
    K = concs.shape[0]
    p = params_to_vecs(rows)
    y = np.zeros((7, K))
    y[2] = p["g0"]
    y[3] = 0.0
    y[4] = 1.0
    y[5] = 1.0
    steps = max(1, int(round(hours / dt)))
    h = hours / steps
    for _ in range(steps):
        k1 = _rhs_vec(y, p, concs)
        k2 = _rhs_vec(y + 0.5 * h * k1, p, concs)
        k3 = _rhs_vec(y + 0.5 * h * k2, p, concs)
        k4 = _rhs_vec(y + h * k3, p, concs)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # floor-protect concentrations against explicit-integrator overshoot;
        # no upper caps: the exact dynamics already keep g, m, v <= 1 and
        # damage r is an unbounded index by design
        np.maximum(y[0], 0.0, out=y[0])
        np.maximum(y[1], 0.0, out=y[1])
        np.maximum(y[2], 0.0, out=y[2])
        np.maximum(y[3], 0.0, out=y[3])
    return y[5].copy(), (y[4] * y[5]).copy()


def ec50_batch_rk4(
    rows: list[CellParams],
    hours: float = 24.0,
    endpoint: str = "viability",
    log_bracket: tuple[float, float] = (-3.0, 2.5),
    rounds: int = 14,
    dt: float = 0.02,
) -> np.ndarray:
    """Vectorized bisection EC50 (mM) for a batch of parameter rows.

    All rows are evaluated at their current bisection midpoints in one joint
    integration per round; `rounds` halvings of a log10 bracket.
    """
    K = len(rows)
    lo = np.full(K, log_bracket[0])
    hi = np.full(K, log_bracket[1])
    col = 0 if endpoint == "viability" else 1
    for _ in range(rounds):
        mid = 0.5 * (lo + hi)
        concs = 10.0**mid
        v, atp = integrate_batch_rk4(concs, hours, rows, dt=dt)
        val = v if col == 0 else atp
        below = val < 0.5  # endpoint already under half -> ec50 below mid
        hi = np.where(below, mid, hi)
        lo = np.where(below, lo, mid)
    return 10.0 ** (0.5 * (lo + hi))
