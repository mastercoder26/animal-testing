"""Parameter fitting of the ODE model to published endpoints, plus Hill utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .ode import ec50
from .params import CellParams, PublishedEndpoint


def hill4(x: np.ndarray, bottom: float, top: float, ec50_: float, slope: float) -> np.ndarray:
    """4-parameter logistic, response decreasing in x."""
    x = np.asarray(x, dtype=float)
    return bottom + (top - bottom) / (1.0 + (x / ec50_) ** slope)


@dataclass(frozen=True)
class HillFit:
    bottom: float
    top: float
    ec50: float
    slope: float
    r2: float


def fit_hill(concs: np.ndarray, resp: np.ndarray) -> HillFit:
    """Least-squares 4PL fit; returns parameters and R^2."""
    concs = np.asarray(concs, dtype=float)
    resp = np.asarray(resp, dtype=float)
    p0 = [float(resp.min()), float(resp.max()), float(np.median(concs)), 1.5]
    bounds = ([-0.5, 0.0, 1e-6, 0.1], [1.5, 1.5, 1e4, 8.0])

    def resid(theta):
        return hill4(concs, *theta) - resp

    sol = least_squares(resid, p0, bounds=bounds, method="trf")
    pred = hill4(concs, *sol.x)
    ss_res = float(np.sum((resp - pred) ** 2))
    ss_tot = float(np.sum((resp - resp.mean()) ** 2)) + 1e-12
    return HillFit(*map(float, sol.x), r2=1.0 - ss_res / ss_tot)


@dataclass(frozen=True)
class FitResult:
    params: CellParams
    fitted_names: tuple[str, ...]
    target_assay: str
    target_value_mm: float
    simulated_value_mm: float
    rel_error: float
    cost: float


def fit_to_lc50(
    target: PublishedEndpoint,
    base: CellParams | None = None,
    fit_names: tuple[str, ...] = ("k_ox", "k_death", "r_thr"),
    bounds: dict[str, tuple[float, float]] | None = None,
) -> FitResult:
    """Calibrate `fit_names` so the simulated endpoint EC50 at the target's
    exposure time matches the published LC50 (in mM).

    Parameters are optimized in log-space for positivity and scale-mixing.
    A light prior penalty keeps parameters within a plausible 0.5x-2x band of
    the baseline values, because a single scalar target under-determines the
    system — the prior encodes the literature-informed baseline rather than data.
    """
    p0 = base or CellParams()
    if target.endpoint not in {"viability", "atp"}:
        raise ValueError("target endpoint must be viability or atp")
    bb = bounds or {}
    lo = np.array([bb.get(n, (getattr(p0, n) * 0.1, getattr(p0, n) * 10.0))[0] for n in fit_names])
    hi = np.array([bb.get(n, (getattr(p0, n) * 0.1, getattr(p0, n) * 10.0))[1] for n in fit_names])
    x0 = np.array([getattr(p0, n) for n in fit_names])
    z0, zlo, zhi = np.log(x0), np.log(lo), np.log(hi)

    def unpack(z: np.ndarray) -> CellParams:
        vals = np.exp(z)
        return p0.replaced(**dict(zip(fit_names, map(float, vals))))

    def resid(z: np.ndarray) -> np.ndarray:
        p = unpack(z)
        try:
            sim = ec50(target.hours, p, target.endpoint, cell=target.cell)
            err = np.log(sim / target.value_mm)
        except RuntimeError:
            err = 5.0  # no crossing in range -> large penalty
        prior = 0.05 * (z - z0)  # weak pull toward baseline
        return np.concatenate([[err], prior])

    sol = least_squares(resid, z0, bounds=(zlo, zhi), method="trf", xtol=1e-8)
    fitted = unpack(sol.x)
    sim = ec50(target.hours, fitted, target.endpoint, cell=target.cell)
    return FitResult(
        params=fitted,
        fitted_names=fit_names,
        target_assay=target.assay,
        target_value_mm=target.value_mm,
        simulated_value_mm=float(sim),
        rel_error=float(sim / target.value_mm - 1.0),
        cost=float(sol.cost),
    )
