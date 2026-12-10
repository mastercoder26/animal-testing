"""Tests for the ODE model, batch integrator, fitting and Sobol machinery."""

import numpy as np
import pytest

from animal_testing import (
    CellParams,
    Exposure,
    dose_response,
    ec50,
    fit_hill,
    hill4,
    ishigami,
    ishigami_exact,
    saltelli,
    simulate,
)
from animal_testing.ode import ec50_batch_rk4, integrate_batch_rk4
from animal_testing.surrogate import sample_unit_cube, unit_to_params


def test_zero_exposure_no_damage():
    tr = simulate(Exposure(0.0, 24.0))
    assert tr.viability[-1] == pytest.approx(1.0, abs=1e-6)
    assert tr.col("r")[-1] == pytest.approx(0.0, abs=1e-9)
    assert tr.col("g")[-1] == pytest.approx(1.0, abs=1e-6)


def test_bounds_and_positivity():
    rng = np.random.default_rng(0)
    for dose in (1.0, 20.0, 80.0):
        tr = simulate(Exposure(dose, 48.0))
        for col in ("g", "m", "v"):
            arr = tr.col(col)
            assert arr.min() >= -1e-6 and arr.max() <= 1.0 + 1e-6
        assert tr.col("r").min() >= -1e-6  # damage index is unbounded above
        assert np.all(np.diff(tr.viability) <= 1e-9), "viability must be non-increasing"


def test_dose_response_monotone_decreasing():
    concs = np.linspace(0.5, 40.0, 12)
    dr = dose_response(concs, 24.0)
    assert np.all(np.diff(dr) <= 1e-9)


def test_ec50_scalar_matches_batch_integrator():
    base = CellParams()
    U = sample_unit_cube(8, 9, 42)
    rows = [unit_to_params(u, base) for u in U]
    fast = ec50_batch_rk4(rows)
    slow = np.array([ec50(24.0, rp, bracket=(1e-3, 300.0)) for rp in rows])
    rel = np.abs(fast / slow - 1.0)
    assert rel.max() < 0.02, f"batch integrator deviates {rel.max():.3f}"


def test_batch_final_state_matches_scalar_simulate():
    base = CellParams()
    rows = [base, base.replaced(k_ox=base.k_ox * 2.0)]
    concs = np.array([15.0, 15.0])
    v, atp = integrate_batch_rk4(concs, 24.0, rows)
    for i, rp in enumerate(rows):
        tr = simulate(Exposure(15.0, 24.0), rp)
        assert v[i] == pytest.approx(tr.viability[-1], abs=2e-2)
        assert atp[i] == pytest.approx(tr.atp_signal[-1], abs=2e-2)


def test_hill_recovers_known_ec50():
    x = np.logspace(-2, 2, 30)
    y = hill4(x, 0.02, 0.98, 7.5, 1.8) + np.random.default_rng(1).normal(0, 1e-3, x.shape)
    fit = fit_hill(x, y)
    assert fit.ec50 == pytest.approx(7.5, rel=0.05)
    assert fit.slope == pytest.approx(1.8, rel=0.1)
    assert fit.r2 > 0.999


def test_sobol_ishigami_matches_analytic():
    est = saltelli(ishigami, 3, 8192, seed=5)
    ef, et = ishigami_exact()
    assert np.abs(est.first_order - ef).max() < 0.06
    assert np.abs(est.total_order - et).max() < 0.06


def test_higher_dose_more_damage():
    tr_lo = simulate(Exposure(2.0, 24.0))
    tr_hi = simulate(Exposure(20.0, 24.0))
    assert tr_hi.col("r").max() > tr_lo.col("r").max()
    assert tr_hi.viability[-1] <= tr_lo.viability[-1]
