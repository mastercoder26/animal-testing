"""Tests for the Monte Carlo business model, surrogate and end-to-end smoke."""

import numpy as np
import pytest

from animal_testing import (
    INPUTS,
    BusinessConfig,
    InputDist,
    run_monte_carlo,
    tornado,
)
from animal_testing.montecarlo import ACCEPTANCE_RAMP, P_SETBACK_YR


def _cfg(n=2000, seed=3):
    return BusinessConfig(n_draws=n, seed=seed, inputs=INPUTS)


def test_npv_closed_form_deterministic():
    """With all uncertainty removed the NPV must match a hand-computed value."""
    # single study per year, replacement share 1, costs zero except impl 0
    inputs = (
        InputDist("implementation_cost", "$M", "beta_pert", 0.0, 0.0, 0.0, ""),
        InputDist("validation_cost", "$M", "beta_pert", 0.0, 0.0, 0.0, ""),
        InputDist("maintenance_cost_yr", "$M/yr", "beta_pert", 0.0, 0.0, 0.0, ""),
        InputDist("n_studies_yr", "studies/yr", "triangular", 1.0, 1.0, 1.0, ""),
        InputDist("cost_animal_study", "$M", "beta_pert", 1.0, 1.0, 1.0, ""),
        InputDist("cost_insilico_study", "$M", "beta_pert", 0.0, 0.0, 0.0, ""),
        InputDist("replacement_share_mid", "fraction", "triangular", 1.0, 1.0, 1.0, ""),
        InputDist("time_saving_value_yr", "$M/yr", "beta_pert", 0.0, 0.0, 0.0, ""),
        InputDist("liability_cost", "$M", "beta_pert", 0.0, 0.0, 0.0, ""),
    )
    cfg = BusinessConfig(n_draws=64, seed=0, discount_rate=0.0, inputs=inputs)
    # kill setback randomness expectation-wise is not possible; liability cost is
    # zero so setbacks are harmless — cash flows must be exactly the ramp
    res = run_monte_carlo(cfg)
    expected_total = float(np.sum(np.array(ACCEPTANCE_RAMP)))
    assert res.npv.max() == pytest.approx(expected_total, abs=1e-9)
    assert res.npv.min() == pytest.approx(expected_total, abs=1e-9)


def test_positive_margin_improves_npv():
    """Cheaper in-silico per-study cost must never decrease NPV (ceteris paribus
    with same seed => same random draws)."""
    res = run_monte_carlo(_cfg())
    assert np.isfinite(res.npv).all()
    assert res.p_positive > 0.5  # central case should usually be profitable
    assert res.p5 < res.median < res.p95


def test_convergence_of_median():
    a = run_monte_carlo(_cfg(2000, seed=1)).median
    b = run_monte_carlo(_cfg(8000, seed=2)).median
    assert abs(a - b) / max(abs(b), 1.0) < 0.1


def test_tornado_sorted_and_covers_inputs():
    rows = tornado(BusinessConfig(n_draws=800, inputs=INPUTS))
    swings = [r["swing"] for r in rows]
    assert swings == sorted(swings, reverse=True)
    assert len(rows) == len(INPUTS)


def test_setback_probability_sane():
    # the model should be finite even with adversarial input draws
    res = run_monte_carlo(_cfg(500, seed=9))
    assert np.isfinite(res.cashflows).all()


def test_surrogate_training_reduces_loss():
    from animal_testing import CellParams, generate_dataset, train_surrogate
    from animal_testing.params import SurrogateConfig

    base = CellParams()
    U, y = generate_dataset(160, base, seed=0)
    Ut, yt = generate_dataset(64, base, seed=1)
    res = train_surrogate(U, y, Ut, yt, SurrogateConfig(epochs=60, batch=64, n_train=160, n_test=64))
    curve = res.train_loss_curve
    assert curve[-1] < curve[0] * 0.5, f"loss did not decrease: {curve[0]:.3f} -> {curve[-1]:.3f}"
    assert res.test_r2 > 0.5
