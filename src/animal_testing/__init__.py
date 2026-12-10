"""Computational alternatives to animal testing: mechanistic cell-response
simulation, neural surrogates, global sensitivity analysis and a Monte Carlo
adoption business case."""

from .params import CellParams, Exposure, PublishedEndpoint, SurrogateConfig, BusinessConfig, InputDist
from .ode import simulate, dose_response, ec50, readout, Trajectory
from .fitting import fit_hill, fit_to_lc50, hill4, HillFit, FitResult
from .reference import PUBLISHED, FIT_TARGET, HELDOUT, by_assay
from .surrogate import (
    generate_dataset,
    train_surrogate,
    predict_log10_ec50,
    speedup_vs_ode,
    MLP,
    SurrogateResult,
    VARY_NAMES,
)
from .sobol import saltelli, ishigami, ishigami_exact, SobolResult
from .montecarlo import run_monte_carlo, tornado, MCResult, INPUTS

__all__ = [
    "CellParams", "Exposure", "PublishedEndpoint", "SurrogateConfig", "BusinessConfig", "InputDist",
    "simulate", "dose_response", "ec50", "readout", "Trajectory",
    "fit_hill", "fit_to_lc50", "hill4", "HillFit", "FitResult",
    "PUBLISHED", "FIT_TARGET", "HELDOUT", "by_assay",
    "generate_dataset", "train_surrogate", "predict_log10_ec50", "speedup_vs_ode",
    "MLP", "SurrogateResult", "VARY_NAMES",
    "saltelli", "ishigami", "ishigami_exact", "SobolResult",
    "run_monte_carlo", "tornado", "MCResult", "INPUTS",
]
