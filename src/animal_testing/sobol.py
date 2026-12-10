"""Variance-based global sensitivity analysis (Sobol indices) via Saltelli sampling.

Pure-NumPy implementation of the classical estimator:
  - A, B independent (N, d) samples in the unit cube
  - C_i = A with column i replaced by B's column i
  - first order  S_i  = mean(fB * (fCi - fA)) / Var
      (fB and fCi share only column i -> E[fB*fCi] = Var(E[f|x_i]) + E[f]^2)
  - total order  ST_i = 0.5 * mean((fA - fCi)^2) / Var
      (fA and fCi share all columns except i -> isolates the total effect of i)
with fA = f(A), fB = f(B), fCi = f(C_i). Inputs are assumed independent and
uniformly distributed over the unit cube (the surrogate's input space).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class SobolResult:
    first_order: np.ndarray    # (d,)
    total_order: np.ndarray    # (d,)
    n_base_samples: int
    n_model_evals: int
    variance: float


def saltelli(
    f: Callable[[np.ndarray], np.ndarray],
    dim: int,
    n: int,
    seed: int = 0,
) -> SobolResult:
    """Estimate Sobol indices for f: (M, dim) -> (M,) on the unit cube."""
    rng = np.random.default_rng(seed)
    A = rng.random((n, dim))
    B = rng.random((n, dim))
    fA = np.asarray(f(A), dtype=float)
    fB = np.asarray(f(B), dtype=float)
    allv = np.concatenate([fA, fB])
    var = float(np.var(allv))
    if var <= 0:
        raise RuntimeError("zero output variance — Sobol indices undefined")
    S = np.empty(dim)
    ST = np.empty(dim)
    for i in range(dim):
        C = A.copy()
        C[:, i] = B[:, i]
        fC = np.asarray(f(C), dtype=float)
        S[i] = np.mean(fB * (fC - fA)) / var
        ST[i] = 0.5 * np.mean((fA - fC) ** 2) / var
    return SobolResult(
        first_order=S,
        total_order=ST,
        n_base_samples=n,
        n_model_evals=n * (dim + 2),
        variance=var,
    )


def ishigami(x: np.ndarray, a: float = 7.0, b: float = 0.1) -> np.ndarray:
    """Ishigami test function — analytic Sobol indices are known."""
    x = np.asarray(x, dtype=float)
    z = x * 2.0 * np.pi - np.pi  # map unit cube to [-pi, pi]
    return np.sin(z[:, 0]) + a * np.sin(z[:, 1]) ** 2 + b * z[:, 2] ** 4 * np.sin(z[:, 0])


def ishigami_exact(a: float = 7.0, b: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Analytic first- and total-order Sobol indices of the Ishigami function.

    Derivation (x uniform on [-pi, pi]^3):
      E[f] = a/2
      total variance  D   = 1/2 + a^2/8 + b*pi^4/5 + b^2*pi^8/18
      V1  = Var(E[f|x1])          = (1 + b*pi^4/5)^2 / 2
      V2  = Var(E[f|x2])          = a^2/8
      V3  = 0
      V13 = interaction variance  = 8 b^2 pi^8 / 225
    """
    pi4, pi8 = np.pi**4, np.pi**8
    D = 0.5 + a**2 / 8 + b * pi4 / 5 + b**2 * pi8 / 18
    D1 = 0.5 * (1 + b * pi4 / 5) ** 2
    D2 = a**2 / 8
    D13 = 8 * b**2 * pi8 / 225
    first = np.array([D1 / D, D2 / D, 0.0])
    total = np.array([(D1 + D13) / D, D2 / D, D13 / D])
    return first, total
