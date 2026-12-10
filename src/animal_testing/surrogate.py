"""Neural surrogate (emulator) of the ODE simulator.

The surrogate maps biological parameter vectors (+ exposure concentration) to
the 24 h viability EC50 in mM. Trained on Latin-hypercube samples of the
simulator it enables variance-based global sensitivity analysis (Sobol) at a
cost far below running the ODE inside Saltelli sampling loops — while the
Sobol indices themselves are validated on the analytic Ishigami function.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import qmc

from .ode import ec50
from .params import CellParams, SurrogateConfig

# parameters varied across "in-vitro systems" (inter-lab / inter-cell-line variability)
VARY_NAMES: tuple[str, ...] = (
    "k_in", "k_cl", "k_ox", "k_gsh", "k_syn", "k_ros", "k_rep", "k_death", "r_thr",
)
# plausible multiplicative variability ranges per parameter (factor low, factor high)
VARY_FACTORS: tuple[tuple[float, float], ...] = (
    (0.5, 2.0),   # k_in
    (0.5, 2.0),   # k_cl
    (0.3, 3.0),   # k_ox   (CYP activity differs strongly across systems)
    (0.5, 2.0),   # k_gsh
    (0.5, 2.0),   # k_syn
    (0.5, 2.0),   # k_ros
    (0.4, 2.5),   # k_rep
    (0.3, 3.0),   # k_death
    (0.6, 1.6),   # r_thr
)

DIM = len(VARY_NAMES)


def sample_unit_cube(n: int, dim: int, seed: int) -> np.ndarray:
    sampler = qmc.LatinHypercube(d=dim, seed=seed)
    return np.asarray(sampler.random(n), dtype=float)


def unit_to_params(u: np.ndarray, base: CellParams) -> CellParams:
    """Map a unit-cube vector to CellParams via log-uniform factor ranges."""
    kw = {}
    for i, name in enumerate(VARY_NAMES):
        flo, fhi = VARY_FACTORS[i]
        logf = np.log(flo) + u[i] * (np.log(fhi) - np.log(flo))
        kw[name] = float(getattr(base, name) * np.exp(logf))
    return base.replaced(**kw)


def params_to_unit(p: CellParams, base: CellParams) -> np.ndarray:
    u = np.empty(DIM)
    for i, name in enumerate(VARY_NAMES):
        flo, fhi = VARY_FACTORS[i]
        logf = np.log(getattr(p, name) / getattr(base, name))
        u[i] = (logf - np.log(flo)) / (np.log(fhi) - np.log(flo))
    return u


def simulate_row(u: np.ndarray, base: CellParams, hours: float = 24.0) -> float:
    """Target quantity: EC50 (mM) of 24 h viability. Returns log10(EC50)."""
    p = unit_to_params(u, base)
    try:
        val = ec50(hours, p, "viability", bracket=(1e-3, 300.0))
    except RuntimeError:
        val = 300.0  # censored: beyond the tested range; document in metrics
    return float(np.log10(val))


def generate_dataset(
    n: int, base: CellParams, seed: int, hours: float = 24.0
) -> tuple[np.ndarray, np.ndarray]:
    """Latin-hypercube inputs (n, DIM) and log10-EC50 targets (n,).

    Uses the vectorized batch integrator (`ec50_batch_rk4`), validated against
    scipy LSODA in tests/test_ode.py. Rows whose EC50 falls outside the
    bracket are recorded at the boundary (censoring is rare; counted in metrics).
    """
    from .ode import ec50_batch_rk4

    U = sample_unit_cube(n, DIM, seed)
    rows = [unit_to_params(u, base) for u in U]
    vals = ec50_batch_rk4(rows, hours=hours)
    return U, np.log10(vals)


class MLP(torch.nn.Module):
    def __init__(self, dim_in: int, hidden: tuple[int, ...]):
        super().__init__()
        layers: list[torch.nn.Module] = []
        d = dim_in
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.GELU()]
            d = h
        layers.append(torch.nn.Linear(d, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass(frozen=True)
class SurrogateResult:
    model: MLP
    test_r2: float
    test_mae_log10: float
    train_loss_curve: tuple[float, ...]
    epochs_run: int


def train_surrogate(
    U: np.ndarray,
    y: np.ndarray,
    U_test: np.ndarray,
    y_test: np.ndarray,
    cfg: SurrogateConfig | None = None,
) -> SurrogateResult:
    cfg = cfg or SurrogateConfig()
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = MLP(DIM, cfg.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    xt = torch.tensor(U, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    curve: list[float] = []
    n = xt.shape[0]
    for ep in range(cfg.epochs):
        perm = torch.randperm(n)
        tot = 0.0
        nb = 0
        for i in range(0, n, cfg.batch):
            idx = perm[i : i + cfg.batch]
            pred = model(xt[idx])
            loss = torch.nn.functional.mse_loss(pred, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        if ep % max(1, cfg.epochs // 40) == 0 or ep == cfg.epochs - 1:
            curve.append(tot / max(nb, 1))
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(U_test, dtype=torch.float32)).numpy()
    ss_res = float(np.sum((pred - y_test) ** 2))
    ss_tot = float(np.sum((y_test - y_test.mean()) ** 2))
    return SurrogateResult(
        model=model,
        test_r2=1.0 - ss_res / ss_tot,
        test_mae_log10=float(np.mean(np.abs(pred - y_test))),
        train_loss_curve=tuple(curve),
        epochs_run=cfg.epochs,
    )


def predict_log10_ec50(model: MLP, U: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(np.asarray(U), dtype=torch.float32)).numpy()
    return np.asarray(out, dtype=float)


def speedup_vs_ode(model: MLP, base: CellParams, n: int = 40, seed: int = 3) -> dict[str, float]:
    """Wall-time comparison: surrogate batch eval vs reference (LSODA) ec50 eval."""
    import time

    U = sample_unit_cube(n, DIM, seed)
    t0 = time.perf_counter()
    predict_log10_ec50(model, U)
    t_surr = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for u in U:
        simulate_row(u, base)
    t_ode = (time.perf_counter() - t0) / n
    return {"surrogate_s_per_eval": t_surr, "ode_s_per_eval": t_ode, "speedup": t_ode / max(t_surr, 1e-12)}
