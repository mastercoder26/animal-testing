"""Frozen parameter dataclasses for the cell-response model, surrogate study and business case."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CellParams:
    """Mechanistic parameters of the hepatocyte culture model.

    Rates are per hour. Concentrations in mM unless noted.
    GSH (g), mitochondrial function (m), oxidative damage (r) are
    dimensionless fractions in [0, 1]; v is viable fraction.
    """

    k_in: float = 0.9       # extracellular -> intracellular equilibration rate /h
    k_cl: float = 0.25      # intracellular clearance (sulfation/glucuronidation) /h
    k_ox: float = 0.045     # fraction rate of parent oxidized to reactive metabolite /h
    k_gsh: float = 6.0      # GSH conjugation rate of reactive metabolite /h per unit G
    k_bind: float = 0.35    # protein-adduct formation (spontaneous loss) of metabolite /h
    k_syn: float = 0.22     # GSH homeostatic resynthesis rate /h
    k_ros: float = 0.55     # oxidative damage formation /h per unit unquenched metabolite
    k_rep: float = 0.10     # damage repair rate /h
    k_death: float = 0.16   # death rate coefficient /h per unit damage above threshold
    r_thr: float = 0.30     # damage threshold below which death signaling is negligible
    k_mito: float = 0.8     # mitochondrial impairment rate /h per unit damage
    k_mrec: float = 0.05    # mitochondrial recovery rate /h
    g0: float = 1.0         # baseline GSH fraction

    def as_array(self, names: tuple[str, ...]) -> tuple[float, ...]:
        return tuple(getattr(self, n) for n in names)

    def replaced(self, **kw: float) -> "CellParams":
        from dataclasses import replace
        return replace(self, **kw)


@dataclass(frozen=True)
class Exposure:
    """An experimental exposure condition."""

    conc_mm: float          # nominal extracellular concentration, mM
    hours: float            # exposure duration
    cell: str = "HepG2-2D"


@dataclass(frozen=True)
class PublishedEndpoint:
    """A real published in-vitro measurement used for fitting/validation."""

    assay: str              # short id e.g. "lorincz2021-hepg2-mtt"
    citation: str
    cell: str
    endpoint: str           # "viability" | "atp"
    hours: float
    statistic: str          # "lc50" | "ec50" | "ic50"
    value_mm: float         # concentration producing 50% effect, mM
    ci95: tuple[float, float] | None = None
    note: str = ""


@dataclass(frozen=True)
class SurrogateConfig:
    hidden: tuple[int, ...] = (128, 128, 64)
    epochs: int = 400
    batch: int = 256
    lr: float = 1e-3
    n_train: int = 6000
    n_test: int = 1200
    seed: int = 7


@dataclass(frozen=True)
class InputDist:
    """Triangluar/lognormal-style business input distribution.

    kind: "triangular" (lo, mode, hi) | "lognormal" (median, sigma_log) | "pert"
    """

    name: str
    unit: str
    kind: str
    lo: float
    mode: float
    hi: float
    justification: str

    def sample(self, rng, n: int):
        import numpy as np
        if self.hi == self.lo:
            return np.full(n, self.lo, dtype=float)
        if self.kind == "triangular":
            return rng.triangular(self.lo, self.mode, self.hi, n)
        if self.kind == "beta_pert":
            # PERT distribution (beta with lambda=4), scaled to [lo, hi]
            lam = 4.0
            alpha = 1 + lam * (self.mode - self.lo) / (self.hi - self.lo)
            beta = 1 + lam * (self.hi - self.mode) / (self.hi - self.lo)
            x = rng.beta(alpha, beta, n)
            return self.lo + x * (self.hi - self.lo)
        raise ValueError(f"unknown dist kind {self.kind}")


@dataclass(frozen=True)
class BusinessConfig:
    years: int = 10
    n_draws: int = 60_000
    discount_rate: float = 0.10
    seed: int = 11
    inputs: tuple[InputDist, ...] = field(default_factory=tuple)
