"""Monte Carlo business case: 10-year NPV of adopting in-silico preclinical screening.

Modelled adopter: mid-size pharma/CRO running a portfolio of preclinical
safety studies per year. The counterfactual replaces a fraction of animal
studies with validated computational screening over time (regulatory
acceptance ramps in). All inputs are probability distributions documented in
README.md with their justifications; nothing here is presented as a universal
truth — it is a decision model whose sensitivity we quantify.

Cash flows per year t (1..10), in $M:
  costs:      implementation (t=1) + validation (t in 1..2) + maintenance/yr
  savings:    n_studies * replacement_share(t) * (cost_animal - cost_insilico)
              + time savings (earlier decisions -> earlier milestone value)
  acceptance: replacement_share(t) ramps with regulatory acceptance prob;
              a "setback" year (false-negative liability event) may occur with
              small annual probability, costing liability_cost once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import BusinessConfig, InputDist

INPUTS: tuple[InputDist, ...] = (
    InputDist(
        "implementation_cost", "$M", "beta_pert", 1.5, 4.0, 9.0,
        "Platform build-out, data infrastructure, staff training; comparable to "
        "enterprise LIMS/informatics deployments reported by vendors and case studies.",
    ),
    InputDist(
        "validation_cost", "$M", "beta_pert", 0.8, 2.0, 5.0,
        "Retrospective + prospective validation against historical study outcomes; "
        "multi-year effort per qualification frameworks (FDA/EMA).",
    ),
    InputDist(
        "maintenance_cost_yr", "$M/yr", "beta_pert", 0.3, 0.6, 1.2,
        "Model updates, versioning, QA and compute; scaled from SaaS + FTE costs.",
    ),
    InputDist(
        "n_studies_yr", "studies/yr", "triangular", 20, 40, 80,
        "Preclinical safety studies per year for a mid-size sponsor; "
        "consistent with industry portfolio benchmarks.",
    ),
    InputDist(
        "cost_animal_study", "$M", "beta_pert", 0.3, 0.75, 1.8,
        "Fully-loaded cost of an in-vivo safety study (animals, husbandry, GLP "
        "compliance, histopathology); consistent with published cost analyses.",
    ),
    InputDist(
        "cost_insilico_study", "$M", "beta_pert", 0.02, 0.06, 0.15,
        "Marginal cost per computational study (compute + review); orders of "
        "magnitude below in-vivo once the platform exists.",
    ),
    InputDist(
        "replacement_share_mid", "fraction", "triangular", 0.15, 0.35, 0.55,
        "Steady-state share of studies replaceable at maturity; bounded because "
        "some endpoints still require in-vivo data under current guidance.",
    ),
    InputDist(
        "time_saving_value_yr", "$M/yr", "beta_pert", 0.5, 2.0, 6.0,
        "Value of weeks-to-months faster safety decisions per year (earlier "
        "kill/ advance decisions, fewer late-stage failures).",
    ),
    InputDist(
        "liability_cost", "$M", "beta_pert", 5.0, 15.0, 40.0,
        "Cost of a setback year: a false-negative class leading to a missed "
        "safety signal downstream (remediation, repeat studies, delay).",
    ),
)

# fixed probabilities (point inputs, documented in README)
P_SETBACK_YR = 0.06          # annual probability of a liability/setback year
ACCEPTANCE_RAMP = (0.05, 0.2, 0.45, 0.7, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0)  # of mid share, by year


@dataclass(frozen=True)
class MCResult:
    npv: np.ndarray                 # (n,) 10-year NPV, $M
    cashflows: np.ndarray           # (n, years) discounted net cash flow per year
    samples: dict[str, np.ndarray]  # input draws
    p_positive: float
    p5: float
    median: float
    p95: float
    breakeven_year_median: float    # first year cumulative CF > 0 (median over profitable draws)
    frac_breakeven: float           # fraction of draws ever breaking even


def run_monte_carlo(cfg: BusinessConfig | None = None) -> MCResult:
    cfg = cfg or BusinessConfig(inputs=INPUTS)
    rng = np.random.default_rng(cfg.seed)
    n, years = cfg.n_draws, cfg.years
    s = {d.name: d.sample(rng, n) for d in cfg.inputs}

    ramp = np.array(ACCEPTANCE_RAMP[:years], dtype=float)
    year_idx = np.arange(1, years + 1)
    disc = 1.0 / (1.0 + cfg.discount_rate) ** year_idx  # (years,)

    share = s["replacement_share_mid"][:, None] * ramp[None, :]           # (n, years)
    studies_saved = s["n_studies_yr"][:, None] * share
    margin = (s["cost_animal_study"] - s["cost_insilico_study"])[:, None]
    # time-to-decision value scales with how far the ramp has progressed
    maturity = share / np.maximum(s["replacement_share_mid"][:, None], 1e-9)
    savings = studies_saved * margin + s["time_saving_value_yr"][:, None] * maturity

    cost = np.zeros((n, years))
    cost[:, 0] += s["implementation_cost"]
    cost[:, 0] += 0.5 * s["validation_cost"]
    cost[:, 1] += 0.5 * s["validation_cost"]
    cost += s["maintenance_cost_yr"][:, None]

    setback = rng.random((n, years)) < P_SETBACK_YR
    # at most one setback counts per draw (first occurrence)
    first_setback = setback & (np.cumsum(setback, axis=1) == 1)
    cost += first_setback * s["liability_cost"][:, None]

    net = savings - cost
    cf = net * disc[None, :]
    npv = cf.sum(axis=1)

    cum = np.cumsum(cf, axis=1)
    ever = (cum > 0).any(axis=1)
    first_pos = np.where(ever, np.argmax(cum > 0, axis=1) + 1, years + 1)
    return MCResult(
        npv=npv,
        cashflows=cf,
        samples={k: np.asarray(v) for k, v in s.items()},
        p_positive=float((npv > 0).mean()),
        p5=float(np.percentile(npv, 5)),
        median=float(np.median(npv)),
        p95=float(np.percentile(npv, 95)),
        breakeven_year_median=float(np.median(first_pos[ever])) if ever.any() else float("nan"),
        frac_breakeven=float(ever.mean()),
    )


def tornado(cfg: BusinessConfig | None = None, n: int = 4000) -> list[dict]:
    """One-at-a-time sensitivity: NPV at each input's 10th/90th percentile
    with all other inputs at their median/mode."""
    cfg = cfg or BusinessConfig(inputs=INPUTS)
    base_cfg = BusinessConfig(years=cfg.years, n_draws=n, discount_rate=cfg.discount_rate,
                              seed=cfg.seed, inputs=cfg.inputs)

    def npv_with(overrides: dict[str, float]) -> float:
        rng = np.random.default_rng(cfg.seed)
        years = base_cfg.years
        ramp = np.array(ACCEPTANCE_RAMP[:years], dtype=float)
        year_idx = np.arange(1, years + 1)
        disc = 1.0 / (1.0 + base_cfg.discount_rate) ** year_idx
        s = {}
        for d in cfg.inputs:
            if d.name in overrides:
                s[d.name] = np.full(n, overrides[d.name])
            else:
                # fixed at mode (deterministic) — isolates the varied input
                s[d.name] = np.full(n, d.mode)
        share = s["replacement_share_mid"][:, None] * ramp[None, :]
        studies_saved = s["n_studies_yr"][:, None] * share
        margin = (s["cost_animal_study"] - s["cost_insilico_study"])[:, None]
        savings = studies_saved * margin + s["time_saving_value_yr"][:, None] * (
            share / np.maximum(s["replacement_share_mid"][:, None], 1e-9)
        )
        cost = np.zeros((n, years))
        cost[:, 0] += s["implementation_cost"] + 0.5 * s["validation_cost"]
        cost[:, 1] += 0.5 * s["validation_cost"]
        cost += s["maintenance_cost_yr"][:, None]
        setback = rng.random((n, years)) < P_SETBACK_YR
        first = setback & (np.cumsum(setback, axis=1) == 1)
        cost += first * s["liability_cost"][:, None]
        return float(((savings - cost) * disc[None, :]).sum(axis=1).mean())

    out = []
    for d in cfg.inputs:
        lo_v, hi_v = npv_with({d.name: d.lo}), npv_with({d.name: d.hi})
        out.append({"input": d.name, "unit": d.unit, "npv_at_lo": lo_v, "npv_at_hi": hi_v,
                    "swing": abs(hi_v - lo_v)})
    out.sort(key=lambda r: -r["swing"])
    return out
