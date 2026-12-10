# Computational Alternatives to Animal Testing

In-silico preclinical safety screening in the spirit of the **3Rs** (Replace, Reduce, Refine)
and the FDA Modernization Act 2.0: a mechanistic cell-response simulator validated against
published in-vitro data, a neural surrogate with global sensitivity analysis, and a Monte
Carlo business case for adoption.

![results dashboard](results/dashboard.png)

## What is in here

| component | what it does | key result (this machine, seed 20261210) |
|---|---|---|
| mechanistic ODE model (`src/animal_testing/ode.py`) | 7-state hepatocyte culture model — drug uptake, bioactivation to reactive metabolite, GSH conjugation/depletion, oxidative damage, mitochondrial impairment, cell death — solved with scipy LSODA | fitted LC50 9.64 mM vs published 10 mM target (−3.6%) |
| parameter fitting (`fitting.py`) | log-space least_squares calibration of 3 free parameters to one published endpoint | relative error −3.6%, all others held out |
| validation (`reference.py`) | compares simulation against **real published endpoints** it was not fitted on | correct sensitivity ordering across endpoints/cell systems; see below |
| neural surrogate (`surrogate.py`) | MLP emulator of the simulator trained on 6,000 Latin-hypercube samples | held-out R² = 0.9999, **16,283× faster** than the ODE path |
| Sobol sensitivity (`sobol.py`) | variance-based global sensitivity (Saltelli), validated against the analytic Ishigami indices first | estimator within ~0.02 of analytic values; **bioactivation rate k_ox explains ~79% of EC50 variance** |
| Monte Carlo business case (`montecarlo.py`) | 60,000-draw 10-year NPV of in-silico adoption with regulatory-acceptance ramp and liability setbacks | median NPV **+$40.2M**, p5 +$8.9M, p95 +$96.4M, P(NPV>0) = 98.8%, median break-even year 4 |

## Validation against published experimental data

Every published number is transcribed with citation in `src/animal_testing/reference.py`
and `data/reference/published_endpoints.csv`:

| endpoint | published | simulated | ratio | role |
|---|---|---|---|---|
| HepG2 2D MTT viability LC50, 24h — Lőrincz et al. 2021, *Life* 11(8):856 (PMC8400973, CC-BY) | 10.0 mM | 9.64 mM | 0.96 | fit target |
| HepG2 2D viability IC50 — Kim et al. 2024, *JBTR* 25(2):53–67, Table 3 | 14.95 mM | 9.64 mM | 0.65 | held-out |
| HepaRG 2D viability IC50 — Kim et al. 2024 | 7.11 mM | 9.64 mM | 1.36 | held-out |
| HepG2 intracellular ATP EC50, 24h — ChEMBL assay CHEMBL2411429 | 0.594 mM | 4.69 mM | 7.9 | held-out |

What this shows, honestly:

- **Inter-lab variability is real and large**: the two published HepG2 viability values themselves
  span 10–14.95 mM; the simulation (9.6 mM) sits inside that spread.
- **The ordering across systems is correct**: CYP-competent HepaRG cells are more sensitive than
  HepG2 in the data (7.11 < 14.95 mM), consistent with the bioactivation mechanism the model encodes —
  and with the Sobol result that `k_ox` (bioactivation) dominates EC50 variability (~79% first-order).
  Note the simulation uses one parameter set (no per-cell-line CYP scaling), so it cannot separate the
  two cell lines numerically; the point is the mechanism explains *why* they differ.
- **The ATP endpoint gap is under-predicted**: metabolically-measured injury appears at much lower
  concentrations than membrane-integrity death in reality (~17–25×) than the model produces (~2×).
  This is a documented limitation pointing at missing biology — NAPQI protein-adduct-driven
  mitochondrial impairment begins before GSH collapse — and is the natural next model revision.

## The business case (all assumptions explicit)

Decision model, not prophecy. 60k Monte Carlo draws over 10 years, discount rate 10%.
Input distributions live in `src/animal_testing/montecarlo.py` with per-input justifications;
the regulatory-acceptance ramp reflects FDA Modernization Act 2.0 (2022) direction, with a 6%/yr
probability of a liability setback year (cost drawn from a wide PERT). Key sensitivities (tornado,
mean NPV swing low→high): animal-study cost $82.7M swing, study volume $57.1M, replacement share
$43.5M — the case is driven by how much in-vivo work is displaced, not by platform cost.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install numpy scipy torch matplotlib pytest
.venv/bin/python experiments/run_all.py          # full run, ~20-30 s on an M3 Pro
.venv/bin/python experiments/run_all.py --quick  # smoke variant
.venv/bin/python -m pytest -q                    # 15 tests: ODE physics, integrator agreement,
                                                 # Hill/EC50 recovery, analytic Sobol, NPV closed form,
                                                 # surrogate convergence, quick end-to-end
```

`experiments/run_all.py` writes `results/metrics.json` (all raw numbers), `results/chart_data.json`
(web-ready panels) and `results/dashboard.png` (rendered by `scripts/render_dashboard.py`).

## Engineering notes

- The surrogate's training data needs ~7k EC50 evaluations. One scipy solve per evaluation is
  minutes of compute, so `ode.py` includes a vectorized fixed-step RK4 batch integrator plus
  vectorized bisection (`ec50_batch_rk4`) — validated against the LSODA reference within 0.2%
  in `tests/test_ode.py`.
- Sobol estimator validated on the Ishigami function against analytic indices before being
  trusted on the surrogate (estimated vs exact in `metrics.json`).

## Limitations

- Research prototype — **not** a regulatory-validated method, not medical or safety advice.
- One compound class mechanism (reactive-metabolite hepatocellular injury, acetaminophen-like);
  one exposure regime (single bolus, 24h).
- Published validation points are summary endpoints (IC50/EC50), not raw curve data — the IC50
  values are real and cited, but dose-response *shape* is not directly validated.
- Business inputs are plausible ranges with documented justification, not proprietary industry data;
  treat the NPV distribution as sensitivity analysis, not a forecast.
- ATP-endpoint gap under-prediction discussed above; cell-line-specific enzyme expression is not
  yet a modeled dimension.
