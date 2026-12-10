"""End-to-end experiment runner.

  python experiments/run_all.py [--quick] [--seed N]

Writes results/metrics.json, results/chart_data.json and renders
results/dashboard.png (via scripts/render_dashboard.py).
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from animal_testing import (  # noqa: E402
    BusinessConfig,
    CellParams,
    Exposure,
    INPUTS,
    PUBLISHED,
    SurrogateConfig,
    by_assay,
    dose_response,
    ec50,
    fit_to_lc50,
    generate_dataset,
    ishigami,
    ishigami_exact,
    predict_log10_ec50,
    run_monte_carlo,
    saltelli,
    simulate,
    speedup_vs_ode,
    tornado,
    train_surrogate,
)
from animal_testing import charts  # noqa: E402
from animal_testing.ode import ec50_batch_rk4  # noqa: E402
from animal_testing.params import BusinessConfig as BC  # noqa: E402
from animal_testing.surrogate import VARY_NAMES, unit_to_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("run_all")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small fast run for smoke tests")
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args()
    t_start = time.time()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    # ---------------------------------------------------- 1. fit to reference
    target = by_assay("lorincz2021-hepg2-2d-mtt")
    log.info("fitting model to %s (LC50 %.2f mM)", target.assay, target.value_mm)
    fit = fit_to_lc50(target)
    p = fit.params
    log.info("fit converged: simulated %.3f mM (rel err %.2f%%)", fit.simulated_value_mm, 100 * fit.rel_error)

    # validation against held-out published endpoints
    validation = []
    for ep in PUBLISHED:
        try:
            sim = ec50(ep.hours, p, ep.endpoint, cell=ep.cell)
            validation.append({
                "assay": ep.assay, "endpoint": ep.endpoint, "hours": ep.hours,
                "published_mm": ep.value_mm, "simulated_mm": round(sim, 4),
                "ratio": round(sim / ep.value_mm, 3),
                "role": "fit-target" if ep.assay == target.assay else "held-out",
            })
        except RuntimeError as e:
            validation.append({"assay": ep.assay, "error": str(e)})

    # dose-response curves for panel (a)
    concs = np.logspace(-2, 2.1, 60)
    dr_v = dose_response(concs, 24.0, p, "viability")
    dr_a = dose_response(concs, 24.0, p, "atp")
    hill_note = {}
    log.info("dose-response computed")

    # trajectories for panel (b)
    doses = [5.0, 10.0, 20.0]
    traj_series = []
    traj_metrics = {}
    for dose in doses:
        tr = simulate(Exposure(dose, 24.0), p, n_points=49)
        traj_series.append((f"viability {dose:g} mM", tr.t_hours, tr.viability, False))
        traj_series.append((f"GSH {dose:g} mM", tr.t_hours, tr.col("g"), True))
        traj_metrics[f"dose_{dose:g}"] = {
            "final_viability": round(float(tr.viability[-1]), 4),
            "min_gsh": round(float(tr.col("g").min()), 4),
            "gsh_nadir_h": round(float(tr.t_hours[np.argmin(tr.col("g"))]), 2),
            "final_damage": round(float(tr.col("r")[-1]), 4),
        }

    # ---------------------------------------------------- 2. surrogate + sobol
    if args.quick:
        scfg = SurrogateConfig(n_train=700, n_test=200, epochs=80)
    else:
        scfg = SurrogateConfig()
    log.info("generating surrogate dataset (%d train, %d test)", scfg.n_train, scfg.n_test)
    Utr, ytr = generate_dataset(scfg.n_train, p, seed=args.seed)
    Ute, yte = generate_dataset(scfg.n_test, p, seed=args.seed + 1)
    log.info("training surrogate")
    sres = train_surrogate(Utr, ytr, Ute, yte, scfg)
    pred = predict_log10_ec50(sres.model, Ute)
    speed = speedup_vs_ode(sres.model, p, n=30 if args.quick else 40)
    log.info("surrogate test R^2 %.4f, speedup %.0fx", sres.test_r2, speed["speedup"])

    # sobol on surrogate (validated on ishigami first)
    n_sobol = 2048 if args.quick else 16384
    ish = saltelli(ishigami, 3, min(n_sobol, 8192), seed=5)
    ish_exact_f, ish_exact_t = ishigami_exact()
    sob = saltelli(lambda X: predict_log10_ec50(sres.model, X), 9, n_sobol, seed=6)
    sobol_rows = [
        {"param": nm, "first_order": round(float(s), 4), "total_order": round(float(t), 4)}
        for nm, s, t in zip(VARY_NAMES, sob.first_order, sob.total_order)
    ]
    sobol_rows.sort(key=lambda r: -r["total_order"])

    # surrogate vs published reference: EC50 at the fitted baseline point
    u_base = np.array([[0.5] * 9])  # mid-unit = baseline params approximately
    base_pred = float(predict_log10_ec50(sres.model, u_base)[0])

    # ---------------------------------------------------- 3. business case
    if args.quick:
        bcfg = BC(n_draws=4000, inputs=INPUTS)
    else:
        bcfg = BusinessConfig(inputs=INPUTS)
    log.info("running monte carlo (%d draws)", bcfg.n_draws)
    mc = run_monte_carlo(bcfg)
    torn = tornado(BC(n_draws=1500 if args.quick else 4000, inputs=INPUTS))
    log.info("npv median %.1f p5 %.1f p95 %.1f P(>0) %.3f", mc.median, mc.p5, mc.p95, mc.p_positive)

    # ---------------------------------------------------- assemble outputs
    hist_counts, hist_edges = np.histogram(mc.npv, bins=40)
    years = np.arange(1, bcfg.years + 1)
    cum = np.cumsum(mc.cashflows, axis=1)
    med = np.median(cum, axis=0)
    p10 = np.percentile(cum, 10, axis=0)
    p90 = np.percentile(cum, 90, axis=0)

    # cap trajectory series: sample every other point for web payload size
    def thin(t, y):
        idx = np.arange(0, len(t), 2)
        return t[idx], y[idx]

    traj_thinned = []
    for label, t, arr, dashed in traj_series:
        tt, yy = thin(np.asarray(t), np.asarray(arr))
        traj_thinned.append((label, tt, yy, dashed))

    pub_points = [
        ("published LC50 10 mM — Lorincz 2021 (MTT, HepG2)", 10.0, "viability"),
        ("published IC50 14.95 mM — Kim 2024 (HepG2)", 14.95, "viability"),
        ("published IC50 7.11 mM — Kim 2024 (HepaRG)", 7.11, "viability"),
        ("published EC50 0.594 mM — ChEMBL ATP 24h (HepG2)", 0.594, "atp"),
    ]

    tornado_display = dict([
        ("cost_animal_study", "animal study cost"),
        ("replacement_share_mid", "replacement share"),
        ("time_saving_value_yr", "time-saving value"),
        ("cost_insilico_study", "in-silico study cost"),
        ("implementation_cost", "implementation"),
        ("validation_cost", "validation"),
        ("maintenance_cost_yr", "maintenance/yr"),
        ("liability_cost", "liability event"),
        ("n_studies_yr", "studies per year"),
    ])
    torn_disp = [{**r, "input": tornado_display.get(r["input"], r["input"])} for r in torn[:8]]
    panels = [
        charts.panel_dose_response(np.log10(concs), dr_v, dr_a, pub_points),
        charts.panel_trajectories(traj_thinned),
        charts.panel_surrogate(yte[:60], pred[:60], sres.test_r2),
        charts.panel_npv(hist_edges, hist_counts, mc.p5, mc.median, mc.p95),
        charts.panel_tornado(torn_disp),
        charts.panel_cashflow(years, med, p10, p90),
    ]
    chart_data = {
        "project": "animal-testing",
        "title": "Computational Alternatives to Animal Testing",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "panels": panels,
    }

    metrics = {
        "project": "animal-testing",
        "generated_at": chart_data["generated_at"],
        "quick_mode": args.quick,
        "seed": args.seed,
        "wall_time_s": round(time.time() - t_start, 1),
        "hardware": platform.platform() + " / " + platform.processor(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "fit": {
            "target_assay": fit.target_assay,
            "target_mm": fit.target_value_mm,
            "simulated_mm": fit.simulated_value_mm,
            "rel_error": fit.rel_error,
            "fitted_params": {n: getattr(p, n) for n in fit.fitted_names},
        },
        "validation": validation,
        "trajectory_metrics": traj_metrics,
        "hill_note": hill_note,
        "surrogate": {
            "n_train": scfg.n_train, "n_test": scfg.n_test,
            "test_r2": sres.test_r2, "test_mae_log10": sres.test_mae_log10,
            "train_loss_curve": list(sres.train_loss_curve),
            "speedup": speed,
            "baseline_pred_log10_ec50": base_pred,
        },
        "sobol": {
            "n_base_samples": sob.n_base_samples,
            "indices": sobol_rows,
            "ishigami_check": {
                "estimated_first": [round(float(x), 4) for x in ish.first_order],
                "estimated_total": [round(float(x), 4) for x in ish.total_order],
                "exact_first": [round(float(x), 4) for x in ish_exact_f],
                "exact_total": [round(float(x), 4) for x in ish_exact_t],
            },
        },
        "business": {
            "n_draws": bcfg.n_draws,
            "npv_p5": mc.p5, "npv_median": mc.median, "npv_p95": mc.p95,
            "p_positive": mc.p_positive,
            "breakeven_year_median": mc.breakeven_year_median,
            "frac_breakeven": mc.frac_breakeven,
            "inputs": [
                {"name": d.name, "unit": d.unit, "kind": d.kind, "lo": d.lo, "mode": d.mode,
                 "hi": d.hi, "justification": d.justification}
                for d in INPUTS
            ],
            "tornado": torn,
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "chart_data.json").write_text(json.dumps(chart_data, indent=2))
    log.info("wrote %s and %s (wall %.1fs)", out / "metrics.json", out / "chart_data.json", time.time() - t_start)

    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "render_dashboard.py")],
        cwd=ROOT, capture_output=True, text=True,
    )
    if r.returncode != 0:
        log.error("render failed: %s", r.stderr[-2000:])
        sys.exit(1)
    log.info("dashboard rendered")


if __name__ == "__main__":
    main()
