"""Assemble the 6-panel chart_data.json payload from computed results."""

from __future__ import annotations

import numpy as np


def _r(v, n=4):
    return round(float(v), n)


def panel_dose_response(concs_log, model_viab, model_atp, published_points):
    """(a) simulated viability/ATP curves with published EC50 values overlaid."""
    series = [
        {"name": "model viability (24h)", "x": [_r(c, 3) for c in concs_log], "y": [_r(v, 4) for v in model_viab]},
        {"name": "model ATP (24h)", "x": [_r(c, 3) for c in concs_log], "y": [_r(v, 4) for v in model_atp]},
    ]
    for label, x_mm, endpoint in published_points:
        series.append({
            "name": label,
            "x": [_r(float(np.log10(x_mm)), 3)],
            "y": [0.5],
        })
    return {
        "kind": "line",
        "title": "(a) Simulated dose-response vs published in-vitro endpoints",
        "x_label": "log10 acetaminophen concentration (mM)",
        "y_label": "Endpoint (fraction of control)",
        "series": series,
    }


def panel_trajectories(trajs):
    """(b) viability + GSH trajectories at several doses."""
    series = []
    for label, t, arr, dashed in trajs:
        series.append({
            "name": label,
            "x": [_r(x, 2) for x in t],
            "y": [_r(y, 4) for y in arr],
            **({"dashed": True} if dashed else {}),
        })
    return {
        "kind": "line",
        "title": "(b) Cell-state trajectories under exposure",
        "x_label": "Exposure time (h)",
        "y_label": "Fraction of baseline",
        "series": series,
    }


def panel_surrogate(x_true, y_pred, r2):
    pts = [
        {"x": _r(x, 4), "y": _r(y, 4)}
        for x, y in zip(x_true, y_pred)
    ]
    return {
        "kind": "scatter",
        "title": f"(c) Neural surrogate vs mechanistic simulator, held-out (R^2 = {r2:.3f})",
        "x_label": "Simulator log10 EC50 (mM)",
        "y_label": "Surrogate log10 EC50 (mM)",
        "points": pts,
    }


def panel_npv(bin_edges, counts, p5, median, p95):
    return {
        "kind": "dist",
        "title": "(d) 10-year NPV distribution of in-silico adoption (60k draws)",
        "x_label": "10-year NPV ($M)",
        "y_label": "Frequency",
        "bin_edges": [_r(b, 2) for b in bin_edges],
        "counts": [int(c) for c in counts],
        "markers": [
            {"x": _r(p5, 2), "label": "p5"},
            {"x": _r(median, 2), "label": "median"},
            {"x": _r(p95, 2), "label": "p95"},
        ],
    }


def panel_tornado(rows):
    groups = [r["input"] for r in rows]
    return {
        "kind": "bar",
        "title": "(e) Tornado sensitivity of NPV to business inputs",
        "x_label": "Input (varied low -> high, others at mode)",
        "y_label": "Mean NPV ($M)",
        "groups": groups,
        "series": [
            {"name": "input at low end", "values": [_r(r["npv_at_lo"], 2) for r in rows]},
            {"name": "input at high end", "values": [_r(r["npv_at_hi"], 2) for r in rows]},
        ],
    }


def panel_cashflow(years, med, p10, p90):
    xs = [int(y) for y in years]
    return {
        "kind": "line",
        "title": "(f) Cumulative discounted cash flow (percentiles across draws)",
        "x_label": "Year",
        "y_label": "Cumulative cash flow ($M)",
        "series": [
            {"name": "median", "x": xs, "y": [_r(v, 2) for v in med]},
            {"name": "p10", "x": xs, "y": [_r(v, 2) for v in p10], "dashed": True},
            {"name": "p90", "x": xs, "y": [_r(v, 2) for v in p90], "dashed": True},
        ],
    }
