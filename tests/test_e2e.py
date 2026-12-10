"""End-to-end smoke test of the quick experiment run."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_all_quick(tmp_path):
    r = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "run_all.py"), "--quick"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    charts = json.loads((ROOT / "results" / "chart_data.json").read_text())
    assert len(charts["panels"]) == 6
    assert metrics["fit"]["simulated_mm"] > 0
    assert metrics["surrogate"]["test_r2"] > 0.5
    assert 0.0 <= metrics["business"]["p_positive"] <= 1.0
    assert (ROOT / "results" / "dashboard.png").stat().st_size > 50_000
