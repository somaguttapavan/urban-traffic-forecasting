"""Phase 4 regression: improvement percentages must use same-horizon baselines."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.compare_models import improvement_vs_persistence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads(
    (PROJECT_ROOT / "results" / "evaluation" / "metrics.json").read_text(encoding="utf-8")
)


def test_improvement_uses_same_horizon_persistence_baseline():
    """A fixed 30-min reference for both horizons misreports +60-min results."""
    summary = METRICS["comparison"]["summary"]
    computed = improvement_vs_persistence(summary)

    expected_30 = (
        (summary["persistence"]["30_min"]["mae"] - summary["lstm"]["30_min"]["mae"])
        / summary["persistence"]["30_min"]["mae"]
        * 100
    )
    expected_60 = (
        (summary["persistence"]["60_min"]["mae"] - summary["lstm"]["60_min"]["mae"])
        / summary["persistence"]["60_min"]["mae"]
        * 100
    )
    assert computed["30_min"]["mae"] == round(expected_30, 4)
    assert computed["60_min"]["mae"] == round(expected_60, 4)


def test_stored_metrics_match_recomputation():
    stored = METRICS["comparison"]["lstm_vs_persistence_improvement_pct"]
    assert stored == improvement_vs_persistence(METRICS["comparison"]["summary"])
    # The stored +60-min MAE improvement must NOT be the buggy -27.2777% value.
    assert stored["60_min"]["mae"] != -27.2777


def test_outperforms_persistence_flags_match_raw_mae():
    flags = METRICS["comparison"]["outperforms_persistence"]
    summary = METRICS["comparison"]["summary"]
    for horizon in ("30_min", "60_min"):
        assert flags[horizon] == (
            summary["lstm"][horizon]["mae"] < summary["persistence"][horizon]["mae"]
        )
