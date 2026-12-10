"""Tests for decision policy monotonicity, model scoring, and PSI monitoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.decision_engine import (
    CreditDecisionEngine,
    compute_policy_thresholds,
    decide_tier,
    expected_economic_loss,
)
from src.feature_pipeline import build_features
from src.monitoring import calculate_psi, compute_psi_report, load_reference_distributions, psi_status

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_PATH = ROOT_DIR / "artifacts" / "sample_profiles.csv"

TIER_RANK = {"Approve": 0, "Review": 1, "Decline": 2}


def test_policy_monotonicity_higher_risk_never_more_lenient():
    _, t_app, t_dec = compute_policy_thresholds(lgd=0.70, margin=0.12)
    probs = np.linspace(0.0, 1.0, 1001)
    ranks = [TIER_RANK[decide_tier(float(p), t_app, t_dec)] for p in probs]
    assert all(a <= b for a, b in zip(ranks, ranks[1:]))


def test_higher_lgd_lowers_cutoff():
    t_low_lgd, _, _ = compute_policy_thresholds(lgd=0.50, margin=0.12)
    t_high_lgd, _, _ = compute_policy_thresholds(lgd=0.90, margin=0.12)
    assert t_high_lgd < t_low_lgd


def test_engine_scores_sample_profiles_and_preserves_risk_order():
    samples = pd.read_csv(SAMPLES_PATH)
    featured = build_features(samples)
    engine = CreditDecisionEngine()
    scored = engine.score_features(featured)

    assert len(scored) == len(samples)
    assert scored["prob_cal"].between(0.0, 1.0).all()
    # Low-risk preset should be strictly safer than severe-delinquency preset
    assert scored.loc[0, "prob_cal"] < scored.loc[4, "prob_cal"]
    assert scored.loc[0, "decision_tier"] == "Approve"
    assert scored.loc[4, "decision_tier"] == "Decline"


def test_expected_loss_policy_beats_approve_all():
    probs = np.array([0.05, 0.10, 0.25, 0.60, 0.85])
    ead = np.array([20000, 30000, 40000, 50000, 60000], dtype=float)
    res = expected_economic_loss(probs, ead, threshold=0.135, lgd=0.70, margin=0.12)
    assert res["expected_loss_policy"] < res["expected_loss_approve_all"]
    assert res["expected_loss_reduction_pct"] > 0


def test_psi_stable_vs_shifted_distribution():
    ref = load_reference_distributions()
    spec = ref["UTIL_1"]
    rng = np.random.default_rng(42)

    # Identical distribution -> very low PSI
    low_vals = np.repeat(
        np.linspace(0.02, 0.95, 10), 100
    )  # broadly spread across deciles
    psi_ok = calculate_psi(low_vals, spec["edges"], spec["expected_props"])

    # Severely stressed population (everyone maxed out at 120% utilization)
    stressed = np.full(1000, 1.2) + rng.normal(0, 0.01, 1000)
    psi_high = calculate_psi(stressed, spec["edges"], spec["expected_props"])

    assert psi_high > psi_ok
    assert psi_status(psi_high) == "Alert"

    # Full report runs cleanly on scored sample profiles
    samples = pd.read_csv(SAMPLES_PATH)
    scored = CreditDecisionEngine().score_features(build_features(samples))
    report = compute_psi_report(scored, ref)
    assert not report.empty
    assert set(["feature", "psi", "status"]).issubset(report.columns)
