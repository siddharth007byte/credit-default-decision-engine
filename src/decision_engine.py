"""Calibration, exposure-weighted expected loss, and 3-tier lending policy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = ROOT_DIR / "artifacts"


def to_logit(probs: np.ndarray) -> np.ndarray:
    """Convert probabilities in (0, 1) to log-odds for Platt scaling."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


def compute_ead(
    bill_amt1: np.ndarray,
    limit_bal: np.ndarray,
    ccf: float = 0.25,
    floor: float = 1000.0,
) -> np.ndarray:
    """Exposure at Default: current balance + CCF * undrawn limit, with floor."""
    bill = np.maximum(np.asarray(bill_amt1, dtype=float), 0.0)
    limit = np.maximum(np.asarray(limit_bal, dtype=float), 0.0)
    undrawn = np.maximum(limit - bill, 0.0)
    return np.maximum(bill + ccf * undrawn, floor)


def compute_policy_thresholds(
    lgd: float = 0.70,
    margin: float = 0.12,
    base_lgd: float = 0.70,
    base_margin: float = 0.12,
    base_optimal: float = 0.135,
) -> Tuple[float, float, float]:
    """Return ``(t_optimal, t_approve_max, t_decline_min)`` for given cost ratios.

    At the default assumptions ``(0.70, 0.12)``, returns the exact empirical
    train-OOF optimum (``0.135``). When policy sliders change, scales smoothly
    using the Bayes-optimal cutoff ``margin / (margin + lgd)``.
    """
    if np.isclose(lgd, base_lgd) and np.isclose(margin, base_margin):
        t_opt = base_optimal
    else:
        t_opt = float(np.clip(margin / (margin + lgd), 0.03, 0.75))

    t_approve = round(max(0.03, t_opt * 0.75), 3)
    t_decline = round(min(0.85, t_opt * 1.75), 3)
    return round(t_opt, 3), t_approve, t_decline


def decide_tier(prob_cal: float, t_approve: float, t_decline: float) -> str:
    """Map calibrated default probability to Approve / Review / Decline."""
    if prob_cal < t_approve:
        return "Approve"
    if prob_cal < t_decline:
        return "Review"
    return "Decline"


def decide_tiers_vectorized(
    probs_cal: np.ndarray, t_approve: float, t_decline: float
) -> np.ndarray:
    """Vectorized 3-tier decision mapping."""
    p = np.asarray(probs_cal, dtype=float)
    return np.where(p < t_approve, "Approve", np.where(p < t_decline, "Review", "Decline"))


def expected_economic_loss(
    probs_cal: np.ndarray,
    ead: np.ndarray,
    threshold: float,
    lgd: float = 0.70,
    margin: float = 0.12,
) -> Dict[str, float]:
    """Expected economic loss under a binary threshold vs. Approve-All baseline."""
    p = np.asarray(probs_cal, dtype=float)
    e = np.asarray(ead, dtype=float)
    decline = p >= threshold
    approve = ~decline

    # Expected loss if approved = p * LGD * EAD; opportunity cost if declined = (1-p) * margin * EAD
    loss_policy = float(
        np.sum(p[approve] * lgd * e[approve])
        + np.sum((1.0 - p[decline]) * margin * e[decline])
    )
    loss_approve_all = float(np.sum(p * lgd * e))
    reduction_pct = (
        (loss_approve_all - loss_policy) / loss_approve_all * 100.0
        if loss_approve_all > 0
        else 0.0
    )
    return {
        "expected_loss_policy": loss_policy,
        "expected_loss_approve_all": loss_approve_all,
        "expected_loss_reduction_pct": reduction_pct,
    }


class CreditDecisionEngine:
    """Loads frozen model, calibrator, and policy config for scoring."""

    def __init__(self, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.config: Dict[str, Any] = json.loads(
            (self.artifacts_dir / "config.json").read_text(encoding="utf-8")
        )
        self.model = joblib.load(self.artifacts_dir / "lgbm_model.joblib")
        self.calibrator = joblib.load(self.artifacts_dir / "calibrator.joblib")
        self.features = list(self.config["features"])
        self.calibrator_type = self.config["calibrator_type"]
        self.base_lgd = float(self.config["cost_assumptions"]["lgd"])
        self.base_margin = float(self.config["cost_assumptions"]["margin"])
        self.ccf = float(self.config["cost_assumptions"]["ccf"])
        self.base_optimal = float(self.config["thresholds"]["optimal_binary"])

    def calibrate(self, raw_probs: np.ndarray) -> np.ndarray:
        """Apply frozen calibrator to raw LightGBM probabilities."""
        raw = np.asarray(raw_probs, dtype=float)
        if self.calibrator_type == "platt":
            return self.calibrator.predict_proba(to_logit(raw))[:, 1]
        return np.asarray(self.calibrator.predict(raw), dtype=float)

    def score_features(
        self,
        featured_df: pd.DataFrame,
        lgd: float | None = None,
        margin: float | None = None,
    ) -> pd.DataFrame:
        """Score engineered features and attach calibrated PD, EAD, and decisions."""
        lgd_val = self.base_lgd if lgd is None else float(lgd)
        margin_val = self.base_margin if margin is None else float(margin)
        t_opt, t_approve, t_decline = compute_policy_thresholds(
            lgd=lgd_val,
            margin=margin_val,
            base_lgd=self.base_lgd,
            base_margin=self.base_margin,
            base_optimal=self.base_optimal,
        )

        X = featured_df[self.features]
        raw_p = self.model.predict_proba(X)[:, 1]
        cal_p = self.calibrate(raw_p)
        ead = compute_ead(
            featured_df["BILL_AMT1"].values,
            featured_df["LIMIT_BAL"].values,
            ccf=self.ccf,
        )

        out = featured_df.copy()
        out["prob_raw"] = raw_p
        out["prob_cal"] = cal_p
        out["ead"] = ead
        out["expected_default_loss"] = cal_p * lgd_val * ead
        out["decision_binary"] = np.where(cal_p >= t_opt, "Decline", "Approve")
        out["decision_tier"] = decide_tiers_vectorized(cal_p, t_approve, t_decline)
        return out
