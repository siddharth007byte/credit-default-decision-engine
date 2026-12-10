"""SHAP TreeExplainer wrapper and plain-English Adverse Action reason codes."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import shap

REASON_MAP: Dict[str, str] = {
    "PAY_1": "Most recent payment delinquency status",
    "PAY_2": "Payment status 2 months ago",
    "PAY_3": "Payment status 3 months ago",
    "PAY_4": "Payment status 4 months ago",
    "PAY_5": "Payment status 5 months ago",
    "PAY_6": "Payment status 6 months ago",
    "CURRENT_LATE_STREAK": "Consecutive months of late payments",
    "LATE_MONTHS_COUNT": "Total late payment months (past 6m)",
    "SEVERE_LATE_COUNT": "Months 2+ cycles past due",
    "MAX_DELINQUENCY": "Worst delinquency severity (past 6m)",
    "DELINQUENCY_TREND": "Worsening recent payment trend",
    "LIMIT_BAL": "Credit limit level",
    "UTIL_1": "Current credit utilization ratio",
    "AVG_UTIL": "6-month average credit utilization",
    "MAX_UTIL": "Peak credit utilization (past 6m)",
    "UTIL_TREND": "Rising credit utilization trend",
    "OVER_LIMIT_MONTHS": "Months over credit limit",
    "PAY_BILL_RATIO_1": "Recent payment-to-bill ratio",
    "AVG_PAY_BILL_RATIO": "6-month average payment-to-bill ratio",
    "MIN_PAY_BILL_RATIO": "Lowest monthly payment-to-bill ratio",
    "TOTAL_PAY_TO_BILL_6M": "Cumulative 6-month payment-to-bill ratio",
    "ZERO_PAY_ON_BILL_MONTHS": "Months with zero payment on an open bill",
    "AVG_BILL_6M": "Average 6-month statement balance",
    "AVG_PAY_6M": "Average 6-month payment amount",
    "BILL_RANGE_TO_LIMIT": "Balance volatility relative to limit",
    "BILL_GROWTH_TO_LIMIT": "Balance growth relative to limit",
}


def reason_label(feature: str) -> str:
    """Map an internal model feature name to a human-readable reason."""
    if feature in REASON_MAP:
        return REASON_MAP[feature]
    if feature.startswith("BILL_AMT"):
        return f"Statement balance (month {feature[-1]})"
    if feature.startswith("PAY_AMT"):
        return f"Payment amount (month {feature[-1]})"
    return feature


def extract_positive_shap(raw_shap_values) -> np.ndarray:
    """Normalize SHAP output across SHAP versions to a 2D array (n_rows, n_features)."""
    if isinstance(raw_shap_values, list):
        arr = np.asarray(raw_shap_values[1], dtype=float)
    else:
        arr = np.asarray(raw_shap_values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


class RiskExplainer:
    """Generates top-k Adverse Action reason codes using ``shap.TreeExplainer``."""

    def __init__(self, model, features: List[str]) -> None:
        self.features = list(features)
        self.explainer = shap.TreeExplainer(model)

    def explain_row(self, featured_row: pd.DataFrame, top_k: int = 3) -> List[Dict[str, object]]:
        """Return the top-k risk-increasing drivers for a single-row DataFrame."""
        X = featured_row[self.features].iloc[[0]]
        sv = extract_positive_shap(self.explainer.shap_values(X))[0]
        order = np.argsort(sv)[::-1]

        reasons: List[Dict[str, object]] = []
        for idx in order[:top_k]:
            feat = self.features[int(idx)]
            reasons.append(
                {
                    "feature": feat,
                    "reason": reason_label(feat),
                    "value": float(X.iloc[0][feat]),
                    "shap_impact": float(sv[int(idx)]),
                    "direction": "Increases risk" if sv[int(idx)] >= 0 else "Reduces risk",
                }
            )
        return reasons
