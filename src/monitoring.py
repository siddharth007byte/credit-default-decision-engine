"""Population Stability Index (PSI) drift monitoring utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REF_PATH = ROOT_DIR / "artifacts" / "reference_dist.json"


def load_reference_distributions(path: Path = DEFAULT_REF_PATH) -> Dict[str, Any]:
    """Load training-set bin edges and expected proportions for PSI monitoring."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def psi_status(psi_value: float) -> str:
    """Standard credit-risk PSI governance bands."""
    if psi_value < 0.10:
        return "Stable"
    if psi_value < 0.25:
        return "Watch"
    return "Alert"


def calculate_psi(
    actual_values: Sequence[float],
    edges: Sequence[float],
    expected_props: Sequence[float],
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index against reference bins."""
    vals = np.asarray(actual_values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return 0.0

    counts, _ = np.histogram(vals, bins=np.asarray(edges, dtype=float))
    actual_props = counts / max(counts.sum(), 1)

    exp = np.clip(np.asarray(expected_props, dtype=float), eps, None)
    act = np.clip(actual_props, eps, None)
    exp = exp / exp.sum()
    act = act / act.sum()

    return float(np.sum((act - exp) * np.log(act / exp)))


def compute_psi_report(
    scored_df: pd.DataFrame,
    ref_dist: Dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Return a PSI monitoring table across model score and key input features."""
    ref = load_reference_distributions() if ref_dist is None else ref_dist
    rows = []
    for col, spec in ref.items():
        if col not in scored_df.columns:
            continue
        psi = calculate_psi(
            scored_df[col].values,
            edges=spec["edges"],
            expected_props=spec["expected_props"],
        )
        rows.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "status": psi_status(psi),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
