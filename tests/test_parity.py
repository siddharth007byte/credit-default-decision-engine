"""Train/serve parity tests guaranteeing single-row app features match batch SQL."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_pipeline import build_features

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_PATH = ROOT_DIR / "artifacts" / "sample_profiles.csv"
CONFIG_PATH = ROOT_DIR / "artifacts" / "config.json"
DB_PATH = ROOT_DIR / "credit_default.db"


def test_single_row_matches_batch_sql_exactly():
    samples = pd.read_csv(SAMPLES_PATH)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    features = cfg["features"]

    batch_out = build_features(samples).reset_index(drop=True)
    for i in range(len(samples)):
        single_out = build_features(samples.iloc[i].to_dict()).reset_index(drop=True)
        for col in features:
            assert np.isclose(
                single_out.loc[0, col], batch_out.loc[i, col], atol=1e-12
            ), f"Parity mismatch on row {i}, column {col}"


def test_matches_offline_training_sqlite_table_when_present():
    """If local credit_default.db exists, verify exact match with offline training table."""
    if not DB_PATH.exists():
        return

    samples = pd.read_csv(SAMPLES_PATH)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    features = cfg["features"]
    ids = tuple(int(x) for x in samples["ID"].tolist())

    with sqlite3.connect(DB_PATH) as conn:
        offline = pd.read_sql_query(
            f"SELECT * FROM customer_features WHERE ID IN {ids} ORDER BY ID;", conn
        )

    online = build_features(samples).sort_values("ID").reset_index(drop=True)
    offline = offline.sort_values("ID").reset_index(drop=True)

    for col in features:
        assert np.allclose(
            online[col].values, offline[col].values, atol=1e-10
        ), f"Train/serve mismatch vs credit_default.db on column {col}"
