"""SQLite-backed feature engineering pipeline.

Executes ``sql/features.sql`` inside an in-memory SQLite database so that
single-customer app inference, batch scoring, and offline training share the
exact same SQL transformation logic (guaranteed train/serve parity).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Mapping, Union

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SQL_PATH = ROOT_DIR / "sql" / "features.sql"

RAW_INPUT_COLUMNS = [
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_1",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    "DEFAULT_FLAG",
]

REQUIRED_SCORING_COLUMNS = [
    c for c in RAW_INPUT_COLUMNS if c not in ("ID", "DEFAULT_FLAG")
]


def load_feature_sql(sql_path: Path = DEFAULT_SQL_PATH) -> str:
    """Read the canonical SQLite feature query from disk."""
    return Path(sql_path).read_text(encoding="utf-8")


def prepare_raw_dataframe(
    records: Union[pd.DataFrame, Mapping[str, float]],
) -> pd.DataFrame:
    """Normalize raw customer record(s) to match the ``raw_customers`` schema."""
    if isinstance(records, Mapping):
        df = pd.DataFrame([dict(records)])
    else:
        df = records.copy()

    # Support Kaggle/UCI alternate column names
    rename_map = {
        "PAY_0": "PAY_1",
        "default payment next month": "DEFAULT_FLAG",
        "DEFAULT": "DEFAULT_FLAG",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Fill audit-only defaults if omitted during inference
    for col, default_val in [
        ("SEX", 2),
        ("EDUCATION", 2),
        ("MARRIAGE", 2),
        ("AGE", 35),
    ]:
        if col not in df.columns:
            df[col] = default_val

    if "ID" not in df.columns:
        df.insert(0, "ID", range(1, len(df) + 1))
    if "DEFAULT_FLAG" not in df.columns:
        df["DEFAULT_FLAG"] = 0

    missing = [c for c in REQUIRED_SCORING_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required raw columns: {missing}")

    # Clean undocumented UCI category codes identically to Phase 1
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    return df[RAW_INPUT_COLUMNS]


def build_features(
    records: Union[pd.DataFrame, Mapping[str, float]],
    sql_path: Path = DEFAULT_SQL_PATH,
) -> pd.DataFrame:
    """Run ``sql/features.sql`` on raw customer record(s) via in-memory SQLite."""
    raw_df = prepare_raw_dataframe(records)
    sql = load_feature_sql(sql_path)

    with sqlite3.connect(":memory:") as conn:
        raw_df.to_sql("raw_customers", conn, if_exists="replace", index=False)
        featured = pd.read_sql_query(sql, conn)

    return featured
