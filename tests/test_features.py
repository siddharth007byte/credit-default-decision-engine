"""Unit tests for SQLite feature engineering edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from src.feature_pipeline import build_features


def _base_customer(**overrides):
    row = {
        "LIMIT_BAL": 100000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 35,
        "PAY_1": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 20000,
        "BILL_AMT2": 20000,
        "BILL_AMT3": 20000,
        "BILL_AMT4": 20000,
        "BILL_AMT5": 20000,
        "BILL_AMT6": 20000,
        "PAY_AMT1": 5000,
        "PAY_AMT2": 5000,
        "PAY_AMT3": 5000,
        "PAY_AMT4": 5000,
        "PAY_AMT5": 5000,
        "PAY_AMT6": 5000,
    }
    row.update(overrides)
    return row


def test_zero_and_negative_bills_no_nulls():
    df = build_features(
        _base_customer(
            BILL_AMT1=0,
            BILL_AMT2=-500,
            BILL_AMT3=0,
            BILL_AMT4=0,
            BILL_AMT5=0,
            BILL_AMT6=0,
            PAY_AMT1=0,
            PAY_AMT2=0,
        )
    )
    assert df.isna().sum().sum() == 0
    assert df.loc[0, "PAY_BILL_RATIO_1"] == pytest.approx(1.0)
    assert df.loc[0, "TOTAL_PAY_TO_BILL_6M"] == pytest.approx(1.0)
    assert df.loc[0, "ZERO_PAY_ON_BILL_MONTHS"] == 0


def test_late_streak_and_severity_counts():
    df = build_features(
        _base_customer(PAY_1=2, PAY_2=2, PAY_3=1, PAY_4=0, PAY_5=2, PAY_6=0)
    )
    assert df.loc[0, "CURRENT_LATE_STREAK"] == 3
    assert df.loc[0, "LATE_MONTHS_COUNT"] == 4
    assert df.loc[0, "SEVERE_LATE_COUNT"] == 3
    assert df.loc[0, "MAX_DELINQUENCY"] == 2


def test_all_paid_on_time_customer():
    df = build_features(
        _base_customer(PAY_1=-1, PAY_2=-1, PAY_3=-1, PAY_4=-1, PAY_5=-1, PAY_6=-1)
    )
    assert df.loc[0, "CURRENT_LATE_STREAK"] == 0
    assert df.loc[0, "LATE_MONTHS_COUNT"] == 0
    assert df.loc[0, "SEVERE_LATE_COUNT"] == 0


def test_over_limit_and_undocumented_codes_cleaned():
    df = build_features(
        _base_customer(
            LIMIT_BAL=10000,
            BILL_AMT1=15000,
            BILL_AMT2=12000,
            EDUCATION=6,
            MARRIAGE=0,
        )
    )
    assert df.loc[0, "UTIL_1"] == pytest.approx(1.5)
    assert df.loc[0, "OVER_LIMIT_MONTHS"] == 6
    assert df.loc[0, "EDUCATION"] == 4
    assert df.loc[0, "MARRIAGE"] == 3


def test_pay_bill_ratio_capped_at_two():
    df = build_features(_base_customer(BILL_AMT2=100, PAY_AMT1=50000))
    assert np.isclose(df.loc[0, "PAY_BILL_RATIO_1"], 2.0)
