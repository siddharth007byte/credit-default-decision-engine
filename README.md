# Credit Card Default Risk & Decision Engine

[![CI](https://github.com/siddharth007byte/credit-default-decision-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/siddharth007byte/credit-default-decision-engine/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-default-decision-engine.streamlit.app/)

**Live Demo:** https://credit-default-decision-engine.streamlit.app/

An end-to-end credit decisioning system built on 30,000 credit card accounts (UCI Credit Default): **SQLite SQL feature pipeline → calibrated LightGBM risk model → exposure-weighted Approve / Review / Decline policy → SHAP Adverse Action reason codes → fair-lending audit → PSI drift monitoring → tested Streamlit app.**

---

## System Architecture

```text
Raw Borrower Data ─▶ SQLite (sql/features.sql) ─▶ Tuned LightGBM (38 features, no protected attrs)
                                                        │
                     ┌──────────────────────────────────┴──────────────────────────────────┐
                     ▼                                                                     ▼
       Platt Calibration (Brier 0.1347)                                         SHAP TreeExplainer
                     │                                                                     │
                     ▼                                                                     ▼
   Exposure-Weighted Policy (PD × LGD × EAD)                               Top-3 Adverse Action Reasons
    Approve < 10.1% | Review 10.1–23.6% | Decline ≥ 23.6%                                  │
                     │                                                                     │
                     └──────────────────────────▶ Streamlit App + PSI Drift Monitor ◀──────┘
```

---

## Key Results (Locked Holdout, n = 6,000, 95% Bootstrap CI)

All modeling, tuning, calibration, and thresholding were frozen on the 24,000-row train split; the 6,000-row holdout was evaluated once.

| Metric | Holdout Estimate | 95% Bootstrap CI | Notes |
|---|---:|---:|---|
| **ROC-AUC** | **0.7783** | [0.7644, 0.7933] | Trained without `SEX`, `AGE`, `MARRIAGE`, `EDUCATION` |
| **PR-AUC (Average Precision)** | **0.5620** | [0.5342, 0.5924] | Matches 5-fold CV (0.5637); baseline = 0.2212 |
| **KS Statistic** | **0.4302** | [0.4043, 0.4605] | Standard consumer-credit separation metric |
| **Brier Score (raw → Platt)** | **0.1785 → 0.1347** | [0.1286, 0.1406] | ECE reduced from 0.1901 → 0.0091 on OOF (0.0112 holdout) |
| **Expected Loss Reduction vs. Approve-All** | **51.75%** | [47.45%, 55.93%] | Base: LGD 70%, Margin 12%, CCF 25% |
| **Expected Loss Reduction vs. 0.50 Cutoff** | **25.12%** | [18.79%, 30.99%] | Optimal binary cutoff = 0.135 |
| **25-Scenario Cost Sensitivity** | **36.7% – 74.0%** | Positive in **25 / 25** | LGD 50–90% × Net Margin 6–18% |

### 5-Fold Stratified CV Benchmark & SQL Feature Ablation (Train Split, n = 24,000)

| Model | ROC-AUC (mean ± std) | PR-AUC (mean ± std) | KS (mean ± std) |
|---|---:|---:|---:|
| **LightGBM tuned (raw + SQL)** | **0.7860 ± 0.0063** | **0.5637 ± 0.0085** | 0.4368 ± 0.0100 |
| Random Forest (raw + SQL) | 0.7860 ± 0.0071 | 0.5587 ± 0.0102 | **0.4398 ± 0.0164** |
| LightGBM base (raw + SQL) | 0.7813 ± 0.0071 | 0.5576 ± 0.0098 | 0.4342 ± 0.0145 |
| LightGBM base (raw only) | 0.7797 ± 0.0060 | 0.5550 ± 0.0115 | 0.4342 ± 0.0094 |
| Logistic Regression (raw + SQL) | 0.7731 ± 0.0122 | 0.5276 ± 0.0178 | 0.4275 ± 0.0176 |
| Logistic Regression (raw only) | 0.7489 ± 0.0114 | 0.4996 ± 0.0158 | 0.4041 ± 0.0116 |

- **SQL Ablation:** Adding 19 SQL-engineered features (`sql/features.sql`) lifted Logistic Regression by **+0.0242 ROC-AUC / +0.0280 PR-AUC** (5/5 folds) and LightGBM by **+0.0016 ROC-AUC / +0.0025 PR-AUC** (4/5 folds). Five of the top 10 global SHAP drivers (`MAX_DELINQUENCY`, `SEVERE_LATE_COUNT`, `LATE_MONTHS_COUNT`, `CURRENT_LATE_STREAK`, `UTIL_1`) are SQL features.

---

## Visual Summary

| Calibration & Reliability | 25-Scenario Cost Sensitivity |
|---|---|
| ![Calibration](reports/figures/phase3_calibration.png) | ![Sensitivity](reports/figures/phase3_sensitivity_heatmap.png) |

| Global SHAP Feature Impact | Fairness Audit (Before vs. Reweighted) |
|---|---|
| ![SHAP](reports/figures/phase4_shap_summary.png) | ![Fairness](reports/figures/phase5_fairness_comparison.png) |

---

## Fair-Lending & Governance Highlights

Full details live in [MODEL_CARD.md](MODEL_CARD.md).

- **No protected attributes at inference:** `SEX`, `AGE`, `MARRIAGE`, and `EDUCATION` are excluded from model training and serving.
- **Audit findings:** Gender (`SEX`) and marital status (`MARRIAGE`) recall gaps are already small (**1.42 pts** and **0.84 pts**). Under-25 borrowers show an **8.98 pt** recall gap and **24.75 pt** FPR gap driven by `LIMIT_BAL` acting as a thin-file proxy for age (proxy AUC **0.648**).
- **Compliant mitigation:** Group-specific thresholds were evaluated strictly as a diagnostic (not deployable under ECOA disparate-treatment rules). Training-time sample reweighting reduced the gender recall gap from **1.42 → 1.16 pts** (+0.99% expected loss), while confirming that structural `<25` thin-file disparities require alternative underwriting data rather than post-hoc reweighting.

---

## Repository Structure

```text
├── app.py                        # Streamlit decision app (single, batch + PSI, governance)
├── MODEL_CARD.md                 # Intended use, metrics, fairness & limitations
├── requirements.txt              # Runtime dependencies
├── .github/workflows/ci.yml      # GitHub Actions CI running pytest on every push
├── sql/features.sql              # Pure SQLite feature engineering query (train & serve)
├── src/
│   ├── feature_pipeline.py       # In-memory SQLite executor guaranteeing train/serve parity
│   ├── decision_engine.py        # Calibration, EAD, expected loss & 3-tier policy
│   ├── explain.py                # SHAP TreeExplainer + top-3 Adverse Action reasons
│   └── monitoring.py             # PSI drift computation & governance bands
├── tests/                        # Unit, train/serve parity & policy monotonicity tests
├── artifacts/                    # Frozen model, Platt calibrator, config, PSI reference, presets
├── reports/figures/              # Evaluation, calibration, cost, SHAP & fairness charts
└── notebooks/                    # Reproducible Colab CPU notebooks (Phases 1–5)
```

---

## Run Locally & Reproduce

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest

# 2. Run unit, train/serve parity, and policy monotonicity tests
pytest -v

# 3. Launch the Streamlit decision engine
streamlit run app.py
```

To reproduce training from scratch on a free Google Colab CPU runtime (no Drive mount needed), run the notebooks in `notebooks/` in order (`01` → `04`).
