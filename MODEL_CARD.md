# Model Card: Credit Card Default Risk & Decision Engine

**Version:** 1.0 · **Date:** December 2026 · **Model Type:** Optuna-tuned LightGBM + Platt (Sigmoid) Calibrator

---

## 1. Intended Use
- **Primary use:** Decision-support prototype for consumer credit card risk management—producing calibrated 1-month default probabilities (PD), Approve / Manual Review / Decline recommendations under an explicit exposure-weighted cost matrix, and top-3 SHAP Adverse Action reason codes.
- **Intended users:** Risk analysts, credit policy researchers, and technical reviewers evaluating an end-to-end ML decision system.
- **Out-of-scope uses:** Production underwriting or automated adverse-action notices without regulatory validation, updated bureau/income data, and out-of-time backtesting.

---

## 2. Data & Feature Policy
- **Source:** UCI *Default of Credit Card Clients* dataset (Taiwan, April–September 2005; 30,000 customers; 22.12% default rate).
- **Split:** Stratified 80/20 split (`24,000` train / `6,000` locked holdout, `random_state=42`). All hyperparameter tuning, calibration, and threshold selection occurred strictly on the train split via 5-fold stratified CV.
- **Feature engineering:** 19 raw financial columns + 19 domain features engineered in pure SQLite (`sql/features.sql`) covering credit utilization, late-payment counts/severity/streaks, lagged payment-to-bill ratios, zero-payment months, and bill volatility.
- **Protected attributes excluded:** `SEX`, `AGE`, `MARRIAGE`, and `EDUCATION` are **never** passed to the model during training or inference; they are retained solely for fairness auditing.

---

## 3. Performance Summary (Locked Holdout, n = 6,000)

| Metric | Point Estimate | 95% Bootstrap CI |
|---|---:|---:|
| ROC-AUC | 0.7783 | [0.7644, 0.7933] |
| PR-AUC | 0.5620 | [0.5342, 0.5924] |
| KS Statistic | 0.4302 | [0.4043, 0.4605] |
| Brier Score (raw → Platt calibrated) | 0.1785 → 0.1347 | [0.1286, 0.1406] |
| ECE (10 quantile bins) | 0.0112 | [0.0086, 0.0228] |
| Expected Loss Reduction vs. Approve-All | 51.75% | [47.45%, 55.93%] |
| Expected Loss Reduction vs. 0.50 Cutoff | 25.12% | [18.79%, 30.99%] |

- **Cost assumptions:** `EAD = max(BILL_AMT1, 0) + 0.25 × max(LIMIT_BAL - max(BILL_AMT1, 0), 0)` (floor NT$1,000), `LGD = 70%`, `Annual Net Margin = 12%`. Across a 25-scenario sensitivity grid (`LGD 50–90% × Margin 6–18%`), expected loss reduction remained positive in **25/25 scenarios** (**36.7% to 74.0%**).
- **Explanation stability:** Top-3 SHAP reason codes achieved **0.698 mean Jaccard overlap** across 3 independent training seeds (n = 500 holdout accounts).

---

## 4. Fairness Audit & Mitigation

Evaluated on the locked holdout (`n = 6,000`) at the universal cost-optimal cutoff (`0.135`):

| Attribute | Default Recall Gap (pts) | FPR Gap (pts) | Approval Rate Gap (pts) | Proxy AUC (from 38 financial features) |
|---|---:|---:|---:|---:|
| Gender (`SEX`) | 1.42 | 1.28 | 2.00 | 0.615 (`Female`) |
| Marital Status (`MARRIAGE`) | 0.84 | 4.03 | 2.08 | 0.576 (`Married`) |
| Education (`EDUCATION`) | 3.67 | 17.91 | 16.63 | — |
| Age Band (`AGE_BAND`) | 8.98 | 24.75 | 22.33 | 0.648 (`AGE < 30`) |

### Legal & Mitigation Findings
1. **Disparate-treatment guardrail:** Group-specific thresholds were tested *solely as a diagnostic*—using `SEX` or `AGE` at decision time constitutes prohibited disparate treatment under fair-lending laws (e.g., US ECOA / Regulation B).
2. **Compliant training reweighting:** Upweighting under-recalled subgroups during training while keeping a single universal cutoff reduced the gender recall gap from **1.42 → 1.16 pts** at a **+0.99%** expected-loss cost (ROC-AUC 0.7780).
3. **Structural `<25` thin-file finding:** Borrowers under 25 face a 70.8% false-positive decline rate vs. 46.0% for 25–34, largely because lower credit limits (`LIMIT_BAL`) act as a proxy for young/thin-file borrowers (proxy AUC 0.648). Naive training reweighting did not close this gap (8.98 → 8.97 pts), underscoring the need for alternative underwriting signals (e.g., verified income, rent/utility cash-flow data) in real lending systems.

---

## 5. Monitoring & Limitations
- **Drift monitoring:** `src/monitoring.py` computes Population Stability Index (PSI) against training reference distributions (`artifacts/reference_dist.json`) for `prob_cal` and 8 core financial features (`Stable < 0.10`, `Watch 0.10–0.25`, `Alert ≥ 0.25`).
- **Key limitations:**
  1. **Historical & geographic scope:** Data comes from a single Taiwanese issuer in 2005; macro conditions and credit-card behavior differ substantially today.
  2. **No out-of-time split:** The dataset covers a single 6-month cross-section, so validation uses a stratified random holdout rather than a true future-cohort out-of-time test.
  3. **Missing underwriting features:** No borrower income, debt-to-income ratio, external bureau score, or account tenure.
  4. **Simplified economics:** EAD, LGD, and margin are parameterized assumptions rather than realized post-default recovery cash flows.
