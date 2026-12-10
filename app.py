"""Streamlit Credit Card Default Risk & Decision Engine.

Features:
- Live SQLite feature engineering (reuses ``sql/features.sql`` identically to training)
- Calibrated LightGBM default probability (Platt scaling)
- Exposure-weighted 3-tier lending policy (Approve / Manual Review / Decline)
- Live LGD & Net Margin policy sliders
- Per-applicant top-3 plain-English SHAP Adverse Action reason codes
- Portfolio batch CSV scoring + live PSI drift monitoring
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.decision_engine import (
    CreditDecisionEngine,
    compute_policy_thresholds,
    expected_economic_loss,
)
from src.explain import RiskExplainer
from src.feature_pipeline import build_features
from src.monitoring import compute_psi_report, load_reference_distributions

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

st.set_page_config(
    page_title="Credit Card Default Risk & Decision Engine",
    page_icon="💳",
    layout="wide",
)


@st.cache_resource
def load_engine() -> CreditDecisionEngine:
    return CreditDecisionEngine(ARTIFACTS_DIR)


@st.cache_resource
def load_explainer(_engine: CreditDecisionEngine) -> RiskExplainer:
    return RiskExplainer(_engine.model, _engine.features)


@st.cache_data
def load_samples() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "sample_profiles.csv")


@st.cache_data
def load_ref_dist() -> dict:
    return load_reference_distributions(ARTIFACTS_DIR / "reference_dist.json")


engine = load_engine()
explainer = load_explainer(engine)
samples_df = load_samples()
ref_dist = load_ref_dist()

# ---------------- Sidebar: Live Cost & Policy Controls ----------------
st.sidebar.title("Policy Controls")
st.sidebar.caption(
    "Adjust lending economics to see the optimal cutoff and expected loss update live."
)
lgd = st.sidebar.slider(
    "Loss Given Default (LGD)",
    min_value=0.40,
    max_value=0.95,
    value=engine.base_lgd,
    step=0.05,
    format="%.2f",
    help="Share of exposure lost when an approved customer defaults.",
)
margin = st.sidebar.slider(
    "Annual Net Margin (FP Cost)",
    min_value=0.05,
    max_value=0.25,
    value=engine.base_margin,
    step=0.01,
    format="%.2f",
    help="Annual profit lost when a performing customer is declined.",
)

t_opt, t_approve, t_decline = compute_policy_thresholds(
    lgd=lgd,
    margin=margin,
    base_lgd=engine.base_lgd,
    base_margin=engine.base_margin,
    base_optimal=engine.base_optimal,
)

st.sidebar.divider()
st.sidebar.markdown("**Active 3-Tier Decision Policy**")
st.sidebar.markdown(
    f"- **Approve:** PD < `{t_approve:.1%}`\n"
    f"- **Manual Review:** `{t_approve:.1%}` – `{t_decline:.1%}`\n"
    f"- **Decline:** PD ≥ `{t_decline:.1%}`\n"
    f"- *Optimal binary cutoff:* `{t_opt:.1%}`"
)
st.sidebar.divider()
st.sidebar.info(
    "**Fair-Lending Guardrail:** Gender, age, marital status, and education "
    "are excluded from model inputs and never used at decision time."
)

# ---------------- Main Header ----------------
st.title("Credit Card Default Risk & Decision Engine")
st.caption(
    "End-to-end credit decisioning system: SQLite feature pipeline → "
    "Platt-calibrated LightGBM → exposure-weighted policy → SHAP reason codes → PSI drift monitoring."
)

tab_single, tab_batch, tab_gov = st.tabs(
    ["Single Applicant Decision", "Portfolio Batch & PSI Drift", "Model Performance & Governance"]
)

# ================= TAB 1: SINGLE APPLICANT =================
with tab_single:
    preset_names = samples_df["PROFILE_LABEL"].tolist()
    chosen_preset = st.selectbox(
        "Load a preset customer profile (from the locked holdout set)",
        preset_names,
        index=2,
    )
    preset_row = samples_df[samples_df["PROFILE_LABEL"] == chosen_preset].iloc[0]

    with st.expander("Customize borrower financials (6-month history)", expanded=True):
        c1, c2, c3 = st.columns(3)
        limit_bal = c1.number_input(
            "Credit Limit (NT$)",
            min_value=10000,
            max_value=1000000,
            value=int(preset_row["LIMIT_BAL"]),
            step=10000,
        )
        pay_1 = c2.slider(
            "Most Recent Payment Status (PAY_1)",
            min_value=-2,
            max_value=8,
            value=int(preset_row["PAY_1"]),
            help="-2=No use, -1=Paid in full, 0=Revolving min, 1..8=Months past due",
        )
        pay_2 = c3.slider(
            "Payment Status 2 Months Ago (PAY_2)",
            min_value=-2,
            max_value=8,
            value=int(preset_row["PAY_2"]),
        )

        b1, b2, b3 = st.columns(3)
        bill_1 = b1.number_input(
            "Latest Statement Bill (BILL_AMT1)",
            min_value=-50000,
            max_value=1000000,
            value=int(preset_row["BILL_AMT1"]),
            step=1000,
        )
        bill_2 = b2.number_input(
            "Prior Statement Bill (BILL_AMT2)",
            min_value=-50000,
            max_value=1000000,
            value=int(preset_row["BILL_AMT2"]),
            step=1000,
        )
        pay_amt_1 = b3.number_input(
            "Latest Payment Amount (PAY_AMT1)",
            min_value=0,
            max_value=500000,
            value=int(preset_row["PAY_AMT1"]),
            step=500,
        )

    # Assemble complete raw row (retaining months 3-6 from preset)
    customer_input = preset_row.drop(labels=["PROFILE_LABEL"]).to_dict()
    customer_input.update(
        {
            "LIMIT_BAL": limit_bal,
            "PAY_1": pay_1,
            "PAY_2": pay_2,
            "BILL_AMT1": bill_1,
            "BILL_AMT2": bill_2,
            "PAY_AMT1": pay_amt_1,
        }
    )

    featured_one = build_features(customer_input)
    scored_one = engine.score_features(featured_one, lgd=lgd, margin=margin)
    row_res = scored_one.iloc[0]

    prob_cal = float(row_res["prob_cal"])
    ead_val = float(row_res["ead"])
    exp_loss = float(row_res["expected_default_loss"])
    tier = str(row_res["decision_tier"])

    # Decision banner
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Calibrated Default Risk (PD)", f"{prob_cal:.1%}")
    m2.metric("Decision Tier", tier)
    m3.metric("Estimated Exposure (EAD)", f"NT$ {ead_val:,.0f}")
    m4.metric("Expected Default Loss", f"NT$ {exp_loss:,.0f}")

    if tier == "Approve":
        st.success(f"**APPROVE** — Calibrated PD ({prob_cal:.1%}) is below the auto-approve cutoff ({t_approve:.1%}).")
    elif tier == "Review":
        st.warning(
            f"**MANUAL REVIEW** — Calibrated PD ({prob_cal:.1%}) falls in the borderline band "
            f"[{t_approve:.1%}, {t_decline:.1%}). Route to credit analyst."
        )
    else:
        st.error(f"**DECLINE** — Calibrated PD ({prob_cal:.1%}) meets or exceeds the decline cutoff ({t_decline:.1%}).")

    # Top-3 SHAP Adverse Action Reason Codes
    col_reasons, col_sql = st.columns([1.3, 1.0])
    with col_reasons:
        st.subheader("Top-3 SHAP Reason Codes")
        reasons = explainer.explain_row(featured_one, top_k=3)
        for i, r in enumerate(reasons, start=1):
            sign = "+" if r["shap_impact"] >= 0 else ""
            st.markdown(
                f"**{i}. {r['reason']}**  \n"
                f"Feature `{r['feature']}` = `{r['value']:.2f}` · "
                f"SHAP impact `{sign}{r['shap_impact']:.3f}` ({r['direction']})"
            )

        # Horizontal bar chart of top-3 impacts
        fig, ax = plt.subplots(figsize=(5.5, 2.4))
        labels = [r["reason"] for r in reasons][::-1]
        vals = [r["shap_impact"] for r in reasons][::-1]
        colors = ["#d9534f" if v >= 0 else "#5cb85c" for v in vals]
        ax.barh(labels, vals, color=colors)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("SHAP log-odds impact on default risk")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_sql:
        st.subheader("Key SQL-Engineered Features")
        sql_display = {
            "Current Utilization (UTIL_1)": f"{row_res['UTIL_1']:.1%}",
            "6m Avg Utilization (AVG_UTIL)": f"{row_res['AVG_UTIL']:.1%}",
            "Late Months (6m)": int(row_res["LATE_MONTHS_COUNT"]),
            "Severe Late Months (2+m)": int(row_res["SEVERE_LATE_COUNT"]),
            "Current Late Streak": int(row_res["CURRENT_LATE_STREAK"]),
            "Zero-Pay Months on Bill": int(row_res["ZERO_PAY_ON_BILL_MONTHS"]),
            "6m Pay-to-Bill Ratio": f"{row_res['TOTAL_PAY_TO_BILL_6M']:.2f}",
        }
        st.table(pd.DataFrame({"SQL Feature": sql_display.keys(), "Value": sql_display.values()}))

# ================= TAB 2: PORTFOLIO BATCH & PSI DRIFT =================
with tab_batch:
    st.subheader("Batch Portfolio Scoring & PSI Drift Monitor")
    st.write(
        "Upload a CSV with raw UCI columns (`LIMIT_BAL`, `PAY_1..6`, `BILL_AMT1..6`, `PAY_AMT1..6`), "
        "or run the built-in stress-test simulation to see PSI drift alerts in action."
    )

    uploaded = st.file_uploader("Upload applicant batch CSV", type=["csv"])
    stress_shift = st.slider(
        "Simulate macro stress on demo batch (utilization & balance multiplier)",
        min_value=1.0,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Applies only when no CSV is uploaded: shifts BILL_AMT upward to trigger PSI Watch/Alert.",
    )

    if uploaded is not None:
        batch_raw = pd.read_csv(uploaded)
        source_label = f"Uploaded CSV ({len(batch_raw):,} rows)"
    else:
        # Build a realistic 200-row synthetic batch around the 5 presets for instant demo
        rng = np.random.default_rng(42)
        base_rows = samples_df.drop(columns=["PROFILE_LABEL"]).sample(
            n=200, replace=True, random_state=42
        ).reset_index(drop=True)
        base_rows["ID"] = np.arange(1, len(base_rows) + 1)
        for i in range(1, 7):
            noise = rng.normal(1.0, 0.12, size=len(base_rows))
            base_rows[f"BILL_AMT{i}"] = np.maximum(
                0, (base_rows[f"BILL_AMT{i}"] * noise * stress_shift).round()
            )
        batch_raw = base_rows
        source_label = f"Demo Portfolio (200 rows, stress={stress_shift:.1f}x)"

    featured_batch = build_features(batch_raw)
    scored_batch = engine.score_features(featured_batch, lgd=lgd, margin=margin)
    loss_stats = expected_economic_loss(
        scored_batch["prob_cal"].values,
        scored_batch["ead"].values,
        threshold=t_opt,
        lgd=lgd,
        margin=margin,
    )

    st.caption(f"Active batch: **{source_label}**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Auto-Approve Rate", f"{(scored_batch['decision_tier'] == 'Approve').mean():.1%}")
    k2.metric("Manual Review Rate", f"{(scored_batch['decision_tier'] == 'Review').mean():.1%}")
    k3.metric("Decline Rate", f"{(scored_batch['decision_tier'] == 'Decline').mean():.1%}")
    k4.metric("Expected Loss Saved vs. Approve-All", f"{loss_stats['expected_loss_reduction_pct']:.1f}%")

    col_psi, col_tbl = st.columns([1.0, 1.2])
    with col_psi:
        st.markdown("**PSI Drift Report (vs. Training Reference)**")
        psi_df = compute_psi_report(scored_batch, ref_dist)
        st.dataframe(psi_df, use_container_width=True, hide_index=True)
        st.caption("Governance bands: **Stable** < 0.10 · **Watch** 0.10–0.25 · **Alert** ≥ 0.25")

    with col_tbl:
        st.markdown("**Scored Applicants (Preview)**")
        preview_cols = ["ID", "LIMIT_BAL", "PAY_1", "UTIL_1", "prob_cal", "ead", "decision_tier"]
        st.dataframe(
            scored_batch[preview_cols].head(15).style.format(
                {"UTIL_1": "{:.1%}", "prob_cal": "{:.1%}", "ead": "NT$ {:,.0f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    csv_bytes = scored_batch.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Scored Portfolio CSV",
        data=csv_bytes,
        file_name="scored_portfolio.csv",
        mime="text/csv",
    )

# ================= TAB 3: PERFORMANCE & GOVERNANCE =================
with tab_gov:
    st.subheader("Locked Holdout Performance (n = 6,000, 95% Bootstrap CI)")
    holdout_df = pd.DataFrame(engine.config["holdout_metrics"])
    st.dataframe(holdout_df.round(4), use_container_width=True, hide_index=True)

    c_img1, c_img2 = st.columns(2)
    for col, fname, caption in [
        (c_img1, "phase3_calibration.png", "Platt Calibration Reliability Curve"),
        (c_img2, "phase3_sensitivity_heatmap.png", "25-Scenario Cost Sensitivity Heatmap"),
        (c_img1, "phase4_shap_summary.png", "Global SHAP Feature Impact"),
        (c_img2, "phase5_fairness_comparison.png", "Fairness Audit (Before vs. Compliant Reweighting)"),
    ]:
        p = FIGURES_DIR / fname
        if p.exists():
            col.image(str(p), caption=caption, use_container_width=True)
