"""Interactive Streamlit Dashboard for the Hillstrom Causal Inference Pipeline.

Designed for both technical reviewers (exact statistics) and non-statisticians
(plain-English 'What this means' explanations right next to every result).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Email Marketing Causal Impact Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Subtle global CSS to tighten Streamlit vertical spacing
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
      .kpi-card {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
        background: #ffffff;
        margin-bottom: 4px;
      }
      .kpi-title { font-size: 0.78rem; color: #64748b; font-weight: 600; margin-bottom: 4px; }
      .kpi-value { font-size: 1.55rem; font-weight: 700; color: #0f172a; line-height: 1.15; margin-bottom: 4px; }
      .kpi-sub   { font-size: 0.82rem; color: #16a34a; font-weight: 600; margin-bottom: 2px; }
      .kpi-meta  { font-size: 0.72rem; color: #94a3b8; }
      @media (prefers-color-scheme: dark) {
        .kpi-card  { background: #0f172a; border-color: #334155; }
        .kpi-value { color: #f8fafc; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# Clean, compact Matplotlib styling
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 22,
        "axes.labelsize": 9,
        "axes.labelpad": 6,
    }
)

REPORTS_DIR = Path("reports")

# Short, crisp labels for charts
HYPOTHESIS_SHORT = {
    "H1a": "Past Men's Buyers\n(Men's vs Women's)",
    "H1b": "Past Women's Buyers\n(Women's vs Men's)",
    "H2": "High Past Spend\n(Men's vs No Email)",
    "H3": "Recent ≤6m\n(Men's vs No Email)",
    "H4": "Multichannel\n(Men's vs No Email)",
}

# Full labels for tables
HYPOTHESIS_LABELS = {
    "H1a": "Past Men's Buyers (Men's vs Women's Email)",
    "H1b": "Past Women's Buyers (Women's vs Men's Email)",
    "H2": "High Past Spend (Men's vs No Email)",
    "H3": "Recent Shoppers ≤6m (Men's vs No Email)",
    "H4": "Multichannel Shoppers (Men's vs No Email)",
}

LEARNER_LABELS = {
    "cate_s": "S-Learner (Single Shared Model)",
    "cate_t": "T-Learner (Two Separate Models)",
    "cate_x": "X-Learner (Cross-Imputed Model)",
}

POLICY_LABELS = {
    "cate_s": "Causal ML (S-Learner)",
    "history": "Past Spend (Simple Rule)",
    "random": "Random Selection",
}


@st.cache_data
def load_artifacts() -> dict:
    """Load saved pipeline reports from reports/ (instant load, no retraining)."""
    data = {}
    with open(REPORTS_DIR / "stage2_summary.json", encoding="utf-8") as f:
        data["s2_summary"] = json.load(f)
    data["s2_ate"] = pd.read_csv(REPORTS_DIR / "stage2_ate_table.csv")
    data["s3_hte"] = pd.read_csv(REPORTS_DIR / "stage3_subgroup_tests.csv")
    with open(REPORTS_DIR / "stage5_metrics.json", encoding="utf-8") as f:
        data["s5_metrics"] = json.load(f)
    data["s5_deciles"] = pd.read_csv(REPORTS_DIR / "stage5_decile_uplift.csv")
    data["s6_policy"] = pd.read_csv(REPORTS_DIR / "stage6_policy_values.csv")
    with open(REPORTS_DIR / "stage7_eval_final.json", encoding="utf-8") as f:
        data["s7_eval"] = json.load(f)
    return data


def render_kpi_card(col, title: str, value: str, sub: str, meta: str) -> None:
    """Render a compact, bordered KPI card."""
    col.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-title">{title}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
          <div class="kpi-meta">{meta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


data = load_artifacts()
s7 = data["s7_eval"]

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("Email Marketing Causal Impact Dashboard")
st.markdown(
    "Did sending promotional emails actually cause more website visits, purchases, and revenue? "
    "Analyzed across **64,000 customers** (**Hillstrom RCT**) using a locked **70% `dev` / 30% `eval` split** "
    "for unbiased out-of-sample validation."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Overall Impact",
        "2. Who Responds Best?",
        "3. ML Model Quality",
        "4. Budget Simulator",
        "📖 Plain-English Guide",
    ]
)

# ==================================================================
# TAB 1: OVERALL IMPACT (COMPACT 3x2 KPI CARD GRID)
# ==================================================================
with tab1:
    st.subheader("Did the Emails Actually Work? (Final Holdout Results)")
    st.caption(
        "**Statistical term:** Average Treatment Effect (ATE) with HC3 robust SEs on the locked 30% `eval` split.  \n"
        "**In plain English:** The extra visits, purchases, or dollars generated *specifically because* we sent the email."
    )

    ate_eval_df = pd.DataFrame(s7["ate_results"])
    s2_lin = data["s2_ate"].query("method == 'lin_hc3'")[["comparison", "outcome", "ate", "se", "p_value"]]

    def _get_metric_row(comparison: str, outcome: str) -> tuple[pd.Series, str]:
        ev = ate_eval_df.query("comparison == @comparison and outcome == @outcome")
        if len(ev) > 0:
            return ev.iloc[0], "Locked Eval"
        dv = s2_lin.query("comparison == @comparison and outcome == @outcome")
        return dv.iloc[0], "Dev (Lin Adj.)"

    def _p_txt(p_val: float) -> str:
        return f"p = {p_val:.1e}" if p_val < 0.001 else f"p = {p_val:.3f}"

    st.markdown("###### Men's Email vs. No Email")
    m1, m2, m3 = st.columns(3, gap="small")
    mv, mv_tag = _get_metric_row("Mens E-Mail vs No E-Mail", "visit")
    render_kpi_card(m1, f"Website Visits · {mv_tag}", f"+{mv['ate'] * 100:.2f} pp", f"~{mv['ate'] * 1000:.0f} extra visits / 1,000 emails", _p_txt(mv["p_value"]))
    mc, mc_tag = _get_metric_row("Mens E-Mail vs No E-Mail", "conversion")
    render_kpi_card(m2, f"Purchases (Conversion) · {mc_tag}", f"+{mc['ate'] * 100:.2f} pp", f"~{mc['ate'] * 1000:.1f} extra orders / 1,000 emails", _p_txt(mc["p_value"]))
    ms, ms_tag = _get_metric_row("Mens E-Mail vs No E-Mail", "spend")
    render_kpi_card(m3, f"Average Spend (Raw) · {ms_tag}", f"+${ms['ate']:.2f}", "extra revenue per customer emailed", _p_txt(ms["p_value"]))

    st.markdown("###### Women's Email vs. No Email")
    w1, w2, w3 = st.columns(3, gap="small")
    wv, wv_tag = _get_metric_row("Womens E-Mail vs No E-Mail", "visit")
    render_kpi_card(w1, f"Website Visits · {wv_tag}", f"+{wv['ate'] * 100:.2f} pp", f"~{wv['ate'] * 1000:.0f} extra visits / 1,000 emails", _p_txt(wv["p_value"]))
    wc, wc_tag = _get_metric_row("Womens E-Mail vs No E-Mail", "conversion")
    render_kpi_card(w2, f"Purchases (Conversion) · {wc_tag}", f"+{wc['ate'] * 100:.2f} pp", f"~{wc['ate'] * 1000:.1f} extra orders / 1,000 emails", _p_txt(wc["p_value"]))
    ws, ws_tag = _get_metric_row("Womens E-Mail vs No E-Mail", "spend")
    render_kpi_card(w3, f"Average Spend (Raw) · {ws_tag}", f"+${ws['ate']:.2f}", "extra revenue per customer emailed", _p_txt(ws["p_value"]))

    st.info(
        f"**What this means:** Both campaigns clearly drive incremental engagement. "
        f"Per 1,000 emails sent, **Men's Email** adds ~**{mv['ate'] * 1000:.0f} extra visits** and "
        f"~**{mc['ate'] * 1000:.1f} extra orders**, while **Women's Email** adds "
        f"~**{wv['ate'] * 1000:.0f} extra visits** and ~**{wc['ate'] * 1000:.1f} extra orders**.  \n"
        f"**Revenue caveat:** Spend is heavily skewed—on `dev`, only **404 / 44,800** customers spent > $0 "
        f"(max $499). Capping extreme orders at **$61.03** (99.5th percentile) substantially reduces raw dollar "
        f"lift estimates, so visit and conversion rates are the more stable signals for both campaigns."
    )

    st.markdown("##### Side-by-Side Check: `dev` vs. `eval` (Unseen Final Exam)")
    comp_df = ate_eval_df.merge(
        s2_lin[["comparison", "outcome", "ate", "se"]],
        on=["comparison", "outcome"],
        suffixes=("_eval", "_dev"),
    )[["comparison", "outcome", "ate_dev", "ate_eval", "se_eval", "p_value"]].rename(
        columns={
            "comparison": "Campaign Comparison",
            "outcome": "Metric",
            "ate_dev": "Dev Lift (Lin Adj.)",
            "ate_eval": "Eval Lift (Unseen)",
            "se_eval": "Std. Error (Eval)",
            "p_value": "p-value (Eval)",
        }
    )
    st.dataframe(
        comp_df.style.format(
            {
                "Dev Lift (Lin Adj.)": "{:+.4f}",
                "Eval Lift (Unseen)": "{:+.4f}",
                "Std. Error (Eval)": "{:.4f}",
                "p-value (Eval)": "{:.2e}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ==================================================================
# TAB 2: WHO RESPONDS BEST? (FIXED TITLE / LEGEND SPACING)
# ==================================================================
with tab2:
    st.subheader("Do Certain Customers Respond Much Better Than Others?")
    st.caption(
        "**Statistical term:** Heterogeneous Treatment Effects (HTE) via OLS interaction terms ($W \\times G$) with Holm-Bonferroni correction.  \n"
        "**In plain English:** Does sending the *right* email to the *right* group create a bigger jump in visits or purchases?"
    )

    outcome_choice = st.radio(
        "Choose outcome to view:",
        ["visit", "conversion"],
        format_func=lambda x: "Website Visits (strong signal)" if x == "visit" else "Purchases / Conversions (rare ~0.9%)",
        horizontal=True,
        key="hte_outcome_radio",
    )
    hte_sub = data["s3_hte"].query("outcome == @outcome_choice").copy()
    hte_sub["short_label"] = hte_sub["hypothesis_id"].map(HYPOTHESIS_SHORT)
    hte_sub = hte_sub.iloc[::-1].reset_index(drop=True)

    fig_col, note_col = st.columns([1.45, 1], gap="medium")
    with fig_col:
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=130)
        y_pos = np.arange(len(hte_sub))
        ax.hlines(y_pos, hte_sub["cate_g0"] * 100, hte_sub["cate_g1"] * 100, color="#94a3b8", linewidth=2.2, zorder=1)
        ax.scatter(hte_sub["cate_g0"] * 100, y_pos, color="#2563eb", s=85, label="Without trait (G=0)", zorder=2)
        ax.scatter(hte_sub["cate_g1"] * 100, y_pos, color="#dc2626", s=85, label="With trait (G=1)", zorder=2)
        ax.axvline(0, color="#334155", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(hte_sub["short_label"], fontsize=8.5)
        ax.tick_params(axis="y", pad=6)
        ax.set_xlabel("Lift in Percentage Points (pp)")
        ax.set_title(f"Subgroup Response Gap — {outcome_choice.title()} (Dev)", pad=28)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
            fontsize=8.5,
        )
        ax.grid(axis="x", alpha=0.25)
        fig.subplots_adjust(top=0.78, left=0.28, right=0.96, bottom=0.16)
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

    with note_col:
        st.markdown("##### How to read this chart")
        st.success(
            "Look at the **widest horizontal lines** at the top:\n\n"
            "* **Past Men's buyers** respond much better to the Men's email.\n"
            "* **Past Women's buyers** respond much better to the Women's email.\n"
            "* *High Spend*, *Recent*, and *Multichannel* show almost no gap."
        )

    st.markdown("##### Final Confirmation on Unseen `eval` Data (Affinity Matching, Visits)")
    aff_df = pd.DataFrame(s7["affinity_replication"]).copy()
    aff_df["Customer Group"] = aff_df["hypothesis_id"].map(HYPOTHESIS_LABELS)
    aff_show = aff_df[["Customer Group", "cate_g0", "cate_g1", "diff_in_cate", "se_interaction", "p_value"]].rename(
        columns={
            "cate_g0": "Lift G=0",
            "cate_g1": "Lift G=1",
            "diff_in_cate": "Extra Gap (G1−G0)",
            "se_interaction": "Std. Error",
            "p_value": "p-value",
        }
    )
    st.dataframe(
        aff_show.style.format(
            {
                "Lift G=0": "{:+.4f}",
                "Lift G=1": "{:+.4f}",
                "Extra Gap (G1−G0)": "{:+.4f}",
                "Std. Error": "{:.4f}",
                "p-value": "{:.2e}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ==================================================================
# TAB 3: ML MODEL QUALITY (CRISP QINI + COMPACT TEAL BAR CHART)
# ==================================================================
with tab3:
    st.subheader("Can Machine Learning Predict Individual Lift?")
    st.caption(
        "**Statistical term:** 5-fold cross-fitted Meta-Learners (S, T, X) evaluated with Qini curves & BLP calibration on `dev`.  \n"
        "**In plain English:** We tested whether AI can spot *hidden* patterns to rank responsive customers *within* Men's Email."
    )

    col_left, col_right = st.columns([1.25, 1], gap="large")

    with col_left:
        qini_path = REPORTS_DIR / "stage5_qini_curves.png"
        if qini_path.exists():
            st.image(
                str(qini_path),
                use_container_width=True,
                caption="Qini Curve: Higher above dashed line = better ranking.",
            )

    with col_right:
        m_rows = []
        for learner, vals in data["s5_metrics"].items():
            m_rows.append(
                {
                    "Model": LEARNER_LABELS.get(learner, learner),
                    "Qini": vals["qini_coefficient"],
                    "Avg Lift": vals["blp"]["beta_mean_ate"],
                    "Het. β₂": vals["blp"]["beta_het"],
                    "BLP p": vals["blp"]["p_het"],
                }
            )
        st.markdown("##### Model Quality Summary")
        st.dataframe(
            pd.DataFrame(m_rows).style.format(
                {"Qini": "{:.2f}", "Avg Lift": "{:.4f}", "Het. β₂": "{:.3f}", "BLP p": "{:.4f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.warning(
            "**Plain-English Verdict:** **S-Learner** ranked best (**Qini = 24.02**), "
            "but **BLP p = 0.065** narrowly missed the 0.05 bar—individual uplift inside one email arm is subtle."
        )

    st.divider()
    st.markdown("##### Actual Visit Lift by Predicted Score Group (1 = Lowest, 10 = Highest)")
    learner_choice = st.selectbox(
        "Pick a model to inspect:",
        ["cate_s", "cate_t", "cate_x"],
        format_func=lambda x: LEARNER_LABELS[x],
        key="decile_learner_select",
    )
    dec_sub = data["s5_deciles"].query("learner == @learner_choice").copy()

    fig2, ax2 = plt.subplots(figsize=(5.8, 2.8), dpi=130)
    ax2.bar(
        dec_sub["decile"],
        dec_sub["observed_ate"] * 100,
        yerr=1.96 * dec_sub["se_ate"] * 100,
        color="#0d9488",
        alpha=0.88,
        capsize=3,
        error_kw={"ecolor": "#64748b", "linewidth": 0.9},
    )
    ax2.axhline(0, color="#334155", linewidth=0.8)
    ax2.set_xticks(dec_sub["decile"])
    ax2.set_xlabel("Model Score Group (1 = Bottom 10%, 10 = Top 10%)")
    ax2.set_ylabel("Actual Lift (pp)")
    ax2.set_title(f"Observed Lift by Score Group — {LEARNER_LABELS[learner_choice]}", pad=14)
    ax2.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=False)
    plt.close(fig2)

# ==================================================================
# TAB 4: BUDGET SIMULATOR (SMOOTH SLIDER + KPI CARDS)
# ==================================================================
with tab4:
    st.subheader("Budget Simulator: If You Can Only Email Some Customers, Who Wins?")
    st.caption(
        "**Statistical term:** Off-policy evaluation using IPW on the locked 30% `eval` split.  \n"
        "**In plain English:** Slide from 5% to 100% to see expected extra website visits for each strategy."
    )

    pol_eval_df = pd.DataFrame(s7["policy_results"]).copy()
    pol_eval_df["budget_pct"] = (pol_eval_df["budget"].astype(float) * 100).round().astype(int)

    budget_pct = st.slider(
        "Email Budget (% of customers you can email):",
        min_value=5,
        max_value=100,
        value=50,
        step=1,
        format="%d%%",
        key="continuous_budget_slider",
    )

    is_exact = budget_pct in {30, 50, 100}
    rows = []
    for policy_key in ["cate_s", "history", "random"]:
        sub = pol_eval_df.loc[pol_eval_df["policy"] == policy_key].sort_values("budget_pct")
        xp = np.concatenate(([0], sub["budget_pct"].to_numpy(dtype=float)))
        yp_visits = np.concatenate(([0.0], sub["total_visits"].to_numpy(dtype=float)))
        yp_vpc = np.concatenate(([0.0], sub["value_per_customer"].to_numpy(dtype=float)))
        yp_se = np.concatenate(([0.0], sub["se"].to_numpy(dtype=float)))

        rows.append(
            {
                "policy": policy_key,
                "Strategy": POLICY_LABELS[policy_key],
                "total_visits": float(np.interp(budget_pct, xp, yp_visits)),
                "value_per_customer": float(np.interp(budget_pct, xp, yp_vpc)),
                "se": float(np.interp(budget_pct, xp, yp_se)),
            }
        )

    b_sub = pd.DataFrame(rows)
    st.caption(
        f"✅ **Exact locked `eval` checkpoint** at **{budget_pct}%**."
        if is_exact
        else f"ℹ️ Smoothly interpolated between exact locked `eval` checkpoints (0%, 30%, 50%, 100%) for **{budget_pct}%**."
    )

    best_row = b_sub.sort_values("total_visits", ascending=False).iloc[0]
    rand_visits = float(b_sub.loc[b_sub["policy"] == "random", "total_visits"].iloc[0])

    k1, k2, k3 = st.columns(3, gap="small")
    render_kpi_card(
        k1,
        "Selected Budget",
        f"{budget_pct}%",
        "of unseen eval list",
        "exact checkpoint" if is_exact else "interpolated estimate",
    )
    render_kpi_card(
        k2,
        "Winning Strategy",
        best_row["Strategy"].split(" (")[0],
        f"{best_row['total_visits']:.0f} extra visits",
        "highest expected lift",
    )
    render_kpi_card(
        k3,
        "Gain Over Random",
        f"+{best_row['total_visits'] - rand_visits:.0f} visits",
        "unbiased IPW estimate",
        "vs. random targeting",
    )

    p_col, t_col = st.columns([1.2, 1], gap="medium")
    with p_col:
        fig3, ax3 = plt.subplots(figsize=(5.8, 3.1), dpi=130)
        color_map = {"cate_s": "#2563eb", "history": "#f59e0b", "random": "#94a3b8"}
        colors = [color_map.get(p, "#64748b") for p in b_sub["policy"]]
        bars = ax3.bar(b_sub["Strategy"], b_sub["total_visits"], color=colors, width=0.52, alpha=0.92)
        ymax = float(b_sub["total_visits"].max())
        ax3.set_ylim(0, max(ymax * 1.25, 50))
        ax3.set_ylabel("Extra Visits")
        ax3.set_title(f"Extra Visits at {budget_pct}% Budget (Locked Eval)", pad=14)
        ax3.tick_params(axis="x", labelsize=8.5)
        ax3.grid(axis="y", alpha=0.25)
        for bar, val in zip(bars, b_sub["total_visits"]):
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                val + max(ymax * 0.03, 1.5),
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9.5,
            )
        fig3.tight_layout()
        st.pyplot(fig3, use_container_width=False)
        plt.close(fig3)

    with t_col:
        st.markdown("##### Exact Numbers")
        table_show = b_sub[["Strategy", "value_per_customer", "se", "total_visits"]].rename(
            columns={
                "value_per_customer": "Visits / Cust.",
                "se": "Std. Err.",
                "total_visits": "Total Visits",
            }
        )
        st.dataframe(
            table_show.style.format({"Visits / Cust.": "{:.4f}", "Std. Err.": "{:.4f}", "Total Visits": "{:.1f}"}),
            use_container_width=True,
            hide_index=True,
        )

    if budget_pct <= 35:
        st.info("**Takeaway:** At tight budgets (~30%), Causal ML ties Past Spend (**348 visits** at 30%), both beating random (**290 visits**).")
    elif budget_pct < 90:
        st.info("**Takeaway:** Around 50%, simple Past Spend (**534 visits** at 50%) beats Causal ML (**480**) and random (**484**).")
    else:
        st.info("**Takeaway:** Near 100%, everyone gets emailed, so all strategies converge to **968 extra visits**.")

# ==================================================================
# TAB 5: ALWAYS-VISIBLE PLAIN-ENGLISH GUIDE (COMPACT CARD GRID)
# ==================================================================
with tab5:
    st.subheader("Plain-English Guide to Every Statistical Term")
    glossary_items = [
        ("ATE (Average Treatment Effect)", "Average lift across all customers", "How many extra visits, purchases, or dollars sending an email caused compared to doing nothing."),
        ("HTE / CATE", "Different effects for different people", "Checking whether Men's emails work better for past men's buyers than for everyone else."),
        ("p-value", "Luck check", "A p-value below 0.05 means the result is very unlikely to be pure luck."),
        ("Holm-Bonferroni Correction", "Stricter bar for many tests", "Adjusts p-values when running multiple tests so we don't get fooled by false alarms."),
        ("HC3 Robust Standard Error", "Safer uncertainty estimate", "Gives honest confidence bounds even when a few big spenders skew the average."),
        ("Qini Coefficient", "Ranking score vs. random", "Measures how well a model puts responsive customers at the top. 0 = random; higher = better."),
        ("BLP Calibration Test", "Noise check for ML uplift", "Tests whether a model's predicted differences between customers are real (p < 0.05) or mostly noise."),
        ("IPW (Inverse Propensity Weighting)", "Fair budget simulator math", "Uses the randomized 50/50 split to fairly estimate extra visits under a budget cap."),
        ("70/30 Dev vs. Eval Split", "Practice test vs. Final exam", "We built models on 70% (dev), then tested everything once on the untouched 30% (eval)."),
    ]

    col_a, col_b = st.columns(2, gap="small")
    for idx, (term, short_meaning, plain_desc) in enumerate(glossary_items):
        target_col = col_a if idx % 2 == 0 else col_b
        target_col.markdown(
            f"""
            <div class="kpi-card">
              <div style="font-weight:700; font-size:0.95rem;">{term}</div>
              <div class="kpi-title" style="margin-bottom:4px;">{short_meaning}</div>
              <div style="font-size:0.86rem;">{plain_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )