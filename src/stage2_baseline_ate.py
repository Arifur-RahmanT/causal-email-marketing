"""Stage 2: Baseline ATE estimation (unadjusted & Lin 2013), Holm control, and profit framing (DEV ONLY)."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

NUMERIC_COVARIATES = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL_COVARIATES = ["zip_code", "channel", "history_segment"]

ARM_PAIRS = [
    ("Mens E-Mail", "No E-Mail"),
    ("Womens E-Mail", "No E-Mail"),
    ("Mens E-Mail", "Womens E-Mail"),
]
OUTCOMES = ["visit", "conversion", "spend", "spend_w995"]


def load_dev_data(
    path: str | Path = "data/processed/hillstrom_dev.csv",
) -> tuple[pd.DataFrame, float]:
    """Load strictly the locked 70% dev split and compute dev-only 99.5% spend cap."""
    df = pd.read_csv(path)
    if df.shape != (44800, 13):
        raise ValueError(f"Expected dev shape (44800, 13), got {df.shape}.")
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Unexpected missing values found in dev split.")

    cap_w995 = float(np.percentile(df["spend"].to_numpy(dtype=float), 99.5))
    df = df.copy()
    df["spend_w995"] = df["spend"].clip(upper=cap_w995)
    return df, cap_w995


def estimate_unadjusted_ate(
    df: pd.DataFrame,
    treat_arm: str,
    ctrl_arm: str,
    outcome: str,
) -> dict:
    """Difference-in-means ATE via OLS with HC3 heteroskedasticity-robust SEs."""
    sub = df.loc[df["segment"].isin([treat_arm, ctrl_arm])].copy()
    w = (sub["segment"] == treat_arm).astype(float).to_numpy()
    y = sub[outcome].astype(float).to_numpy()

    X_design = sm.add_constant(pd.DataFrame({"w": w}))
    model = sm.OLS(y, X_design).fit(cov_type="HC3")
    ci_low, ci_high = model.conf_int().loc["w"]

    return {
        "comparison": f"{treat_arm} vs {ctrl_arm}",
        "treat_arm": treat_arm,
        "ctrl_arm": ctrl_arm,
        "outcome": outcome,
        "method": "unadjusted_hc3",
        "n_treat": int((w == 1).sum()),
        "n_ctrl": int((w == 0).sum()),
        "ate": float(model.params["w"]),
        "se": float(model.bse["w"]),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(model.pvalues["w"]),
    }


def estimate_lin_ate(
    df: pd.DataFrame,
    treat_arm: str,
    ctrl_arm: str,
    outcome: str,
    cov_cols_num: list[str],
    cov_cols_cat: list[str],
) -> dict:
    """Lin (2013) regression-adjusted ATE with centered covariates & W*X_c interactions (HC3)."""
    sub = df.loc[df["segment"].isin([treat_arm, ctrl_arm])].copy().reset_index(drop=True)
    w = (sub["segment"] == treat_arm).astype(float)
    y = sub[outcome].astype(float)

    X_num = sub[cov_cols_num].astype(float)
    X_cat = pd.get_dummies(sub[cov_cols_cat], drop_first=True, dtype=float)
    X = pd.concat([X_num, X_cat], axis=1)

    # Critical: center covariates within the pair so coefficient on w equals the ATE
    X_c = X - X.mean(axis=0)
    X_inter = X_c.mul(w, axis=0)
    X_inter.columns = [f"w_x_{col}" for col in X_c.columns]

    X_design = sm.add_constant(pd.concat([pd.DataFrame({"w": w}), X_c, X_inter], axis=1))
    model = sm.OLS(y, X_design).fit(cov_type="HC3")
    ci_low, ci_high = model.conf_int().loc["w"]

    return {
        "comparison": f"{treat_arm} vs {ctrl_arm}",
        "treat_arm": treat_arm,
        "ctrl_arm": ctrl_arm,
        "outcome": outcome,
        "method": "lin_hc3",
        "n_treat": int((w == 1).sum()),
        "n_ctrl": int((w == 0).sum()),
        "ate": float(model.params["w"]),
        "se": float(model.bse["w"]),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(model.pvalues["w"]),
    }


def run_all_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    """Run all pairwise comparisons across all outcomes for both estimators + Holm adjustment."""
    rows: list[dict] = []
    for treat_arm, ctrl_arm in ARM_PAIRS:
        for outcome in OUTCOMES:
            rows.append(estimate_unadjusted_ate(df, treat_arm, ctrl_arm, outcome))
            rows.append(
                estimate_lin_ate(
                    df,
                    treat_arm,
                    ctrl_arm,
                    outcome,
                    NUMERIC_COVARIATES,
                    CATEGORICAL_COVARIATES,
                )
            )

    ate_df = pd.DataFrame(rows)

    # Apply Holm-Bonferroni separately within each estimation method (12 tests each)
    ate_df["p_adj_holm"] = np.nan
    ate_df["reject_holm_05"] = False

    for method in ["unadjusted_hc3", "lin_hc3"]:
        mask = ate_df["method"] == method
        reject, p_adj, _, _ = multipletests(
            ate_df.loc[mask, "p_value"].to_numpy(),
            alpha=0.05,
            method="holm",
        )
        ate_df.loc[mask, "p_adj_holm"] = p_adj
        ate_df.loc[mask, "reject_holm_05"] = reject

    return ate_df.sort_values(["outcome", "comparison", "method"]).reset_index(drop=True)


def compute_profit_framing(ate_df: pd.DataFrame) -> dict:
    """Compute breakeven marginal email cost c* = tau_spend (assuming gross margin m = 1.0)."""
    lin = ate_df.loc[
        (ate_df["method"] == "lin_hc3")
        & (ate_df["ctrl_arm"] == "No E-Mail")
        & (ate_df["outcome"].isin(["spend", "spend_w995"]))
    ]
    framing: dict[str, dict[str, float]] = {}
    for _, row in lin.iterrows():
        key = f"{row['treat_arm']} ({row['outcome']})"
        framing[key] = {
            "breakeven_cost_m1": round(float(row["ate"]), 4),
            "ci_low": round(float(row["ci_low"]), 4),
            "ci_high": round(float(row["ci_high"]), 4),
        }
    return framing


def main() -> None:
    df, cap_w995 = load_dev_data()
    ate_df = run_all_comparisons(df)
    profit_framing = compute_profit_framing(ate_df)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    table_path = reports_dir / "stage2_ate_table.csv"
    summary_path = reports_dir / "stage2_summary.json"

    ate_df.to_csv(table_path, index=False)

    summary = {
        "dev_only_spend_w995_cap": round(cap_w995, 4),
        "gross_margin_assumption": 1.0,
        "profit_framing_breakeven_cost": profit_framing,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    mlflow.set_experiment("stage2_baseline_ate")
    with mlflow.start_run(run_name="hillstrom_dev_ate_v1"):
        mlflow.log_param("spend_w995_cap", round(cap_w995, 4))
        for _, row in ate_df.loc[
            (ate_df["method"] == "lin_hc3") & (ate_df["ctrl_arm"] == "No E-Mail")
        ].iterrows():
            arm_tag = row["treat_arm"].lower().replace(" ", "_").replace("-", "")
            mlflow.log_metric(f"ate_lin_{arm_tag}_{row['outcome']}", float(row["ate"]))
        mlflow.log_artifact(str(table_path))
        mlflow.log_artifact(str(summary_path))

    print("Stage 2 complete (DEV split only).")
    print(f"  Dev-only 99.5% spend cap : ${cap_w995:.2f}")
    print("\nHeadline vs. No E-Mail (unadjusted_hc3 vs. lin_hc3):")
    headline = ate_df.loc[
        (ate_df["ctrl_arm"] == "No E-Mail")
        & (ate_df["outcome"].isin(["visit", "conversion", "spend"]))
    ][["comparison", "outcome", "method", "ate", "se", "p_adj_holm", "reject_holm_05"]]
    print(headline.to_string(index=False))


if __name__ == "__main__":
    main()