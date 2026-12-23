"""Stage 1: EDA, randomization balance checks, and tail diagnostics (DEV ONLY)."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARMS = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")
NUMERIC_COVARIATES = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL_COVARIATES = ["zip_code", "channel", "history_segment"]


def load_dev_data(path: str | Path = "data/processed/hillstrom_dev.csv") -> pd.DataFrame:
    """Load strictly the locked 70% dev split and validate schema integrity."""
    df = pd.read_csv(path)
    if df.shape != (44800, 13):
        raise ValueError(f"Expected dev shape (44800, 13), got {df.shape}.")
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Unexpected missing values found in dev split.")
    return df


def compute_smd(x_treat: np.ndarray, x_control: np.ndarray) -> float:
    """Compute Standardized Mean Difference (SMD) between two groups."""
    var_t = np.var(x_treat, ddof=1)
    var_c = np.var(x_control, ddof=1)
    pooled_sd = np.sqrt((var_t + var_c) / 2.0)
    if pooled_sd == 0.0:
        return 0.0
    return float((np.mean(x_treat) - np.mean(x_control)) / pooled_sd)


def compute_balance_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a pre-treatment covariate balance table across all 3 arms."""
    rows: list[dict] = []

    arm_groups = {arm: df.loc[df["segment"] == arm] for arm in ARMS}

    # 1. Numeric / binary covariates -> One-way ANOVA + pairwise SMD
    for col in NUMERIC_COVARIATES:
        samples = [arm_groups[arm][col].to_numpy(dtype=float) for arm in ARMS]
        _, p_val = f_oneway(*samples)

        smd_m_vs_c = compute_smd(samples[1], samples[0])
        smd_w_vs_c = compute_smd(samples[2], samples[0])
        smd_m_vs_w = compute_smd(samples[1], samples[2])

        rows.append(
            {
                "feature": col,
                "type": "numeric/binary",
                "mean_no_email": round(float(np.mean(samples[0])), 4),
                "mean_mens": round(float(np.mean(samples[1])), 4),
                "mean_womens": round(float(np.mean(samples[2])), 4),
                "smd_mens_vs_ctrl": round(smd_m_vs_c, 5),
                "smd_womens_vs_ctrl": round(smd_w_vs_c, 5),
                "smd_mens_vs_womens": round(smd_m_vs_w, 5),
                "max_abs_smd": round(max(abs(smd_m_vs_c), abs(smd_w_vs_c), abs(smd_m_vs_w)), 5),
                "p_value": round(float(p_val), 5),
            }
        )

    # 2. Categorical covariates -> Chi-squared test + pairwise SMD per level
    for col in CATEGORICAL_COVARIATES:
        ct = pd.crosstab(df[col], df["segment"])
        _, p_val, _, _ = chi2_contingency(ct)

        for level in sorted(df[col].unique()):
            indicators = [
                (arm_groups[arm][col] == level).to_numpy(dtype=float) for arm in ARMS
            ]
            smd_m_vs_c = compute_smd(indicators[1], indicators[0])
            smd_w_vs_c = compute_smd(indicators[2], indicators[0])
            smd_m_vs_w = compute_smd(indicators[1], indicators[2])

            rows.append(
                {
                    "feature": f"{col}={level}",
                    "type": "categorical_level",
                    "mean_no_email": round(float(np.mean(indicators[0])), 4),
                    "mean_mens": round(float(np.mean(indicators[1])), 4),
                    "mean_womens": round(float(np.mean(indicators[2])), 4),
                    "smd_mens_vs_ctrl": round(smd_m_vs_c, 5),
                    "smd_womens_vs_ctrl": round(smd_w_vs_c, 5),
                    "smd_mens_vs_womens": round(smd_m_vs_w, 5),
                    "max_abs_smd": round(
                        max(abs(smd_m_vs_c), abs(smd_w_vs_c), abs(smd_m_vs_w)), 5
                    ),
                    "p_value": round(float(p_val), 5),
                }
            )

    balance_df = pd.DataFrame(rows).sort_values("max_abs_smd", ascending=False)
    return balance_df.reset_index(drop=True)


def run_omnibus_balance_test(df: pd.DataFrame, seed: int = 42) -> dict:
    """Test whether all pre-treatment covariates jointly predict treatment arm."""
    X_cat = pd.get_dummies(
        df[CATEGORICAL_COVARIATES], drop_first=True, dtype=float
    )
    X_num = df[NUMERIC_COVARIATES].astype(float)
    X = pd.concat([X_num, X_cat], axis=1)

    arm_to_idx = {arm: i for i, arm in enumerate(ARMS)}
    y = df["segment"].map(arm_to_idx).to_numpy()

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = cross_val_predict(
        pipeline, X, y, cv=cv, method="predict_proba"
    )

    auc_ovr = roc_auc_score(y, oof_probs, multi_class="ovr", average="macro")
    cv_ll = log_loss(y, oof_probs)
    baseline_ll = float(-np.log(1.0 / len(ARMS)))

    return {
        "n_features": int(X.shape[1]),
        "cv_auc_ovr_macro": round(float(auc_ovr), 5),
        "cv_logloss": round(float(cv_ll), 5),
        "baseline_logloss": round(baseline_ll, 5),
        "logloss_delta": round(float(baseline_ll - cv_ll), 5),
    }


def analyze_outcomes_and_tails(df: pd.DataFrame) -> dict:
    """Summarize outcomes overall, by arm, and inspect spend tail quantiles on dev."""
    by_arm = {}
    for arm in ARMS:
        g = df.loc[df["segment"] == arm]
        by_arm[arm] = {
            "n": int(len(g)),
            "visit_rate": round(float(g["visit"].mean()), 6),
            "conversion_rate": round(float(g["conversion"].mean()), 6),
            "mean_spend": round(float(g["spend"].mean()), 4),
            "total_spend": round(float(g["spend"].sum()), 2),
        }

    spend_all = df["spend"].to_numpy(dtype=float)
    spend_pos = spend_all[spend_all > 0]

    return {
        "overall": {
            "n": int(len(df)),
            "visit_rate": round(float(df["visit"].mean()), 6),
            "conversion_rate": round(float(df["conversion"].mean()), 6),
            "mean_spend": round(float(df["spend"].mean()), 4),
            "zero_spend_fraction": round(float((spend_all == 0).mean()), 6),
        },
        "by_arm": by_arm,
        "spend_overall_quantiles": {
            "p99": round(float(np.percentile(spend_all, 99.0)), 4),
            "p99_5": round(float(np.percentile(spend_all, 99.5)), 4),
            "p99_9": round(float(np.percentile(spend_all, 99.9)), 4),
            "max": round(float(np.max(spend_all)), 4),
        },
        "spend_positive_only": {
            "n_spenders": int(len(spend_pos)),
            "min": round(float(np.min(spend_pos)), 2),
            "median": round(float(np.median(spend_pos)), 2),
            "mean": round(float(np.mean(spend_pos)), 2),
            "p95": round(float(np.percentile(spend_pos, 95.0)), 2),
            "p99": round(float(np.percentile(spend_pos, 99.0)), 2),
            "max": round(float(np.max(spend_pos)), 2),
        },
    }


def main() -> None:
    df = load_dev_data()
    balance_df = compute_balance_table(df)
    omnibus = run_omnibus_balance_test(df, seed=42)
    outcomes = analyze_outcomes_and_tails(df)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    balance_path = reports_dir / "stage1_balance_table.csv"
    summary_path = reports_dir / "stage1_summary.json"

    balance_df.to_csv(balance_path, index=False)
    summary = {
        "max_abs_smd_overall": float(balance_df["max_abs_smd"].max()),
        "omnibus_balance_test": omnibus,
        "outcomes_and_tails": outcomes,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    mlflow.set_experiment("stage1_eda_balance")
    with mlflow.start_run(run_name="hillstrom_dev_balance_v1"):
        mlflow.log_metrics(
            {
                "max_abs_smd_overall": summary["max_abs_smd_overall"],
                "omnibus_cv_auc_ovr": omnibus["cv_auc_ovr_macro"],
                "omnibus_cv_logloss": omnibus["cv_logloss"],
                "spend_p99_5_overall": outcomes["spend_overall_quantiles"]["p99_5"],
            }
        )
        mlflow.log_artifact(str(balance_path))
        mlflow.log_artifact(str(summary_path))

    print("Stage 1 complete (DEV split only).")
    print(f"  Max |SMD| across all covariates : {summary['max_abs_smd_overall']:.5f}")
    print(
        f"  Omnibus CV AUC (OvR)            : {omnibus['cv_auc_ovr_macro']:.5f} (random ≈ 0.50000)"
    )
    print(
        f"  Omnibus CV log-loss             : {omnibus['cv_logloss']:.5f} "
        f"(baseline = {omnibus['baseline_logloss']:.5f})"
    )
    print(
        f"  Positive spenders               : {outcomes['spend_positive_only']['n_spenders']} "
        f"(mean=${outcomes['spend_positive_only']['mean']}, max=${outcomes['spend_positive_only']['max']})"
    )


if __name__ == "__main__":
    main()