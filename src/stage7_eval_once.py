"""Stage 7: One-shot confirmatory evaluation on the locked 30% EVAL split."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier

NUMERIC_COVARIATES = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL_COVARIATES = ["zip_code", "channel", "history_segment"]
BUDGETS = [0.3, 0.5, 1.0]


def load_dev_and_eval(
    dev_path: str | Path = "data/processed/hillstrom_dev.csv",
    eval_path: str | Path = "data/processed/hillstrom_eval.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both splits for the single frozen one-shot evaluation."""
    dev_df = pd.read_csv(dev_path)
    eval_df = pd.read_csv(eval_path)
    if dev_df.shape != (44800, 13):
        raise ValueError(f"Expected dev shape (44800, 13), got {dev_df.shape}.")
    if eval_df.shape != (19200, 13):
        raise ValueError(f"Expected eval shape (19200, 13), got {eval_df.shape}.")
    if int(eval_df.isna().sum().sum()) != 0:
        raise ValueError("Unexpected missing values found in eval split.")
    return dev_df, eval_df


def build_features(df: pd.DataFrame, ref_columns: list[str] | None = None) -> pd.DataFrame:
    """Build consistent one-hot encoded covariate matrix aligned to dev columns."""
    X_num = df[NUMERIC_COVARIATES].astype(float)
    X_cat = pd.get_dummies(df[CATEGORICAL_COVARIATES], drop_first=True, dtype=float)
    X = pd.concat([X_num, X_cat], axis=1)
    if ref_columns is not None:
        X = X.reindex(columns=ref_columns, fill_value=0.0)
    return X


def eval_ate_hc3(df: pd.DataFrame, treat_arm: str, ctrl_arm: str, outcome: str) -> dict:
    """Unadjusted difference-in-means ATE with HC3 SEs on eval."""
    sub = df.loc[df["segment"].isin([treat_arm, ctrl_arm])]
    w = (sub["segment"] == treat_arm).astype(float).to_numpy()
    y = sub[outcome].astype(float).to_numpy()
    X_design = sm.add_constant(pd.DataFrame({"w": w}))
    model = sm.OLS(y, X_design).fit(cov_type="HC3")
    ci_low, ci_high = model.conf_int().loc["w"]
    return {
        "comparison": f"{treat_arm} vs {ctrl_arm}",
        "outcome": outcome,
        "ate": round(float(model.params["w"]), 6),
        "se": round(float(model.bse["w"]), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "p_value": float(model.pvalues["w"]),
    }


def eval_affinity_interaction(
    df: pd.DataFrame,
    treat_arm: str,
    ctrl_arm: str,
    subgroup_col: str,
    hypothesis_id: str,
) -> dict:
    """Replicate H1a/H1b affinity interaction test on eval (visit)."""
    sub = df.loc[df["segment"].isin([treat_arm, ctrl_arm])]
    w = (sub["segment"] == treat_arm).astype(float).to_numpy()
    g = (sub[subgroup_col] == 1).astype(float).to_numpy()
    y = sub["visit"].astype(float).to_numpy()

    X_design = sm.add_constant(pd.DataFrame({"w": w, "g": g, "w_x_g": w * g}))
    model = sm.OLS(y, X_design).fit(cov_type="HC3")
    ci_low, ci_high = model.conf_int().loc["w_x_g"]
    return {
        "hypothesis_id": hypothesis_id,
        "cate_g0": round(float(model.params["w"]), 6),
        "cate_g1": round(float(model.params["w"] + model.params["w_x_g"]), 6),
        "diff_in_cate": round(float(model.params["w_x_g"]), 6),
        "se_interaction": round(float(model.bse["w_x_g"]), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "p_value": float(model.pvalues["w_x_g"]),
    }


def fit_frozen_s_learner(dev_pair: pd.DataFrame, eval_pair: pd.DataFrame) -> np.ndarray:
    """Fit frozen S-Learner on full dev pair and predict CATE on eval pair."""
    X_dev = build_features(dev_pair)
    X_eval = build_features(eval_pair, ref_columns=list(X_dev.columns))

    w_dev = (dev_pair["segment"] == "Mens E-Mail").astype(float).to_numpy()
    y_dev = dev_pair["visit"].astype(int).to_numpy()

    X_dev_s = X_dev.copy()
    X_dev_s["w"] = w_dev

    X_eval_w1 = X_eval.copy()
    X_eval_w1["w"] = 1.0
    X_eval_w0 = X_eval.copy()
    X_eval_w0["w"] = 0.0

    model = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=80,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(X_dev_s, y_dev)
    return model.predict_proba(X_eval_w1)[:, 1] - model.predict_proba(X_eval_w0)[:, 1]


def compute_ipw_pseudo_outcome(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Compute unbiased IPW transformed outcome for a balanced RCT."""
    e = float(w.mean())
    return (w * y / e) - ((1.0 - w) * y / (1.0 - e))


def eval_policies_on_eval(eval_pair: pd.DataFrame, cate_s_eval: np.ndarray) -> list[dict]:
    """Evaluate frozen S-Learner vs history RFM and random across budgets on eval."""
    w = (eval_pair["segment"] == "Mens E-Mail").astype(float).to_numpy()
    y = eval_pair["visit"].astype(float).to_numpy()
    history = eval_pair["history"].to_numpy(dtype=float)

    psi = compute_ipw_pseudo_outcome(y, w)
    n = len(psi)
    ate_ipw = float(np.mean(psi))

    rows: list[dict] = []
    for budget in BUDGETS:
        k = int(round(budget * n))
        for name, score in [("cate_s", cate_s_eval), ("history", history)]:
            mask = np.zeros(n, dtype=float)
            mask[np.argsort(-score, kind="mergesort")[:k]] = 1.0
            v_i = mask * psi
            val = float(np.mean(v_i))
            se = float(np.std(v_i, ddof=1) / np.sqrt(n))
            rows.append(
                {
                    "budget": budget,
                    "policy": name,
                    "value_per_customer": round(val, 6),
                    "se": round(se, 6),
                    "total_visits": round(val * n, 2),
                }
            )

        val_rand = budget * ate_ipw
        se_rand = budget * float(np.std(psi, ddof=1) / np.sqrt(n))
        rows.append(
            {
                "budget": budget,
                "policy": "random",
                "value_per_customer": round(val_rand, 6),
                "se": round(se_rand, 6),
                "total_visits": round(val_rand * n, 2),
            }
        )
    return rows


def main() -> None:
    dev_df, eval_df = load_dev_and_eval()

    # 1. Confirm headline ATEs on locked eval
    # 1. Confirm headline ATEs on locked eval
    ate_results = [
        eval_ate_hc3(eval_df, "Mens E-Mail", "No E-Mail", "visit"),
        eval_ate_hc3(eval_df, "Mens E-Mail", "No E-Mail", "conversion"),
        eval_ate_hc3(eval_df, "Mens E-Mail", "No E-Mail", "spend"),
        eval_ate_hc3(eval_df, "Womens E-Mail", "No E-Mail", "visit"),
        eval_ate_hc3(eval_df, "Womens E-Mail", "No E-Mail", "conversion"),
        eval_ate_hc3(eval_df, "Womens E-Mail", "No E-Mail", "spend"),
    ]

    # 2. Confirm Stage 3 affinity heterogeneity (H1a, H1b) on locked eval
    affinity_results = [
        eval_affinity_interaction(eval_df, "Mens E-Mail", "Womens E-Mail", "mens", "H1a"),
        eval_affinity_interaction(eval_df, "Womens E-Mail", "Mens E-Mail", "womens", "H1b"),
    ]

    # 3. Fit frozen S-Learner on dev -> evaluate once on eval
    dev_pair = dev_df.loc[dev_df["segment"].isin(["Mens E-Mail", "No E-Mail"])].reset_index(drop=True)
    eval_pair = eval_df.loc[eval_df["segment"].isin(["Mens E-Mail", "No E-Mail"])].reset_index(drop=True)
    cate_s_eval = fit_frozen_s_learner(dev_pair, eval_pair)
    policy_results = eval_policies_on_eval(eval_pair, cate_s_eval)

    # Save report
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "stage7_eval_final.json"
    report = {
        "eval_rows": int(len(eval_df)),
        "ate_results": ate_results,
        "affinity_replication": affinity_results,
        "policy_results": policy_results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_experiment("stage7_eval_once")
    with mlflow.start_run(run_name="hillstrom_eval_locked_v1"):
        for r in ate_results:
            tag = f"{r['comparison']}_{r['outcome']}".lower().replace(" ", "_").replace("-", "")
            mlflow.log_metric(f"eval_ate_{tag}", r["ate"])
        for a in affinity_results:
            mlflow.log_metric(f"eval_diff_cate_{a['hypothesis_id'].lower()}", a["diff_in_cate"])
        mlflow.log_artifact(str(out_path))

    print("Stage 7 ONE-SHOT EVAL complete.")
    print("\n1. ATE Confirmation on EVAL:")
    print(pd.DataFrame(ate_results)[["comparison", "outcome", "ate", "se", "p_value"]].to_string(index=False))
    print("\n2. Affinity Heterogeneity (H1a/H1b) Replication on EVAL (visit):")
    print(pd.DataFrame(affinity_results)[["hypothesis_id", "cate_g0", "cate_g1", "diff_in_cate", "p_value"]].to_string(index=False))
    print("\n3. Policy Value on EVAL (Mens vs No E-Mail, visit):")
    print(pd.DataFrame(policy_results).to_string(index=False))


if __name__ == "__main__":
    main()