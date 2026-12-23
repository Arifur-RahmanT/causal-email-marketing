"""Stage 4: Cross-fitted S-, T-, and X-Learner CATE estimation (Mens vs No E-Mail, visit, DEV ONLY)."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

NUMERIC_COVARIATES = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL_COVARIATES = ["zip_code", "channel", "history_segment"]


def load_pair_data(
    path: str | Path = "data/processed/hillstrom_dev.csv",
    treat_arm: str = "Mens E-Mail",
    ctrl_arm: str = "No E-Mail",
    outcome: str = "visit",
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Load strictly the locked 70% dev split and filter to the target arm pair."""
    df = pd.read_csv(path)
    if df.shape != (44800, 13):
        raise ValueError(f"Expected dev shape (44800, 13), got {df.shape}.")
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Unexpected missing values found in dev split.")

    sub = df.loc[df["segment"].isin([treat_arm, ctrl_arm])].copy().reset_index(drop=True)
    X_num = sub[NUMERIC_COVARIATES].astype(float)
    X_cat = pd.get_dummies(sub[CATEGORICAL_COVARIATES], drop_first=True, dtype=float)
    X = pd.concat([X_num, X_cat], axis=1)

    w = (sub["segment"] == treat_arm).astype(int).to_numpy()
    y = sub[outcome].astype(int).to_numpy()
    return sub, X, w, y


def make_base_classifier(seed: int) -> HistGradientBoostingClassifier:
    """Regularized gradient boosting classifier for binary nuisance models."""
    return HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=80,
        l2_regularization=1.0,
        random_state=seed,
    )


def make_base_regressor(seed: int) -> HistGradientBoostingRegressor:
    """Regularized gradient boosting regressor for X-Learner Stage-2 pseudo-outcomes."""
    return HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=80,
        l2_regularization=1.0,
        random_state=seed,
    )


def cross_fit_meta_learners(
    X: pd.DataFrame,
    w: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Compute 5-fold out-of-fold CATE estimates for S-, T-, and X-Learners."""
    n = len(y)
    cate_s = np.zeros(n, dtype=float)
    cate_t = np.zeros(n, dtype=float)
    cate_x = np.zeros(n, dtype=float)

    # Jointly stratify folds on (treatment, outcome) to keep visit rates balanced per fold
    strata = pd.Series(w).astype(str) + "_" + pd.Series(y).astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, strata)):
        fold_seed = seed + fold
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        w_tr, y_tr = w[tr_idx], y[tr_idx]

        # ------------------------------------------------------------------
        # 1. S-Learner: single model mu(x, w)
        # ------------------------------------------------------------------
        X_tr_s = X_tr.copy()
        X_tr_s["w"] = w_tr.astype(float)
        X_va_w1 = X_va.copy()
        X_va_w1["w"] = 1.0
        X_va_w0 = X_va.copy()
        X_va_w0["w"] = 0.0

        m_s = make_base_classifier(fold_seed)
        m_s.fit(X_tr_s, y_tr)
        cate_s[va_idx] = (
            m_s.predict_proba(X_va_w1)[:, 1] - m_s.predict_proba(X_va_w0)[:, 1]
        )

        # ------------------------------------------------------------------
        # 2. T-Learner: separate models mu_1(x) and mu_0(x)
        # ------------------------------------------------------------------
        tr_t = w_tr == 1
        tr_c = w_tr == 0

        m1 = make_base_classifier(fold_seed + 100)
        m0 = make_base_classifier(fold_seed + 200)
        m1.fit(X_tr.iloc[tr_t], y_tr[tr_t])
        m0.fit(X_tr.iloc[tr_c], y_tr[tr_c])

        cate_t[va_idx] = m1.predict_proba(X_va)[:, 1] - m0.predict_proba(X_va)[:, 1]

        # ------------------------------------------------------------------
        # 3. X-Learner: pseudo-outcome regression + propensity weighting
        # ------------------------------------------------------------------
        d1 = y_tr[tr_t] - m0.predict_proba(X_tr.iloc[tr_t])[:, 1]
        d0 = m1.predict_proba(X_tr.iloc[tr_c])[:, 1] - y_tr[tr_c]

        tau1_model = make_base_regressor(fold_seed + 300)
        tau0_model = make_base_regressor(fold_seed + 400)
        tau1_model.fit(X_tr.iloc[tr_t], d1)
        tau0_model.fit(X_tr.iloc[tr_c], d0)

        e_const = float(w_tr.mean())  # RCT propensity ≈ 0.50
        cate_x[va_idx] = (
            (1.0 - e_const) * tau1_model.predict(X_va)
            + e_const * tau0_model.predict(X_va)
        )

    return {"cate_s": cate_s, "cate_t": cate_t, "cate_x": cate_x}


def summarize_cates(oof: dict[str, np.ndarray]) -> dict:
    """Compute distribution stats and pairwise correlations across OOF CATE learners."""
    stats: dict[str, dict[str, float]] = {}
    for name, arr in oof.items():
        if np.isnan(arr).any():
            raise ValueError(f"NaN values detected in {name}.")
        stats[name] = {
            "mean": round(float(np.mean(arr)), 5),
            "std": round(float(np.std(arr)), 5),
            "min": round(float(np.min(arr)), 5),
            "p10": round(float(np.percentile(arr, 10)), 5),
            "median": round(float(np.median(arr)), 5),
            "p90": round(float(np.percentile(arr, 90)), 5),
            "max": round(float(np.max(arr)), 5),
        }

    corr_df = pd.DataFrame(oof).corr().round(4)
    return {
        "distributions": stats,
        "correlations": corr_df.to_dict(),
    }


def main() -> None:
    sub, X, w, y = load_pair_data()
    oof = cross_fit_meta_learners(X, w, y, n_splits=5, seed=42)
    summary = summarize_cates(oof)

    oof_df = pd.DataFrame(
        {
            "row_id": sub["row_id"],
            "segment": sub["segment"],
            "w": w,
            "y": y,
            "cate_s": oof["cate_s"],
            "cate_t": oof["cate_t"],
            "cate_x": oof["cate_x"],
        }
    )

    processed_dir = Path("data/processed")
    reports_dir = Path("reports")
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    oof_path = processed_dir / "stage4_dev_cate_oof.csv"
    summary_path = reports_dir / "stage4_summary.json"

    oof_df.to_csv(oof_path, index=False)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    mlflow.set_experiment("stage4_meta_learners")
    with mlflow.start_run(run_name="hillstrom_dev_stx_visit_v1"):
        for name, d in summary["distributions"].items():
            mlflow.log_metrics(
                {
                    f"{name}_mean": d["mean"],
                    f"{name}_std": d["std"],
                    f"{name}_p10": d["p10"],
                    f"{name}_p90": d["p90"],
                }
            )
        mlflow.log_artifact(str(summary_path))

    print("Stage 4 complete (DEV split only: Mens E-Mail vs No E-Mail, visit).")
    print(f"  Saved OOF CATEs : {oof_path} ({len(oof_df)} rows)\n")
    dist_df = pd.DataFrame(summary["distributions"]).T
    print(dist_df[["mean", "std", "p10", "median", "p90"]].to_string())
    print("\nPairwise correlation between learners:")
    print(pd.DataFrame(summary["correlations"]).to_string())


if __name__ == "__main__":
    main()