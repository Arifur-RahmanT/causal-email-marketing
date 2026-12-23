"""Stage 5: Uplift/Qini evaluation, decile lift table, and BLP calibration tests (DEV ONLY)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import statsmodels.api as sm

LEARNERS = ["cate_s", "cate_t", "cate_x"]
REQUIRED_COLS = ["row_id", "segment", "w", "y", *LEARNERS]


def load_oof_data(
    path: str | Path = "data/processed/stage4_dev_cate_oof.csv",
) -> pd.DataFrame:
    """Load Stage 4 out-of-fold CATE predictions strictly from dev."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in OOF file: {missing}")
    if int(df[REQUIRED_COLS].isna().sum().sum()) != 0:
        raise ValueError("Unexpected NaN values found in OOF file.")
    return df


def _integrate_curve(y_vals: np.ndarray, x_vals: np.ndarray) -> float:
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y_vals, x_vals))
    return float(np.trapz(y_vals, x_vals))


def compute_qini_curve(
    y: np.ndarray,
    w: np.ndarray,
    score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute cumulative incremental uplift (Qini) curve and Qini coefficient vs. random."""
    order = np.argsort(-score, kind="mergesort")
    y_sorted = y[order].astype(float)
    w_sorted = w[order].astype(float)

    cum_n_t = np.cumsum(w_sorted)
    cum_n_c = np.cumsum(1.0 - w_sorted)
    cum_y_t = np.cumsum(y_sorted * w_sorted)
    cum_y_c = np.cumsum(y_sorted * (1.0 - w_sorted))

    with np.errstate(divide="ignore", invalid="ignore"):
        uplift = cum_y_t - np.where(cum_n_c > 0, (cum_n_t / cum_n_c) * cum_y_c, 0.0)

    n = len(y)
    frac = np.arange(1, n + 1, dtype=float) / n

    # Prepend origin (0, 0) so all curves cleanly start at zero
    frac = np.concatenate(([0.0], frac))
    uplift = np.concatenate(([0.0], uplift))

    total_uplift = float(uplift[-1])
    random_line = frac * total_uplift

    auuc = _integrate_curve(uplift, frac)
    random_area = _integrate_curve(random_line, frac)
    qini_coef = auuc - random_area
    return frac, uplift, qini_coef


def compute_decile_table(
    df: pd.DataFrame,
    score_col: str,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute observed ATE inside equal-sized quantile bins ranked by predicted CATE."""
    tmp = df[["w", "y", score_col]].copy()
    tmp["decile"] = (
        pd.qcut(tmp[score_col], q=n_bins, labels=False, duplicates="drop") + 1
    )

    rows: list[dict] = []
    for decile, g in tmp.groupby("decile", sort=True):
        t = g.loc[g["w"] == 1, "y"].to_numpy(dtype=float)
        c = g.loc[g["w"] == 0, "y"].to_numpy(dtype=float)
        n_t, n_c = len(t), len(c)
        p_t = float(np.mean(t)) if n_t > 0 else np.nan
        p_c = float(np.mean(c)) if n_c > 0 else np.nan

        if n_t > 0 and n_c > 0:
            ate = p_t - p_c
            se = float(np.sqrt((p_t * (1.0 - p_t) / n_t) + (p_c * (1.0 - p_c) / n_c)))
        else:
            ate, se = np.nan, np.nan

        rows.append(
            {
                "learner": score_col,
                "decile": int(decile),
                "n_total": int(len(g)),
                "n_treat": int(n_t),
                "n_ctrl": int(n_c),
                "mean_pred_cate": round(float(g[score_col].mean()), 6),
                "visit_rate_treat": round(p_t, 6),
                "visit_rate_ctrl": round(p_c, 6),
                "observed_ate": round(ate, 6),
                "se_ate": round(se, 6),
            }
        )
    return pd.DataFrame(rows)


def run_blp_test(y: np.ndarray, w: np.ndarray, cate_hat: np.ndarray) -> dict:
    """Best Linear Predictor (BLP) calibration test (Chernozhukov et al., 2018) with HC3 SEs."""
    e_const = float(w.mean())
    w_c = w.astype(float) - e_const
    tau_c = cate_hat.astype(float) - float(cate_hat.mean())

    X_design = sm.add_constant(
        pd.DataFrame(
            {
                "cate_hat": cate_hat.astype(float),
                "w_centered": w_c,
                "w_x_tau_centered": w_c * tau_c,
            }
        )
    )
    model = sm.OLS(y.astype(float), X_design).fit(cov_type="HC3")
    ci_het_low, ci_het_high = model.conf_int().loc["w_x_tau_centered"]

    return {
        "beta_mean_ate": round(float(model.params["w_centered"]), 5),
        "se_mean_ate": round(float(model.bse["w_centered"]), 5),
        "p_mean_ate": float(model.pvalues["w_centered"]),
        "beta_het": round(float(model.params["w_x_tau_centered"]), 5),
        "se_het": round(float(model.bse["w_x_tau_centered"]), 5),
        "ci_het_low": round(float(ci_het_low), 5),
        "ci_het_high": round(float(ci_het_high), 5),
        "p_het": float(model.pvalues["w_x_tau_centered"]),
    }


def plot_qini_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    total_uplift: float,
    out_path: Path,
) -> None:
    """Plot Qini curves for all meta-learners against the random targeting diagonal."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = {"cate_s": "#1f77b4", "cate_t": "#d62728", "cate_x": "#2ca02c"}

    for learner, (frac, uplift, qini_coef) in curves.items():
        ax.plot(
            frac * 100.0,
            uplift,
            label=f"{learner} (Qini = {qini_coef:.1f})",
            linewidth=2.0,
            color=colors.get(learner, None),
        )

    ax.plot(
        [0.0, 100.0],
        [0.0, total_uplift],
        linestyle="--",
        color="gray",
        linewidth=1.5,
        label="Random targeting",
    )

    ax.set_title("Stage 5: Qini Curves — Mens E-Mail vs. No E-Mail (Visit, DEV OOF)")
    ax.set_xlabel("Percentage of Population Targeted (%)")
    ax.set_ylabel("Cumulative Incremental Visits (Uplift)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    df = load_oof_data()
    y = df["y"].to_numpy(dtype=float)
    w = df["w"].to_numpy(dtype=float)

    curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    decile_frames: list[pd.DataFrame] = []
    metrics: dict[str, dict] = {}
    total_uplift_ref = None

    for learner in LEARNERS:
        score = df[learner].to_numpy(dtype=float)
        frac, uplift, qini_coef = compute_qini_curve(y, w, score)
        curves[learner] = (frac, uplift, qini_coef)
        total_uplift_ref = float(uplift[-1])

        decile_frames.append(compute_decile_table(df, learner, n_bins=10))
        blp = run_blp_test(y, w, score)

        metrics[learner] = {
            "qini_coefficient": round(qini_coef, 3),
            "total_incremental_visits": round(float(uplift[-1]), 2),
            "blp": blp,
        }

    deciles_df = pd.concat(decile_frames, ignore_index=True)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "stage5_metrics.json"
    deciles_path = reports_dir / "stage5_decile_uplift.csv"
    plot_path = reports_dir / "stage5_qini_curves.png"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    deciles_df.to_csv(deciles_path, index=False)
    plot_qini_curves(curves, total_uplift_ref or 0.0, plot_path)

    mlflow.set_experiment("stage5_uplift_eval")
    with mlflow.start_run(run_name="hillstrom_dev_qini_blp_v1"):
        for learner, m in metrics.items():
            mlflow.log_metrics(
                {
                    f"qini_{learner}": m["qini_coefficient"],
                    f"blp_beta_het_{learner}": m["blp"]["beta_het"],
                    f"blp_p_het_{learner}": m["blp"]["p_het"],
                }
            )
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(deciles_path))
        mlflow.log_artifact(str(plot_path))

    print("Stage 5 complete (DEV OOF only).")
    print(f"  Total incremental visits : {total_uplift_ref:.1f}\n")
    summary_rows = [
        {
            "learner": k,
            "qini": v["qini_coefficient"],
            "blp_beta_mean": v["blp"]["beta_mean_ate"],
            "blp_beta_het": v["blp"]["beta_het"],
            "blp_se_het": v["blp"]["se_het"],
            "blp_p_het": round(v["blp"]["p_het"], 5),
        }
        for k, v in metrics.items()
    ]
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved plot : {plot_path}")


if __name__ == "__main__":
    main()