"""Stage 6: Budget-constrained IPW policy learning & targeting value evaluation (DEV ONLY)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

BUDGETS = [0.2, 0.3, 0.5, 0.7, 1.0]
SCORE_POLICIES = ["cate_s", "cate_t", "cate_x", "history"]


def load_policy_data(
    oof_path: str | Path = "data/processed/stage4_dev_cate_oof.csv",
    dev_path: str | Path = "data/processed/hillstrom_dev.csv",
) -> pd.DataFrame:
    """Load Stage 4 OOF CATE predictions and join pre-treatment history strictly from dev."""
    oof_df = pd.read_csv(oof_path)
    hist_df = pd.read_csv(dev_path, usecols=["row_id", "history"])

    df = oof_df.merge(hist_df, on="row_id", how="left", validate="one_to_one")
    required = ["w", "y", "cate_s", "cate_t", "cate_x", "history"]
    if int(df[required].isna().sum().sum()) != 0:
        raise ValueError("Unexpected missing values after joining dev history.")
    return df


def compute_ipw_pseudo_outcome(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Compute unbiased IPW transformed outcome for a constant-propensity RCT."""
    e_const = float(w.mean())
    w_f = w.astype(float)
    y_f = y.astype(float)
    return (w_f * y_f / e_const) - ((1.0 - w_f) * y_f / (1.0 - e_const))


def select_top_k_mask(score: np.ndarray, budget_frac: float) -> np.ndarray:
    """Select the top budget_frac share of rows ranked descending by score."""
    n = len(score)
    k = int(round(budget_frac * n))
    mask = np.zeros(n, dtype=int)
    if k > 0:
        top_idx = np.argsort(-score, kind="mergesort")[:k]
        mask[top_idx] = 1
    return mask


def evaluate_policy(psi: np.ndarray, policy_mask: np.ndarray) -> dict:
    """Evaluate a binary targeting policy using IPW pseudo-outcomes."""
    n = len(psi)
    v_i = policy_mask.astype(float) * psi
    val = float(np.mean(v_i))
    se = float(np.std(v_i, ddof=1) / np.sqrt(n))
    return {
        "n_targeted": int(policy_mask.sum()),
        "share_targeted": round(float(policy_mask.mean()), 4),
        "value_per_customer": round(val, 6),
        "se": round(se, 6),
        "ci_low": round(val - 1.96 * se, 6),
        "ci_high": round(val + 1.96 * se, 6),
        "total_visits": round(val * n, 2),
    }


def run_policy_grid(
    df: pd.DataFrame,
    budgets: list[float] = BUDGETS,
) -> pd.DataFrame:
    """Evaluate all scoring policies and random targeting across budget constraints."""
    y = df["y"].to_numpy(dtype=float)
    w = df["w"].to_numpy(dtype=float)
    psi = compute_ipw_pseudo_outcome(y, w)
    n = len(psi)
    ate_ipw = float(np.mean(psi))

    rows: list[dict] = []
    for budget in budgets:
        for policy in SCORE_POLICIES:
            score = df[policy].to_numpy(dtype=float)
            mask = select_top_k_mask(score, budget)
            metrics = evaluate_policy(psi, mask)
            rows.append({"budget": budget, "policy": policy, **metrics})

        # Analytical random targeting baseline: budget * ATE
        val_rand = budget * ate_ipw
        se_rand = budget * float(np.std(psi, ddof=1) / np.sqrt(n))
        rows.append(
            {
                "budget": budget,
                "policy": "random",
                "n_targeted": int(round(budget * n)),
                "share_targeted": round(budget, 4),
                "value_per_customer": round(val_rand, 6),
                "se": round(se_rand, 6),
                "ci_low": round(val_rand - 1.96 * se_rand, 6),
                "ci_high": round(val_rand + 1.96 * se_rand, 6),
                "total_visits": round(val_rand * n, 2),
            }
        )

    return pd.DataFrame(rows)


def plot_policy_curves(res_df: pd.DataFrame, out_path: Path) -> None:
    """Plot expected incremental visits vs. email budget fraction."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    styles = {
        "cate_s": ("#1f77b4", "-"),
        "cate_t": ("#d62728", "-"),
        "cate_x": ("#2ca02c", "-"),
        "history": ("#ff7f0e", "-."),
        "random": ("gray", "--"),
    }

    for policy in ["cate_s", "cate_t", "cate_x", "history", "random"]:
        sub = res_df.loc[res_df["policy"] == policy].sort_values("budget")
        color, ls = styles[policy]
        ax.plot(
            sub["budget"] * 100.0,
            sub["total_visits"],
            label=policy,
            color=color,
            linestyle=ls,
            marker="o" if policy != "random" else None,
            linewidth=2.0,
        )

    ax.set_title("Stage 6: IPW Policy Value vs. Email Budget (Mens vs. No E-Mail, DEV)")
    ax.set_xlabel("Email Budget (% of Customers Targeted)")
    ax.set_ylabel("Expected Total Incremental Visits (IPW)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    df = load_policy_data()
    res_df = run_policy_grid(df, budgets=BUDGETS)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "stage6_policy_values.csv"
    plot_path = reports_dir / "stage6_policy_curves.png"

    res_df.to_csv(csv_path, index=False)
    plot_policy_curves(res_df, plot_path)

    mlflow.set_experiment("stage6_policy_value")
    with mlflow.start_run(run_name="hillstrom_dev_ipw_policy_v1"):
        for _, row in res_df.loc[res_df["budget"] == 0.5].iterrows():
            mlflow.log_metric(f"ipw_val_50pct_{row['policy']}", float(row["value_per_customer"]))
        mlflow.log_artifact(str(csv_path))
        mlflow.log_artifact(str(plot_path))

    print("Stage 6 complete (DEV OOF only).")
    print("\nPolicy comparison at 30% and 50% email budgets:")
    sub = res_df.loc[res_df["budget"].isin([0.3, 0.5, 1.0])][
        ["budget", "policy", "value_per_customer", "se", "total_visits"]
    ]
    print(sub.to_string(index=False))
    print(f"\nSaved plot : {plot_path}")


if __name__ == "__main__":
    main()