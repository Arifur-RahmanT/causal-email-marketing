"""Stage 3: Pre-specified confirmatory subgroup HTE tests (H1-H4) with HC3 SEs & Holm control (DEV ONLY)."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

OUTCOMES = ["visit", "conversion"]


def load_dev_data(path: str | Path = "data/processed/hillstrom_dev.csv") -> pd.DataFrame:
    """Load strictly the locked 70% dev split and validate integrity."""
    df = pd.read_csv(path)
    if df.shape != (44800, 13):
        raise ValueError(f"Expected dev shape (44800, 13), got {df.shape}.")
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Unexpected missing values found in dev split.")
    return df


def test_interaction(
    df: pd.DataFrame,
    treat_arm: str,
    ctrl_arm: str,
    outcome: str,
    subgroup_mask: pd.Series,
    hypothesis_id: str,
    description: str,
) -> dict:
    """Test H0: CATE(G=1) - CATE(G=0) = 0 via OLS interaction regression with HC3 SEs."""
    in_pair = df["segment"].isin([treat_arm, ctrl_arm])
    sub = df.loc[in_pair].copy()
    g = subgroup_mask.loc[in_pair].astype(float).to_numpy()
    w = (sub["segment"] == treat_arm).astype(float).to_numpy()
    y = sub[outcome].astype(float).to_numpy()

    X_design = sm.add_constant(
        pd.DataFrame(
            {
                "w": w,
                "g": g,
                "w_x_g": w * g,
            }
        )
    )
    model = sm.OLS(y, X_design).fit(cov_type="HC3")
    ci_low, ci_high = model.conf_int().loc["w_x_g"]

    cate_g0 = float(model.params["w"])
    diff_in_cate = float(model.params["w_x_g"])
    cate_g1 = cate_g0 + diff_in_cate

    return {
        "hypothesis_id": hypothesis_id,
        "description": description,
        "comparison": f"{treat_arm} vs {ctrl_arm}",
        "outcome": outcome,
        "n_g0": int((g == 0).sum()),
        "n_g1": int((g == 1).sum()),
        "cate_g0": round(cate_g0, 6),
        "cate_g1": round(cate_g1, 6),
        "diff_in_cate": round(diff_in_cate, 6),
        "se_interaction": round(float(model.bse["w_x_g"]), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "p_value": float(model.pvalues["w_x_g"]),
    }


def build_confirmatory_tests(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run H1-H4 interaction tests on dev with Holm-Bonferroni correction per outcome family."""
    history_median = float(df["history"].median())
    recency_cutoff = 6  # fixed domain midpoint of 1-12 months

    specs = [
        (
            "H1a",
            "mens==1 amplifies Mens vs Womens E-Mail",
            "Mens E-Mail",
            "Womens E-Mail",
            df["mens"] == 1,
        ),
        (
            "H1b",
            "womens==1 amplifies Womens vs Mens E-Mail",
            "Womens E-Mail",
            "Mens E-Mail",
            df["womens"] == 1,
        ),
        (
            "H2",
            f"history>{history_median:.2f} amplifies Mens vs No E-Mail",
            "Mens E-Mail",
            "No E-Mail",
            df["history"] > history_median,
        ),
        (
            "H3",
            f"recency<={recency_cutoff} amplifies Mens vs No E-Mail",
            "Mens E-Mail",
            "No E-Mail",
            df["recency"] <= recency_cutoff,
        ),
        (
            "H4",
            "Multichannel amplifies Mens vs No E-Mail",
            "Mens E-Mail",
            "No E-Mail",
            df["channel"] == "Multichannel",
        ),
    ]

    rows: list[dict] = []
    for outcome in OUTCOMES:
        for h_id, desc, treat_arm, ctrl_arm, mask in specs:
            rows.append(
                test_interaction(
                    df=df,
                    treat_arm=treat_arm,
                    ctrl_arm=ctrl_arm,
                    outcome=outcome,
                    subgroup_mask=mask,
                    hypothesis_id=h_id,
                    description=desc,
                )
            )

    res_df = pd.DataFrame(rows)
    res_df["p_adj_holm"] = np.nan
    res_df["reject_holm_05"] = False

    # Holm-Bonferroni separately within primary (visit) and secondary (conversion) families
    for outcome in OUTCOMES:
        idx = res_df["outcome"] == outcome
        reject, p_adj, _, _ = multipletests(
            res_df.loc[idx, "p_value"].to_numpy(),
            alpha=0.05,
            method="holm",
        )
        res_df.loc[idx, "p_adj_holm"] = p_adj
        res_df.loc[idx, "reject_holm_05"] = reject

    meta = {
        "dev_only_history_median": round(history_median, 4),
        "recency_cutoff_months": recency_cutoff,
        "alpha": 0.05,
        "multiplicity_method": "holm",
        "n_tests_per_outcome_family": len(specs),
    }
    return res_df, meta


def main() -> None:
    df = load_dev_data()
    res_df, meta = build_confirmatory_tests(df)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "stage3_subgroup_tests.csv"
    summary_path = reports_dir / "stage3_summary.json"

    res_df.to_csv(csv_path, index=False)

    summary = {
        **meta,
        "rejected_visit_hypotheses": res_df.loc[
            (res_df["outcome"] == "visit") & res_df["reject_holm_05"], "hypothesis_id"
        ].tolist(),
        "rejected_conversion_hypotheses": res_df.loc[
            (res_df["outcome"] == "conversion") & res_df["reject_holm_05"], "hypothesis_id"
        ].tolist(),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    mlflow.set_experiment("stage3_confirmatory_hte")
    with mlflow.start_run(run_name="hillstrom_dev_hte_confirmatory_v1"):
        mlflow.log_params(
            {
                "history_median": meta["dev_only_history_median"],
                "recency_cutoff": meta["recency_cutoff_months"],
                "multiplicity": meta["multiplicity_method"],
            }
        )
        mlflow.log_metrics(
            {
                "n_rejected_visit": len(summary["rejected_visit_hypotheses"]),
                "n_rejected_conversion": len(summary["rejected_conversion_hypotheses"]),
            }
        )
        mlflow.log_artifact(str(csv_path))
        mlflow.log_artifact(str(summary_path))

    print("Stage 3 complete (DEV split only).")
    print(f"  Dev-only history median : ${meta['dev_only_history_median']:.2f}")
    print(f"  Rejected (visit)        : {summary['rejected_visit_hypotheses']}")
    print(f"  Rejected (conversion)   : {summary['rejected_conversion_hypotheses']}\n")
    cols = [
        "hypothesis_id",
        "outcome",
        "cate_g0",
        "cate_g1",
        "diff_in_cate",
        "se_interaction",
        "p_adj_holm",
        "reject_holm_05",
    ]
    print(res_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()