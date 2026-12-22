"""Stage 0: Design lock and reproducible 70/30 stratified split for Hillstrom."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import mlflow
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    """Load YAML configuration."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_and_validate_raw(
    path: str | Path,
    expected_shape: tuple[int, int],
    expected_columns: list[str],
) -> pd.DataFrame:
    """Load raw Hillstrom CSV, validate schema/integrity, and attach stable row_id."""
    df = pd.read_csv(path)

    if df.shape != tuple(expected_shape):
        raise ValueError(f"Expected shape {tuple(expected_shape)}, got {df.shape}.")

    missing_cols = set(expected_columns) - set(df.columns)
    extra_cols = set(df.columns) - set(expected_columns)
    if missing_cols or extra_cols:
        raise ValueError(
            f"Column mismatch. Missing: {sorted(missing_cols)}, Extra: {sorted(extra_cols)}."
        )

    n_missing = int(df.isna().sum().sum())
    if n_missing != 0:
        raise ValueError(f"Expected 0 missing values in raw data, found {n_missing}.")

    # Stable identifier tracing every row back to the untouched source file
    df = df.copy()
    df.insert(0, "row_id", range(len(df)))
    return df


def hash_ids(ids: Iterable[int]) -> str:
    """Compute a deterministic SHA-256 hex digest from a collection of row IDs."""
    payload = ",".join(map(str, sorted(ids))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def create_locked_split(
    df: pd.DataFrame,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a single 70/30 split stratified on (segment, conversion)."""
    strata = df["segment"].astype(str) + "_" + df["conversion"].astype(str)

    dev_df, eval_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=strata,
    )

    return dev_df.reset_index(drop=True), eval_df.reset_index(drop=True)


def _summarize_split(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Compute per-arm row counts, visit rates, conversion rates, and mean spend."""
    summary: dict[str, dict[str, float | int]] = {}
    for arm, group in df.groupby("segment", sort=True):
        summary[str(arm)] = {
            "n_rows": int(len(group)),
            "visit_rate": round(float(group["visit"].mean()), 6),
            "conversion_rate": round(float(group["conversion"].mean()), 6),
            "mean_spend": round(float(group["spend"].mean()), 4),
        }
    return summary


def verify_split(
    dev_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    full_df: pd.DataFrame,
    seed: int,
    test_size: float,
) -> dict:
    """Assert zero leakage/overlap and build the split manifest."""
    if len(dev_df) + len(eval_df) != len(full_df):
        raise AssertionError(
            f"Row count mismatch: {len(dev_df)} + {len(eval_df)} != {len(full_df)}."
        )

    dev_ids = set(dev_df["row_id"])
    eval_ids = set(eval_df["row_id"])
    overlap = dev_ids.intersection(eval_ids)
    if overlap:
        raise AssertionError(f"Detected {len(overlap)} overlapping row_ids between splits.")

    return {
        "seed": seed,
        "test_size": test_size,
        "n_total": int(len(full_df)),
        "n_dev": int(len(dev_df)),
        "n_eval": int(len(eval_df)),
        "dev_hash": hash_ids(dev_ids),
        "eval_hash": hash_ids(eval_ids),
        "dev_by_arm": _summarize_split(dev_df),
        "eval_by_arm": _summarize_split(eval_df),
    }


def log_to_mlflow(manifest: dict, manifest_path: Path, experiment: str, run_name: str) -> None:
    """Log split parameters, key metrics, and manifest artifact to local MLflow."""
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "seed": manifest["seed"],
                "test_size": manifest["test_size"],
                "dev_hash": manifest["dev_hash"][:16],
                "eval_hash": manifest["eval_hash"][:16],
            }
        )
        mlflow.log_metrics(
            {
                "n_total": manifest["n_total"],
                "n_dev": manifest["n_dev"],
                "n_eval": manifest["n_eval"],
            }
        )
        mlflow.log_artifact(str(manifest_path))


def main() -> None:
    cfg = load_config()

    full_df = load_and_validate_raw(
        path=cfg["raw_data_path"],
        expected_shape=tuple(cfg["expected_shape"]),
        expected_columns=cfg["expected_columns"],
    )

    dev_df, eval_df = create_locked_split(
        df=full_df,
        test_size=cfg["test_size"],
        seed=cfg["random_seed"],
    )

    manifest = verify_split(
        dev_df=dev_df,
        eval_df=eval_df,
        full_df=full_df,
        seed=cfg["random_seed"],
        test_size=cfg["test_size"],
    )

    # Ensure output directories exist
    dev_path = Path(cfg["dev_path"])
    eval_path = Path(cfg["eval_path"])
    manifest_path = Path(cfg["split_manifest_path"])
    dev_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    dev_df.to_csv(dev_path, index=False)
    eval_df.to_csv(eval_path, index=False)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log_to_mlflow(
        manifest=manifest,
        manifest_path=manifest_path,
        experiment=cfg["mlflow_experiment"],
        run_name=cfg["mlflow_run_name"],
    )

    print("Stage 0 split complete.")
    print(f"  dev rows : {manifest['n_dev']} | hash: {manifest['dev_hash'][:16]}...")
    print(f"  eval rows: {manifest['n_eval']} | hash: {manifest['eval_hash'][:16]}...")
    print(f"  manifest : {manifest_path}")


if __name__ == "__main__":
    main()