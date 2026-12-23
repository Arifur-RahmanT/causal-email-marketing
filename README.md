# Causal Inference, HTE & Budget-Constrained Policy Learning (Hillstrom Email Marketing)

An end-to-end, reproducible causal inference pipeline evaluating the MineThatData **Hillstrom Email Marketing RCT** (`64,000` customers across 3 arms: `No E-Mail`, `Mens E-Mail`, `Womens E-Mail`).

Designed with strict separation between exploration and confirmation: a **pre-registered Pre-Analysis Plan (`pre_analysis_plan.md`)**, a **SHA-256-locked 70% `dev` / 30% `eval` split**, cross-fitted meta-learners, and a **one-shot confirmatory evaluation** on the holdout set.

---

## Key Findings (Executive Summary)

1. **Both email campaigns significantly lift visits, conversions, and spend** on both `dev` and the locked `eval` set, with `Mens E-Mail` delivering the strongest overall lift (`+7.57 pp` on `visit`, `+0.67 pp` on `conversion`, `+$0.54` on `spend` on `eval`).
2. **Heavy-tail spend matters:** Only `404 / 44,800` dev customers had `spend > $0` (max `$499`). Capping `spend` at the dev-only 99.5th percentile (`$61.03`) cut the estimated `Mens E-Mail` lift from `+$0.86` to `+$0.32`—explaining why the raw `eval` lift landed at `+$0.54`.
3. **Cross-arm affinity heterogeneity (`H1a`, `H1b`) is real and replicates out-of-sample:** Matching email creative to prior category purchase (`mens == 1` → `Mens E-Mail`, `womens == 1` → `Womens E-Mail`) strongly survived Holm-Bonferroni correction on `dev` and replicated on `eval` (`p < 1e-4`).
4. **Honest ML reality check:** Within a single email arm (`Mens E-Mail` vs. `No E-Mail`), cross-fitted CATE meta-learners (`S-`, `T-`, `X-Learner`) showed only borderline heterogeneity (`S-Learner` BLP `p = 0.065` on `dev`) and did **not** beat a simple `history` RFM heuristic at a `50%` email budget on `eval`.

---

## Methodology & Pipeline Stages

| Stage | Script | Purpose | Key Safeguards |
| :--- | :--- | :--- | :--- |
| **0. Design Lock** | `src/stage0_split.py` | Stratified 70/30 `dev`/`eval` split (`44,800` / `19,200`) | SHA-256 manifest, `pre_analysis_plan.md` |
| **1. Balance & EDA** | `src/stage1_eda_balance.py` | Pre-treatment covariate balance & `spend` tail quantiles | Dev only; Max `|SMD| = 0.021`, Omnibus AUC `= 0.495` |
| **2. Baseline ATE** | `src/stage2_baseline_ate.py` | Pairwise unadjusted & Lin (2013) regression-adjusted ATE | HC3 robust SEs, Holm-Bonferroni, dev-only winsorisation |
| **3. Confirmatory HTE** | `src/stage3_confirmatory_hte.py` | Interaction tests for pre-specified H1–H4 (`visit`, `conversion`) | Treatment × subgroup interaction + Holm-Bonferroni |
| **4. Meta-Learners** | `src/stage4_meta_learners.py` | `Mens` vs. `No E-Mail` (`visit`) CATEs (`S-`, `T-`, `X-Learner`) | 5-fold cross-fitting (`HistGradientBoosting`) |
| **5. Uplift Eval** | `src/stage5_uplift_eval.py` | Qini curves, decile uplift table, and BLP calibration | Out-of-fold `dev` only; HC3 BLP test |
| **6. Policy Value** | `src/stage6_policy_value.py` | Budget-constrained targeting (`20%`–`100%`) vs. `history` & `random` | Unbiased IPW transformed outcomes |
| **7. One-Shot Eval** | `src/stage7_eval_once.py` | Frozen confirmatory test on the locked 30% `eval` split | Run once; no post-hoc tuning |

---

## Results: `dev` vs. Locked `eval`

### 1. Headline ATE Confirmation

| Comparison | Outcome | `dev` ATE (Lin, HC3) | `eval` ATE (unadj., HC3) | `eval` p-value |
| :--- | :--- | :---: | :---: | :---: |
| `Mens E-Mail` vs. `No E-Mail` | `visit` | `+0.0764` | **`+0.0757`** | `5.4e-34` |
| `Mens E-Mail` vs. `No E-Mail` | `conversion` | `+0.0068` | **`+0.0067`** | `6.5e-05` |
| `Mens E-Mail` vs. `No E-Mail` | `spend` | `+$0.8625` | **`+$0.5405`** | `0.0335` |
| `Womens E-Mail` vs. `No E-Mail` | `visit` | `+0.0459` | **`+0.0443`** | `1.0e-13` |

### 2. Affinity Heterogeneity Replication (`visit`)

| Hypothesis | Definition | `dev` ΔCATE | `eval` ΔCATE | `eval` p-value |
| :--- | :--- | :---: | :---: | :---: |
| **H1a** | `mens == 1` (`Mens` vs. `Womens E-Mail`) | `+0.0569` | **`+0.0779`** | `4.5e-09` |
| **H1b** | `womens == 1` (`Womens` vs. `Mens E-Mail`) | `+0.0476` | **`+0.0511`** | `9.8e-05` |

*(H2 `history`, H3 `recency`, and H4 `channel` did not survive Holm-Bonferroni correction on `dev`.)*

### 3. Meta-Learner Ranking & Calibration (`dev` OOF, `Mens` vs. `No E-Mail`, `visit`)

| Learner | Qini Coefficient | BLP Mean ATE | BLP Heterogeneity Slope (`β₂`) | BLP `p_het` |
| :--- | :---: | :---: | :---: | :---: |
| **S-Learner (`cate_s`)** | **`24.018`** | `0.0765` | `0.3004` | `0.0654` |
| T-Learner (`cate_t`) | `15.680` | `0.0769` | `0.1551` | `0.3057` |
| X-Learner (`cate_x`) | `1.908` | `0.0765` | `0.1914` | `0.5169` |

### 4. Budget-Constrained Policy Value on Locked `eval` (IPW, `Mens` vs. `No E-Mail`, `visit`)

| Budget | Policy | Value / Customer | SE | Est. Incremental Visits |
| :---: | :--- | :---: | :---: | :---: |
| `30%` | `cate_s` (frozen S-Learner) | `0.0272` | `0.0042` | `348.0` |
| `30%` | `history` (RFM heuristic) | `0.0272` | `0.0042` | `348.0` |
| `30%` | `random` | `0.0227` | `0.0020` | `290.4` |
| `50%` | `cate_s` (frozen S-Learner) | `0.0375` | `0.0051` | `480.0` |
| `50%` | **`history` (RFM heuristic)** | **`0.0418`** | `0.0052` | **`534.0`** |
| `50%` | `random` | `0.0379` | `0.0034` | `484.0` |
| `100%` | All policies | `0.0757` | `0.0068` | `968.0` |

---

## Tech Stack & Reproducibility

* **Python 3.12**, `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, **MLflow** (local experiment tracking)
* Raw data is excluded from Git; place the MineThatData Hillstrom CSV at `data/raw/` and run the pipeline in order:

```bash
python src/stage0_split.py
python src/stage1_eda_balance.py
python src/stage2_baseline_ate.py
python src/stage3_confirmatory_hte.py
python src/stage4_meta_learners.py
python src/stage5_uplift_eval.py
python src/stage6_policy_value.py
python src/stage7_eval_once.py