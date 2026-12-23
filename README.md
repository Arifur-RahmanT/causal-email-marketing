# Causal Inference, HTE & Policy Learning: Hillstrom Email Marketing RCT

[![CI](https://github.com/Arifur-RahmanT/causal-email-marketing/actions/workflows/ci.yml/badge.svg)](https://github.com/Arifur-RahmanT/causal-email-marketing/actions/workflows/ci.yml)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://causal-email-marketing-hillstrom.streamlit.app/)

An end-to-end, statistically rigorous causal inference pipeline and interactive **Streamlit dashboard** evaluating the **MineThatData Hillstrom Email Marketing RCT** (64,000 customers, 3 arms: `No E-Mail`, `Mens E-Mail`, `Womens E-Mail`).

**Live Dashboard:** [causal-email-marketing-hillstrom.streamlit.app](https://causal-email-marketing-hillstrom.streamlit.app/)
---

## 1. Executive Summary & Business Problem
Marketing teams often rely on *predictive* models ("who is likely to buy?") rather than *causal* models ("who will buy **because** we emailed them?"). Using a randomized controlled trial of **64,000 customers**, this project answers three core business questions:

1. **Overall Impact (ATE):** Did sending promotional emails causally increase website visits, purchases (conversions), and dollar spend?
2. **Who Responds Best (HTE):** Do specific customer segments respond differently—especially when matching email creative to past category affinity (`mens` vs. `womens`)?
3. **Budget-Constrained Targeting (Policy Learning):** Under a capped email budget (e.g., 30% or 50% of customers), can causal ML uplift models outperform a simple past-spend (RFM) heuristic?

### Headline Verdict
> On the locked 30% `eval` set, complex causal ML *within a single email arm* barely matched a simple past-spend heuristic—consistent with a borderline BLP calibration test (`p = 0.065`). The strongest, out-of-sample verified business win was **cross-arm affinity matching**: sending Men's emails to past men's buyers (`+7.79 pp`, `p = 4.5e-09`) and Women's emails to past women's buyers (`+5.11 pp`, `p = 9.8e-05`).

---

## 2. Pipeline Architecture
The pipeline separates **exploration (`dev`)** from **confirmatory evaluation (`eval`)** and saves all intermediate artifacts in `reports/` so the Streamlit dashboard loads instantaneously without retraining.

```text
Raw Hillstrom RCT (64,000 rows, 3 arms)
  │
  ├─► Stage 0: Stratified 70/30 Split & Pre-Analysis Plan
  │     ├── dev (44,800 rows) ──► Used for EDA, modeling, tuning & selection
  │     └── eval (19,200 rows) ──► Locked away until Stage 7 (single-pass test)
  │
  ├─► Stage 1: Balance & Data Diagnostics (dev only)
  │     └── Max |SMD| = 0.021, Omnibus AUC = 0.495; flagged heavy-tailed spend
  │
  ├─► Stage 2: Baseline ATE Estimation (dev)
  │     └── Difference-in-Means & Lin (2013) + HC3 SEs + Holm-Bonferroni
  │
  ├─► Stage 3: Pre-Specified Subgroup HTE Tests (H1–H4, dev)
  │     └── OLS Interaction (W × G) + HC3 SEs + Holm-Bonferroni
  │
  ├─► Stage 4: Causal ML Meta-Learners (5-fold cross-fitting on dev)
  │     └── S-Learner, T-Learner, X-Learner predicting individual lift τ̂(x)
  │
  ├─► Stage 5: Ranking & Calibration Evaluation (dev OOF)
  │     └── Qini Curves, Decile Uplift & BLP Test (Chernozhukov et al., 2018)
  │
  ├─► Stage 6: Budget-Constrained Policy Value (dev OOF)
  │     └── Inverse Propensity Weighting (IPW) across budgets vs. RFM & Random
  │
  └─► Stage 7: One-Shot Confirmatory Evaluation (locked eval)
        └── Replicates ATEs, affinity HTE, and evaluates frozen S-Learner
```

---

## 3. Model & Methodology Descriptions

### Statistical Inference (Stages 1–3)
* **Randomization & Balance Check:** Evaluated pre-treatment balance across all three arms using **Standardized Mean Difference (SMD)** and an **Omnibus Classifier AUC**. Both confirmed clean randomization (`Max |SMD| = 0.021`, `AUC = 0.495`).
* **ATE Estimation:** Computed **unadjusted Difference-in-Means** and **Lin (2013) regression adjustment** (centers covariates and interacts them with treatment) to reduce variance without introducing bias. All standard errors use **HC3 heteroskedasticity-consistent covariance** to handle binary outcomes and skewed spend.
* **Multiple-Testing Control:** Applied **Holm-Bonferroni correction** across arm pairs and outcomes (Stage 2) and across pre-specified subgroup hypotheses `H1–H4` (Stage 3) to control the family-wise error rate at 5%.
* **Heavy-Tail Sensitivity:** Added a winsorized spend outcome (`spend_w995`) capped at the `dev`-only 99.5th percentile (`$61.03`) to verify whether extreme orders drive dollar lifts.

### Causal ML Meta-Learners (Stages 4–5)
Trained on `Mens E-Mail` vs. `No E-Mail` (`visit`) using **5-fold cross-fitting** so every customer's predicted uplift $\hat{\tau}(x)$ is strictly out-of-fold:
* **S-Learner (Single Model):** Fits one shared model $\hat{\mu}(x, w)$ with the treatment indicator $w$ as a feature; estimates $\hat{\tau}_S(x) = \hat{\mu}(x, 1) - \hat{\mu}(x, 0)$. Low variance, well-suited when treatment heterogeneity is subtle.
* **T-Learner (Two Models):** Fits separate models $\hat{\mu}_1(x)$ on treated and $\hat{\mu}_0(x)$ on control; estimates $\hat{\tau}_T(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)$. More flexible, but higher variance.
* **X-Learner (Cross-Imputed):** Uses T-Learner base predictions to impute individual treatment effects, fits second-stage models on those imputed effects, and blends them with propensity weights.

### Evaluation & Policy Learning (Stages 5–6)
* **Qini Curve / Coefficient:** Measures cumulative incremental visits gained by targeting high-scoring customers first compared to random selection.
* **Best Linear Predictor (BLP) Calibration:** Formally regresses observed outcomes on centered treatment interacted with predicted uplift scores (Chernozhukov et al., 2018) to test whether predicted heterogeneity reflects real signal ($\beta_{\text{het}} > 0$) or noise.
* **IPW Policy Value:** Uses known randomized treatment propensities to unbiasedly estimate total incremental visits under budget caps (`30%`, `50%`, `100%`), benchmarking the frozen ML model against **Random targeting** and a **simple `history` RFM rule**.

---

## 4. Key Results Summary

### Replicated Average Treatment Effects (Locked 30% `eval`)
* **Men's E-Mail vs. No E-Mail:** `+7.57 pp` on visits (~76 extra visits / 1,000 emails), `+0.67 pp` on purchases (~6.7 extra orders / 1,000 emails), `+$0.54` raw spend lift.
* **Women's E-Mail vs. No E-Mail:** `+4.43 pp` on visits (~44 extra visits / 1,000 emails), plus replicated conversion and spend lifts on locked `eval`.
* **Outlier Warning (`dev`):** Only `404 / 44,800` customers spent > `$0` (max order: `$499`). Capping spend at `$61.03` dropped raw Men's spend lift from `+$0.86` to `+$0.32`.

### Subgroup HTE & Meta-Learner Performance
* **Affinity Matching (Locked `eval`, `visit`):**
  * **H1a (`mens == 1`):** `+7.79 pp` extra lift (`p = 4.5e-09`).
  * **H1b (`womens == 1`):** `+5.11 pp` extra lift (`p = 9.8e-05`).
  * **H2 (`history`), H3 (`recency`), H4 (`channel`):** All null after Holm-Bonferroni (`p_Holm > 0.35` on `dev`).
* **Meta-Learner Comparison (`dev` OOF):**
  * **S-Learner:** Qini `24.02`, BLP slope `0.300` (`p = 0.065`) — *selected & frozen for `eval`*.
  * **T-Learner:** Qini `15.68`.
  * **X-Learner:** Qini `1.91`.
* **Policy Value Comparison (Locked `eval`, IPW):**
  * **30% Budget:** S-Learner (`348` visits) **tied** `history` RFM (`348` visits), both beating Random (`290` visits) by `+58` visits.
  * **50% Budget:** `history` RFM (`534` visits) slightly **beat** S-Learner (`480` visits) and Random (`484` visits).

---

## 5. Limitations
1. **Low Conversion & Heavy-Tailed Spend:** With only `~0.9%` conversion and extreme revenue outliers, statistical power for HTE and uplift modeling on `conversion` and `spend` is limited—forcing us to use `visit` as the primary proxy outcome.
2. **Binary Uplift Focus:** The meta-learners in Stages 4–6 modeled `Mens E-Mail` vs. `No E-Mail` only, rather than directly optimizing the **3-arm assignment problem** (`No E-Mail` vs. `Mens` vs. `Womens`).
3. **No Contact Cost / Unsubscribe Penalty:** Policy value optimizes incremental visits without subtracting email send costs, fatigue, or unsubscribe risk.
4. **Continuous Budget Slider (Interpolated Checkpoints):** The dashboard slider moves continuously from `5%` to `100%` in `1%` steps, smoothly interpolating (`np.interp`) between the exact locked `eval` IPW checkpoints at `0%`, `30%`, `50%`, and `100%` (clearly flagged in the UI).

---

## 6. Future Deep Dives & Next Steps
* **Multi-Arm Policy Learning:** Implement a **multi-treatment Doubly Robust (DR) / Causal Forest** policy that simultaneously chooses among `No E-Mail`, `Mens E-Mail`, and `Womens E-Mail` per customer—capturing the strong cross-arm affinity signal directly in a single decision rule.
* **Profit-Aware Optimization:** Model expected net profit (`Expected Conversion × Predicted Order Value − Contact Cost`) using two-part hurdle models to handle zero-inflated spend.
* **Richer Feature Space:** Incorporate time-since-last-category-purchase, interaction terms, and Bayesian shrinkage to stabilize subgroup estimates on rare conversions.
* **Uncertainty Quantification on Policy Curves:** Add bootstrap confidence bands around the IPW policy value curves across all budget thresholds.

---

## 7. Interactive Streamlit Dashboard (`app.py`)
1. **Overall Impact:** Compact 3×2 KPI grid comparing Men's and Women's Email lifts (`Locked Eval`), plain-English takeaways, and a `dev` vs. `eval` table.
2. **Who Responds Best? (HTE):** Interactive subgroup dumbbell plot (`visit` vs. `conversion`) and replicated affinity table.
3. **ML Model Quality:** High-resolution Qini curve, BLP calibration summary, and decile uplift chart across S-, T-, and X-Learners.
4. **Budget Simulator:** Continuous `5%–100%` budget slider comparing Causal ML (S-Learner), Past Spend (RFM), and Random targeting via IPW.
5. **Plain-English Guide:** Card-based glossary explaining every statistical term without truncation.

---

## 8. Repository Structure
```text
├── app.py                   # Interactive Streamlit dashboard
├── requirements.txt         # Python dependencies
├── reports/                 # Saved pipeline tables, metrics JSON, and Qini plot
└── src/                     # Pipeline stages 0–7 (split, balance, ATE, HTE, ML, policy, eval)
```