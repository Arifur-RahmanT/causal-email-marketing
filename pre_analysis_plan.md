# Pre-Analysis Plan — Project 2 (v2): Causal Email Marketing

## 1. Integrity Statement
Because the Hillstrom MineThatData dataset is publicly available, this plan is
**specified in repository history** prior to running any heterogeneity or policy
modeling—it is not a formally preregistered clinical or field trial.

## 2. Dataset Roles
- **Primary dataset (Hillstrom, 64,000 rows):** Multi-arm email experiment
  (`No E-Mail`, `Mens E-Mail`, `Womens E-Mail`) used for ATE, HTE/CATE,
  continuous spend/profit modeling, and budget-constrained policy evaluation.
- **Secondary dataset (Criteo, Stage 9 only):** Large-reference validation used
  solely to benchmark subsampling stability and estimator behavior.

## 3. Data Split Lock
- **Split ratio:** 70% development (`44,800` rows) / 30% locked evaluation (`19,200` rows).
- **Stratification:** Joint key `(segment, conversion)` to preserve rare conversion
  rates across all three treatment arms.
- **Random seed:** `42` (verified via SHA-256 hashes in `data/processed/split_manifest.json`).
- **Firewall rule:** All EDA, winsorisation caps, feature engineering, nuisance
  models, CATE tuning, and policy selection use `dev` only. `eval` is touched
  once at final evaluation.

## 4. Outcome Hierarchy
1. **Heterogeneity detection:** `visit` (primary higher-signal binary outcome)
   and `conversion` (rare binary outcome, ~0.9%).
2. **Economic / policy evaluation:** `spend` (continuous; winsorisation
   percentiles estimated strictly on `dev`).

## 5. Confirmatory Hypotheses (H1–H4)
- **H1 (Affinity matching):** Customers with prior `mens=1` purchase history
  respond more strongly to `Mens E-Mail` than to `Womens E-Mail` (and vice
  versa for `womens=1`).
- **H2 (Prior spend / history):** Higher historical spend (`history`) amplifies
  incremental lift from email outreach relative to `No E-Mail`.
- **H3 (Recency):** More recently active customers (`recency`) exhibit larger
  incremental `visit` / `conversion` lift than lapsed customers.
- **H4 (Channel):** Prior purchase channel (`Web`, `Phone`, `Multichannel`)
  moderates email responsiveness.

## 6. Multiplicity & Decision Rule
- Confirmatory subgroup tests use **Holm-Bonferroni** correction at $\alpha = 0.05$.
- Exploratory discoveries from flexible CATE learners are labeled exploratory
  and evaluated strictly out-of-sample / on the locked `eval` set.
- **Null-result acceptance:** Finding little or no exploitable heterogeneity
  beyond simple targeting rules is treated as a valid scientific result.