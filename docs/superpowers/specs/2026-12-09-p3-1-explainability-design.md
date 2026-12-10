# P3.1 – Model Explainability (design)

Date: 2026-12-09 (revised same day: uniform model-agnostic method, three PRs;
revised for P3.1c: fixed holdout reference rows)
Milestone: P3 – Monitoring, Explainability & Fairness (P3.1 of 4)

## Intent

A personal learning milestone, shipped gradually. P3.1 adds explanations of the
six pre-trained models while the v1.0 comparison app keeps working unchanged.
For each trained model it answers three questions:

1. **Global:** which input features influence predictions most across the test
   population?
2. **Local:** why did the model predict a particular income class for one
   individual?
3. **Comparative:** do different models rely on different features?

SHAP is the primary method; permutation importance is an independent,
model-agnostic cross-check.

P3 is split into steps shipped one at a time: P3.1 explainability, P3.2
fairness, P3.3 monitoring. P3.4 (dashboard) is folded into each step: every
step ships with its own app section rather than one dashboard at the end.
The tab bar introduced in P3.1c is the extension point: P3.2 adds a "Fairness"
tab and P3.3 a "Monitoring" tab, each self-contained with its own button and no
changes to the other tabs. (Confirmed with the user.)

## Delivery: three small PRs

| PR | Scope | Deliverable |
|---|---|---|
| P3.1a | Global explainability | Permutation importance for all six models over the 14 original features, plus a CLI report |
| P3.1b | SHAP explanations | SHAP PermutationExplainer: global summary and individual prediction explanations, plus SHAP–permutation agreement; CLI report extended with plots |
| P3.1c | Streamlit integration | "Explainability" tab with model selection |

P3.1a and P3.1b do not touch `app.py`, so the deployed app is unchanged until
P3.1c.

## Goals

1. Permutation importance per model (drop in ROC AUC when a feature is
   shuffled), over the 14 original features.
2. SHAP global importance (mean |SHAP|) and summary (beeswarm) plot per model.
3. SHAP individual prediction explanation (waterfall) for a chosen row.
4. Cross-model comparison of feature reliance, and per-model agreement between
   SHAP and permutation importance rankings.

## Non-goals

- Fairness metrics (P3.2) and drift / monitoring (P3.3).
- Retraining, changing hyperparameters, or changing saved artifacts or
  `src/training/train.py`.
- Model-specific explainers (TreeExplainer, LinearExplainer) – possible later
  optimisation for the tree models, not in P3.1.
- LIME, partial dependence plots.

## Anti-goals (failure even if it "works")

- The existing comparison flow becomes slower, changes behaviour, or breaks.
  Nothing explainability-related runs unless the user clicks its button.
- Explanations in one-hot column space; everything is over the 14
  `FEATURE_COLUMNS`.
- Presenting permutation importance and SHAP values as the same quantity –
  they measure different things (score drop vs. contribution to P(>50K)).

## Constraints

- Inference only: saved pipelines in `artifacts/` plus labelled data (the
  uploaded CSV in the app; a CSV path in the CLI). Never retrains.
- Deployed on Streamlit Community Cloud (limited CPU/RAM).
- Pipelines are `Pipeline([("prep", ColumnTransformer), ("clf", model)])` and
  accept a raw DataFrame with `FEATURE_COLUMNS`; both methods use that
  interface, so the six models are treated identically.
- `sex` and `race` are model inputs, so their influence will be visible; the
  UI/report states this neutrally and points to P3.2.
- Dependencies pinned with `~=`. New: `shap~=0.54.1` (dry-run install in the
  venv adds only shap, slicer, cloudpickle, tqdm; numpy 2.4.1, scikit-learn
  1.8.0, xgboost 3.1.3 unchanged). Added in P3.1b.
- CI runs `pytest -q` on Python 3.12; tests use small samples.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A1 (first pick, superseded) | Per-model explainers: TreeExplainer / LinearExplainer / Kernel for KNN, NB; one-hot SHAP summed back to features | Fast for tree models; mixed output units (probability vs log-odds) make comparisons awkward; more code paths |
| **A2 (picked)** | One model-agnostic method for all six: SHAP PermutationExplainer on `predict_proba`, permutation importance as cross-check; TreeExplainer maybe later | Identical treatment and units for every model, no one-hot aggregation, simpler code; slower (sampling + caching needed) |
| B | Precompute offline at training time | Fast, but only explains the holdout and adds artifacts to keep in sync |
| C | Permutation importance only | No per-row explanations |

The user chose **A2**: live in the app (kept from A1), uniform model-agnostic
methods.

## Design

### Permutation importance (P3.1a)

- `sklearn.inspection.permutation_importance(pipeline, X, y, scoring="roc_auc",
  n_repeats=5, random_state=RANDOM_STATE)` on raw `X[FEATURE_COLUMNS]`;
  importances are per original feature by construction.
- Run on a seeded sample of up to `PERMUTATION_SAMPLE_SIZE` rows (start 2000).
- Result: mean and std of the AUC drop per feature.
- ROC AUC needs both classes; on single-class data permutation importance is
  skipped with a clear message (SHAP in P3.1b still works). (My call: AUC is
  threshold-independent and matches the comparison table.)

### SHAP (P3.1b)

- `shap.PermutationExplainer` on
  `f(rows) = pipeline.predict_proba(to_frame(rows))[:, 1]`, where `to_frame`
  rebuilds a DataFrame with `FEATURE_COLUMNS` and restores numeric dtypes.
- Masker: independent masker over a background ("reference") sample of
  `EXPLAIN_BACKGROUND_SIZE` rows. If shap's masker cannot handle string
  (object) columns, categoricals are ordinal-encoded for masking and decoded
  inside `f`.
- **Reference rows (decided by the user for P3.1c):** a fixed, seeded sample
  of `EXPLAIN_BACKGROUND_SIZE` rows from the training holdout
  (`artifacts/holdout_test.csv`), not from the uploaded file. Explanations
  therefore don't depend on upload size (a 1-row upload is explained
  meaningfully) and the baseline is "the average holdout row". Used by both
  the app and the CLI report, so the same row gets the same explanation in
  both. Replaces P3.1b's sample-from-upload background and its small-file
  note.
- Output units for every model: **probability of >50K**. Base value + sum of
  SHAP values ≈ the model's P(>50K) for that row.
- Explain a seeded sample of up to `EXPLAIN_SAMPLE_SIZE` rows (start 100) for
  the global view; a single chosen row is explained on demand for the local
  view.
- Because units are shared, mean |SHAP| is directly comparable across models.
- Agreement: Spearman rank correlation between a model's mean |SHAP| and its
  permutation importance over the 14 features, shown per model.

### CLI report (P3.1a, extended in P3.1b)

`python -m src.explainability.report [CSV] [--models NAME ...] [--out DIR]`
(default CSV `artifacts/holdout_test.csv`, all models). Prints tables with
`tabulate` (already a dependency): permutation importance per model (P3.1a),
mean |SHAP| per model and SHAP–permutation agreement (P3.1b). In P3.1b, with
`--out`, saves beeswarm PNGs per model (and a waterfall for `--row N`).
Gives each PR a visible result before the app changes. (My call; `reports/`
added to `.gitignore`.)

### Streamlit tab (P3.1c)

- Page split into `st.tabs(["Model comparison", "Explainability"])` once a CSV
  is loaded; existing comparison code moves into the first tab unchanged.
- Explainability tab uses the models selected in the sidebar, and its own
  **Explain selected models** button. Per model (expander): permutation
  importance bar chart, SHAP bar and beeswarm. Then cross-model comparison
  (mean |SHAP| table features × models, permutation importance table, and
  agreement per model). Then "Explain a single prediction": model select and
  row picker (1…N, matching the uploaded file) → waterfall with predicted
  P(>50K) and actual label.
- Results cached with `st.cache_data` keyed on model name, artifact mtime and
  the sampled data.
- ~~Known, accepted limitation: buttons are true for one rerun only, so the
  explain button clears comparison results and vice versa.~~ Fixed after
  P3.1c at the user's request: each button records the request in
  `st.session_state` and its section keeps rendering (from cache) until the
  uploaded data or model selection changes. After the first "Explain this
  row" click the waterfall follows the row/model pickers.

### Code layout

- `src/explainability/__init__.py`
- `src/explainability/permutation.py` (P3.1a)
- `src/explainability/shap_explain.py` (P3.1b)
- `src/explainability/report.py` – CLI (P3.1a, extended in P3.1b)
- Settings constants in `config/settings.py`.
- `app.py` changes only in P3.1c. README updated in each PR.

### Testing

- P3.1a: importances cover exactly the 14 features for every model; seeded
  runs are reproducible; single-class data raises a clear error; the CLI runs
  on a small sample.
- P3.1b: SHAP values shape (n, 14) for every model; additivity (base + sum ≈
  P(>50K), loose tolerance); robust to tiny uploads, unseen categories,
  missing values; agreement in [-1, 1].
- P3.1c: tabs render; explain runs without exception; single-class upload
  works (SHAP shown, permutation skipped with message); row picker bounded;
  all existing app tests pass unchanged.

## Left to the builder

- Final sample sizes, tuned so explaining all six models on the holdout stays
  under ~30 s per model locally (KNN and Random Forest are the slow ones).
- `max_evals` for PermutationExplainer (default is fine unless too slow).
- Chart styling, row picker widget details.
- Beeswarm: categorical features show grey (no numeric value to colour by);
  mention in a caption.
