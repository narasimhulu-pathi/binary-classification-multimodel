# P3.1 – Model Explainability (design)

Date: 2026-12-09
Milestone: P3 – Monitoring, Explainability & Fairness (P3.1 of 4)

## Intent

A personal learning milestone, shipped gradually. P3.1 adds SHAP-based
explanations of the six pre-trained models to the Streamlit app, so the user
learns how the standard explainers work (tree, linear, model-agnostic) and why
they differ, while the v1.0 comparison app keeps working unchanged.

P3 is split into four steps shipped one at a time: P3.1 explainability,
P3.2 fairness, P3.3 monitoring. P3.4 (dashboard) is folded into each step:
every step ships with its own app section rather than one dashboard at the end
(my call, user can override).
The tab bar introduced here is the extension point: P3.2 adds a "Fairness" tab
and P3.3 a "Monitoring" tab, each self-contained with its own button and no
changes to the other tabs. (Confirmed with the user.)

## Goals

1. Global feature importance per model (mean |SHAP| per original feature).
2. SHAP summary (beeswarm) plot per model.
3. Individual prediction explanation (waterfall) for a row the user picks.
4. Cross-model comparison of which features matter most.

## Non-goals

- Fairness metrics (P3.2) and drift / monitoring (P3.3).
- Retraining, changing model hyperparameters, or changing saved artifacts or
  `src/training/train.py`.
- Other explanation methods (LIME, partial dependence, permutation importance).

## Anti-goals (failure even if it "works")

- The existing comparison flow becomes slower, changes behaviour, or breaks.
  Nothing SHAP-related runs unless the user clicks the explain button.
- Comparing raw SHAP values across models as if they shared units (see
  "Units" below).
- Explanations in one-hot column space (`cat__occupation_Sales`, …) that are
  unreadable; everything shown is in terms of the 14 original features.

## Constraints

- Inference only: explanations use the saved pipelines in `artifacts/` and the
  uploaded labelled CSV; the app never retrains.
- Deployed on Streamlit Community Cloud (limited CPU/RAM); must stay responsive.
- Pipelines are `Pipeline([("prep", ColumnTransformer), ("clf", model)])`.
  The preprocessor one-hot encodes 8 categorical columns (sparse output except
  for Naive Bayes, which uses `dense=True`).
- `sex` and `race` are model inputs, so their influence will be visible; the UI
  states this neutrally and points to P3.2 for fairness analysis.
- Pinned dependency style: `~=` in `requirements.txt`. New dependency:
  `shap~=0.54` (latest on PyPI; compatibility with numpy 2.4 / scikit-learn
  1.8 / xgboost 3.1 must be verified when installing – pick the newest
  compatible minor if 0.54 is not).
- Tests run on CI (`pytest -q`, Python 3.12); new tests must keep CI time
  reasonable.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (picked)** | SHAP computed live in the app on the uploaded CSV, per-model-appropriate explainer, behind a separate button | Explains whatever data is uploaded, supports per-row explanations, teaches the explainer families. Slow for KNN/NB → sampling + caching. |
| B | SHAP precomputed offline at training time, saved to `artifacts/` | Fast and deterministic, but only explains the holdout, per-row explanations limited to saved rows, more artifacts to keep in sync. |
| C | Permutation importance + partial dependence only, no SHAP | No new dependency, uniform across models, but no per-row explanations and none of the SHAP plots the roadmap asks for. |

The user picked **A**.

## Design

### Explainer per model

| Model | Explainer | Space explained | Output units |
|---|---|---|---|
| Decision Tree | `shap.TreeExplainer` | transformed (one-hot) | probability of >50K |
| Random Forest | `shap.TreeExplainer` | transformed | probability of >50K |
| XGBoost | `shap.TreeExplainer` | transformed | log-odds of >50K |
| Logistic Regression | `shap.LinearExplainer` (background = transformed sample) | transformed | log-odds of >50K |
| K-Nearest Neighbors | model-agnostic (`shap.KernelExplainer` or `PermutationExplainer`) on `pipeline.predict_proba(raw)[:, 1]` | raw 14 features | probability of >50K |
| Naive Bayes (Gaussian) | same as KNN | raw 14 features | probability of >50K |

- Tree/linear explainers run on `pipeline["prep"].transform(X)` (densified if
  needed by SHAP) with names from `get_feature_names_out()`, and their values
  are then **aggregated back to the 14 original features by summing** the
  columns that belong to each feature (SHAP values are additive, so the sum is
  exact). The mapping is derived from the ColumnTransformer
  (`num__age`, `cat__occupation_Sales` → `occupation`, …), not by string
  guessing on arbitrary prefixes.
- Model-agnostic explainers wrap the full pipeline so they work directly on
  the 14 raw features (a wrapper rebuilds a DataFrame with `FEATURE_COLUMNS`
  before calling `predict_proba`). No aggregation needed. Background: a small
  seeded sample of the uploaded rows (~50). These are labelled
  "approximate" in the UI.
- The units differ per model; each model's plots state their units on the
  axis/caption.

### Sampling and performance

- Explanations run on a seeded (`RANDOM_STATE`) random sample of the uploaded
  rows: up to ~500 rows for tree/linear models, ~100 for model-agnostic ones.
  Sizes live as constants in `config/settings.py`.
- Results are cached with `st.cache_data`, keyed on model name, artifact
  mtime (same pattern as `trained_model`) and the sampled data.
- If the upload has fewer rows than the cap, all rows are used.

### Cross-model comparison

Because units differ, the comparison uses each model's **normalised
importance**: mean |SHAP| per feature divided by that model's total, i.e. the
share of attribution (sums to 1 per model). Shown as a feature × model table
(and/or grouped bar chart) plus each model's top-5 rank. A caption explains
why raw values are not compared.

### Individual explanation

The user picks a row (by its position in the uploaded file) and a model; the
app shows a SHAP waterfall over the 14 features with the row's raw values,
the base value, the model's prediction for that row, and the actual label. The
single row is explained on demand (not required to be in the sample); the
model-agnostic explainers reuse the cached background.

### Code layout

- `src/explainability/__init__.py`, `src/explainability/shap_explain.py`:
  pure functions, no Streamlit. Roughly:
  - `explain(name, pipeline, X_sample, background)` → a `shap.Explanation`
    over the 14 original features (values, base values, raw feature data,
    output units).
  - `aggregate_to_original(values, transformed_names)` → per-original-feature
    values.
  - `global_importance(explanation)` and `normalised_importance(...)` →
    pandas objects for tables/charts.
  - The explainer choice is keyed on the fitted estimator type
    (`pipeline["clf"]`), not on the display name.
- `app.py`: new **Explainability** section. To keep the v1.0 flow untouched,
  the page is split into two `st.tabs`: "Model comparison" (existing code,
  unchanged apart from indentation) and "Explainability". The Explainability
  tab is available once a CSV is loaded, uses the models selected in the
  sidebar, and has its own **Explain selected models** button. It renders:
  global importance bar chart and beeswarm per model (in expanders), the
  cross-model comparison, and the single-row waterfall picker.
- `requirements.txt`: add `shap`. README: document the new section.

### Known limitation (accepted)

Streamlit buttons only return `True` for one rerun, so clicking the explain
button clears the comparison results (and vice versa), the same way any
rerun does today. Persisting results in `st.session_state` would change the
existing flow and is left for later.

### Testing

- Unit tests (`tests/test_explainability.py`) using the existing
  `sample_csv` fixture and the saved artifacts:
  - every model returns an explanation over exactly the 14 original features;
  - **additivity**: base value + sum of SHAP values ≈ the model's output for
    each row in its units (exact for tree/linear, loose tolerance for
    model-agnostic);
  - aggregation maps every transformed column to exactly one original feature;
  - normalised importances sum to 1 per model.
  - Keep model-agnostic tests on a tiny sample (e.g. 5 rows, 10 background)
    so CI stays fast.
- App test (`tests/test_app.py`): after upload, the Explainability tab's
  button runs without exception and renders the expected headings; existing
  comparison tests continue to pass unchanged.

## Left to the builder

- Exact sample sizes / background sizes within the ranges above, tuned so
  KNN/NB stay under ~30 s on the holdout locally. Random Forest (200 unpruned
  trees) may also be slow under exact TreeExplainer; lower its sample cap if so.
- Beeswarm colouring: categorical features have no numeric value to colour by,
  so they appear grey; acceptable, mention in a caption (my call).
- KernelExplainer vs PermutationExplainer for KNN/NB (whichever is faster and
  more stable with the pinned shap version).
- Chart styling (matplotlib via `shap.plots.*` vs st native charts for the bar
  and comparison views).
- How the row picker is presented (number input vs selectbox).
