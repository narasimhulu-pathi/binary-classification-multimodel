# P3.1 Model Explainability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Explain the six saved models globally (permutation importance, mean |SHAP|, beeswarm), locally (SHAP waterfall per row) and comparatively, first as a library + CLI report, then as an "Explainability" tab in the Streamlit app.

**Architecture:** Model-agnostic methods only, applied identically to every fitted pipeline through its raw-DataFrame `predict_proba` interface over the 14 `FEATURE_COLUMNS`: sklearn permutation importance (P3.1a) and `shap.PermutationExplainer` (P3.1b). Logic lives in Streamlit-free modules under `src/explainability/`; a CLI (`python -m src.explainability.report`) exposes it; `app.py` only changes in P3.1c.

**Tech Stack:** Python 3.12, scikit-learn 1.8, shap 0.54.1 (P3.1b), scipy (via scikit-learn), tabulate, matplotlib, Streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-p3-1-explainability-design.md`

## Global Constraints

- Inference only: saved pipelines from `artifacts/` + labelled data; never retrain; don't touch `src/training/` or `artifacts/`.
- Everything is over the 14 `FEATURE_COLUMNS`; no one-hot names in any output.
- SHAP output units for every model: "probability of >50K". Permutation importance = drop in ROC AUC. Never label one as the other.
- All sampling seeded with `RANDOM_STATE`.
- `app.py` unchanged in P3.1a and P3.1b. Nothing explainability-related runs in the app unless the user clicks "Explain selected models".
- `shap~=0.54.1` added to `requirements.txt` in P3.1b, not before.
- README updated in each PR. `reports/` in `.gitignore`.
- Each PR's full `venv/bin/pytest -q` passes before opening it.

## Branching

- P3.1a: `feature/p3-1-explainability` (already holds the spec + this plan). PR base: `main` if `fix/review-followups` has merged, else `fix/review-followups`.
- P3.1b: `feature/p3-1b-shap` from P3.1a's branch; P3.1c: `feature/p3-1c-explainability-tab` from P3.1b's. Each PR bases on the previous branch until it merges.

## Review Focus

1. Upload smaller than the sample/background caps (e.g. 3 rows) → all rows used, no error. Tests in Tasks 1, 3 and 5.
2. Unseen category (`"Astronaut"` occupation) and missing values (`NaN` numeric and categorical) → SHAP explains them; the masker/`to_frame` path keeps dtypes. Test in Task 3.
3. Single-class labels → permutation importance raises a clear `ValueError`; the app shows a message for it but still shows SHAP. Tests in Tasks 1 and 5.
4. Out-of-range row (CLI `--row 0` or `> N`) → clear error message, non-zero exit, no traceback. Test in Task 4.
5. Only one model selected → cross-model tables render with one column and agreement still shown. Test in Task 5.

---

## PR P3.1a – Global explainability (permutation importance)

### Task 1: Sampling and permutation importance

**Files:**
- Modify: `config/settings.py` (append `PERMUTATION_SAMPLE_SIZE = 2000`, `PERMUTATION_REPEATS = 5`)
- Create: `src/explainability/__init__.py` (empty), `src/explainability/sampling.py`, `src/explainability/permutation.py`
- Test: `tests/test_explainability.py`

**Interfaces:**
- Produces: `sample_rows(df: pd.DataFrame, n: int) -> pd.DataFrame` (`sampling.py`) — seeded random sample of `n` rows with `RANDOM_STATE`; all rows if `len(df) <= n`; original index kept.
- Produces: `permutation_importances(pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame` (`permutation.py`) — `sklearn.inspection.permutation_importance(..., scoring="roc_auc", n_repeats=PERMUTATION_REPEATS, random_state=RANDOM_STATE)` on `X[FEATURE_COLUMNS]`; index = feature names, columns `["importance_mean", "importance_std"]`, sorted by mean descending. Raises `ValueError("Permutation importance needs both income classes in the labels")` when `y` has one class. Caller does the sampling.

- [ ] **Step 1: Write failing tests**

```python
MODEL_NAMES = list(MODEL_FACTORIES)

@pytest.fixture(scope="module")
def data(sample_csv):
    return load_data(sample_csv)

def test_sample_rows_is_seeded_and_capped(data):
    assert sample_rows(data, 10).index.equals(sample_rows(data, 10).index)
    assert len(sample_rows(data, 10)) == 10
    assert len(sample_rows(data.iloc[:3], 10)) == 3

@pytest.mark.parametrize("name", MODEL_NAMES)
def test_permutation_importance_covers_original_features(name, data):
    result = permutation_importances(load_model(name), data[FEATURE_COLUMNS], data[TARGET_COLUMN])
    assert sorted(result.index) == sorted(FEATURE_COLUMNS)
    assert list(result.columns) == ["importance_mean", "importance_std"]
    assert result["importance_mean"].is_monotonic_decreasing

def test_permutation_importance_is_reproducible(data):
    pipeline = load_model("Logistic Regression")
    a = permutation_importances(pipeline, data[FEATURE_COLUMNS], data[TARGET_COLUMN])
    b = permutation_importances(pipeline, data[FEATURE_COLUMNS], data[TARGET_COLUMN])
    pd.testing.assert_frame_equal(a, b)

def test_permutation_importance_rejects_single_class(data):
    one_class = data[data[TARGET_COLUMN] == 1]
    with pytest.raises(ValueError, match="both income classes"):
        permutation_importances(load_model("Logistic Regression"), one_class[FEATURE_COLUMNS], one_class[TARGET_COLUMN])
```

- [ ] **Step 2: Run to verify failure** — `venv/bin/pytest tests/test_explainability.py -v` → FAIL (ImportError).
- [ ] **Step 3: Implement `sample_rows` and `permutation_importances`.**
- [ ] **Step 4: Run to verify pass** — same command → PASS (9 tests). Note durations with `--durations=5`; KNN is expected slowest.
- [ ] **Step 5: Commit**

```bash
git add config/settings.py src/explainability tests/test_explainability.py
git commit -m "Add permutation importance over the original features"
```

### Task 2: CLI report (permutation section) and README

**Files:**
- Create: `src/explainability/report.py`
- Modify: `.gitignore` (add `reports/`), `README.md` (new "Explainability report" subsection under "Other commands"; add `src/explainability/` to project structure)
- Test: `tests/test_explainability.py`

**Interfaces:**
- Consumes: `sample_rows`, `permutation_importances` (Task 1); `load_data`, `load_model`, `MODEL_FACTORIES`.
- Produces: `main(argv: list[str] | None = None) -> int` with argparse: positional `csv` (default `ARTIFACTS_DIR / HOLDOUT_FILE`), `--models NAME [NAME ...]` (choices = `MODEL_FACTORIES` keys, default all), `--out DIR` (unused until Task 4). `if __name__ == "__main__": sys.exit(main())`.
- Produces: `importance_table(results: dict[str, pd.Series]) -> pd.DataFrame` — rows `FEATURE_COLUMNS` ordered by mean across models descending, one column per model (input order). Reused for SHAP in Task 4 and the app in Task 5.
- Output: heading `"Permutation importance (drop in ROC AUC when the feature is shuffled)"`, the table via `tabulate(..., headers="keys", floatfmt=".4f")`, and the line `"Note: sex and race are model inputs; fairness is evaluated separately (P3.2)."`. Single-class data: print the `ValueError` message instead of the table and continue (exit 0). Invalid CSV (`DataValidationError`): print `"Invalid CSV: <message>"` to stderr, return 1.

- [ ] **Step 1: Write failing tests**

```python
def test_report_prints_permutation_table(sample_csv, capsys):
    assert main([str(sample_csv), "--models", "Logistic Regression", "XGBoost"]) == 0
    out = capsys.readouterr().out
    assert "Permutation importance (drop in ROC AUC" in out
    assert "Logistic Regression" in out and "XGBoost" in out
    assert all(f in out for f in FEATURE_COLUMNS)
    assert "cat__" not in out and "num__" not in out

def test_importance_table_orders_features_by_mean():
    a = pd.Series(range(14), index=FEATURE_COLUMNS, dtype=float)
    table = importance_table({"A": a, "B": a})
    assert list(table.columns) == ["A", "B"]
    assert table.index[0] == FEATURE_COLUMNS[-1]

def test_report_rejects_invalid_csv(tmp_path, capsys):
    bad = tmp_path / "bad.csv"; bad.write_text("a,b\n1,2\n")
    assert main([str(bad)]) == 1
    assert "Invalid CSV" in capsys.readouterr().err
```

- [ ] **Step 2: Run to verify failure** — `venv/bin/pytest tests/test_explainability.py -k report -v` → FAIL.
- [ ] **Step 3: Implement `report.py`** (sample with `PERMUTATION_SAMPLE_SIZE` before scoring).
- [ ] **Step 4: Run tests and the real command**
  - `venv/bin/pytest -q` → all PASS.
  - `venv/bin/python -m src.explainability.report` → table for all six models; record the wall time in the PR description.
- [ ] **Step 5: Update `.gitignore` and README.**
- [ ] **Step 6: Commit, push, open PR "P3.1a: Permutation importance for all models"**

```bash
git add src/explainability/report.py tests/test_explainability.py .gitignore README.md docs/superpowers
git commit -m "Add explainability CLI report with permutation importance"
```

---

## PR P3.1b – SHAP explanations

### Task 3: SHAP PermutationExplainer over the original features

**Files:**
- Modify: `requirements.txt` (add `shap~=0.54.1`), `config/settings.py` (append `EXPLAIN_SAMPLE_SIZE = 100`, `EXPLAIN_BACKGROUND_SIZE = 50`)
- Create: `src/explainability/shap_explain.py`
- Test: `tests/test_shap_explain.py`

**Interfaces:**
- Consumes: `sample_rows` (Task 1).
- Produces:
  - `explain(pipeline, X: pd.DataFrame, background: pd.DataFrame) -> shap.Explanation` — `shap.PermutationExplainer` on `f(rows) = pipeline.predict_proba(to_frame(rows))[:, 1]` with an independent masker over `background[FEATURE_COLUMNS]`. Returned Explanation: `values` (n, 14), `base_values` (n,), `data` = raw rows of `X[FEATURE_COLUMNS]`, `feature_names = FEATURE_COLUMNS`. `to_frame` rebuilds a DataFrame with `FEATURE_COLUMNS` and casts `NUMERIC_COLUMNS` to float. If the masker rejects object columns, ordinal-encode categoricals (codes from background ∪ X, NaN kept as its own code) for masking and decode in `f`; `data` stays raw either way.
  - `mean_abs_shap(explanation: shap.Explanation) -> pd.Series` — index feature names, sorted descending.
  - `agreement(shap_importance: pd.Series, permutation_importance: pd.Series) -> float` — `scipy.stats.spearmanr` after aligning both on `FEATURE_COLUMNS`; `nan` if either is constant.

- [ ] **Step 1: Install** — add the pin, `venv/bin/pip install -r requirements.txt`; confirm `venv/bin/pip show numpy scikit-learn xgboost` still 2.4.1 / 1.8.0 / 3.1.3.

- [ ] **Step 2: Write failing tests**

```python
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_shap_is_over_original_features_and_additive(name, data):
    pipeline = load_model(name)
    X = data[FEATURE_COLUMNS].iloc[:5]
    exp = explain(pipeline, X, data[FEATURE_COLUMNS].iloc[5:25])
    assert list(exp.feature_names) == FEATURE_COLUMNS
    assert exp.values.shape == (5, len(FEATURE_COLUMNS))
    np.testing.assert_allclose(exp.base_values + exp.values.sum(axis=1),
                               pipeline.predict_proba(X)[:, 1], atol=0.02)

# Review Focus 1–2
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_shap_handles_tiny_upload_unseen_category_and_missing_values(name, data):
    X = data[FEATURE_COLUMNS].iloc[:3].copy()
    X.iloc[0, X.columns.get_loc("occupation")] = "Astronaut"
    X.iloc[1, X.columns.get_loc("age")] = np.nan
    X.iloc[2, X.columns.get_loc("workclass")] = np.nan
    exp = explain(load_model(name), X, X)
    assert exp.values.shape == (3, len(FEATURE_COLUMNS))
    assert np.isfinite(exp.values).all()

def test_mean_abs_shap_and_agreement():
    exp = shap.Explanation(values=np.array([[1.0, -3.0] + [0.0] * 12, [-1.0, 1.0] + [0.0] * 12]),
                           base_values=np.zeros(2), feature_names=FEATURE_COLUMNS)
    imp = mean_abs_shap(exp)
    assert imp.index[0] == FEATURE_COLUMNS[1] and imp.iloc[0] == 2.0
    ranks = pd.Series(range(14), index=FEATURE_COLUMNS, dtype=float)
    assert agreement(ranks, ranks * 10) == pytest.approx(1.0)
    assert agreement(ranks, -ranks) == pytest.approx(-1.0)
    assert np.isnan(agreement(ranks, ranks * 0))
```

(Share the `data` fixture via `tests/conftest.py` or redefine it locally; `MODEL_NAMES = list(MODEL_FACTORIES)`.)

- [ ] **Step 3: Run to verify failure** — `venv/bin/pytest tests/test_shap_explain.py -v` → FAIL.
- [ ] **Step 4: Implement `explain`, `mean_abs_shap`, `agreement`.** If additivity fails beyond 0.02 for any model, raise `max_evals` rather than the tolerance.
- [ ] **Step 5: Run and time** — tests PASS, no test > ~20 s (`--durations=5`). In a scratch script, time `explain` per model on the holdout with `EXPLAIN_SAMPLE_SIZE`/`EXPLAIN_BACKGROUND_SIZE`; each must be < ~30 s. If not, lower the caps in `config/settings.py` and say so in the commit message.
- [ ] **Step 6: Commit**

```bash
git add requirements.txt config/settings.py src/explainability/shap_explain.py tests/test_shap_explain.py
git commit -m "Add SHAP permutation explanations over the original features"
```

### Task 4: CLI report – SHAP tables, agreement and plots

**Files:**
- Modify: `src/explainability/report.py`, `README.md`
- Test: `tests/test_shap_explain.py`

**Interfaces:**
- Consumes: `explain`, `mean_abs_shap`, `agreement` (Task 3); `importance_table`, `main` (Task 2).
- Adds to the report output: heading `"Mean |SHAP| (average contribution to P(>50K))"` + `importance_table` of mean |SHAP|; heading `"SHAP vs permutation agreement (Spearman rank correlation)"` + one row per model (shown as `n/a` when permutation was skipped or result is `nan`).
- Adds options: `--out DIR` saves `DIR/<model_filename stem>_beeswarm.png` per model (`shap.plots.beeswarm(..., show=False)`, title includes model name and "probability of >50K"); `--row N` (1-based row of the CSV, requires `--out`) saves `DIR/<stem>_row<N>_waterfall.png` per model. Out-of-range `--row`: print `"--row must be between 1 and <N>"` to stderr, return 2 (via `parser.error`).

- [ ] **Step 1: Write failing tests**

```python
def test_report_prints_shap_and_agreement(sample_csv, capsys):
    assert main([str(sample_csv), "--models", "Logistic Regression"]) == 0
    out = capsys.readouterr().out
    assert "Mean |SHAP| (average contribution to P(>50K))" in out
    assert "SHAP vs permutation agreement" in out

def test_report_saves_plots(sample_csv, tmp_path):
    assert main([str(sample_csv), "--models", "Logistic Regression", "--out", str(tmp_path), "--row", "1"]) == 0
    assert (tmp_path / "logistic_regression_beeswarm.png").exists()
    assert (tmp_path / "logistic_regression_row1_waterfall.png").exists()

# Review Focus 4
@pytest.mark.parametrize("row", ["0", "100000"])
def test_report_rejects_out_of_range_row(sample_csv, tmp_path, row, capsys):
    with pytest.raises(SystemExit) as exc:
        main([str(sample_csv), "--models", "Logistic Regression", "--out", str(tmp_path), "--row", row])
    assert exc.value.code == 2
    assert "--row must be between 1 and" in capsys.readouterr().err
```

- [ ] **Step 2: Run to verify failure** — `venv/bin/pytest tests/test_shap_explain.py -k report -v` → FAIL.
- [ ] **Step 3: Implement the report additions.**
- [ ] **Step 4: Run** — `venv/bin/pytest -q` → all PASS; `venv/bin/python -m src.explainability.report --out reports --row 1` → tables for six models, 12 PNGs in `reports/`; open two to eyeball (feature names readable, units in title).
- [ ] **Step 5: README** — SHAP section: what the beeswarm/waterfall show, units, how SHAP differs from permutation importance, sample caps, CLI usage.
- [ ] **Step 6: Commit, push, open PR "P3.1b: SHAP explanations"**

```bash
git add src/explainability/report.py tests/test_shap_explain.py README.md
git commit -m "Add SHAP tables, agreement and plots to the explainability report"
```

---

## PR P3.1c – Streamlit integration

Branch `feature/p3-1c-explainability-tab`, stacked on `feature/p3-1b-shap` (PR #4 open when started).

### Task 5: Fixed holdout reference rows (spec revision for P3.1c)

**Files:**
- Modify: `src/explainability/shap_explain.py`, `src/explainability/report.py`, `README.md`
- Test: `tests/test_shap_explain.py`

**Interfaces:**
- Produces: `reference_rows() -> pd.DataFrame` in `shap_explain.py` — `sample_rows(load_data(ARTIFACTS_DIR / HOLDOUT_FILE)[FEATURE_COLUMNS], EXPLAIN_BACKGROUND_SIZE)`; same rows on every call.
- Report: background = `reference_rows()`; the P3.1b small-file note and `test_report_warns_when_few_reference_rows` are removed.

- [ ] **Step 1: Write failing tests**

```python
def test_reference_rows_are_a_fixed_holdout_sample():
    a, b = reference_rows(), reference_rows()
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == EXPLAIN_BACKGROUND_SIZE and list(a.columns) == FEATURE_COLUMNS

def test_report_explains_single_row_upload_against_holdout(data, tmp_path, capsys):
    # 1-row CSV: SHAP table must not be all zeros
```

- [ ] **Step 2: Run to verify failure.**
- [ ] **Step 3: Implement `reference_rows`; use it in the report; remove the small-file note and its test; README: reference rows come from the holdout.**
- [ ] **Step 4: Run** — `venv/bin/pytest -q` → all PASS.
- [ ] **Step 5: Commit** — "Explain against fixed reference rows from the holdout".

### Task 6: Explainability tab

**Files:**
- Modify: `app.py`, `README.md` (Running Locally: steps for the new tab)
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `sample_rows`, `permutation_importances`, `explain`, `reference_rows` (Task 5), `mean_abs_shap`, `agreement`, `importance_table`; `trained_model(name)`, `selected_models`, `test_df` already in `app.py`.
- UI copy tests rely on: tabs `"Model comparison"`, `"Explainability"`; button `"Explain selected models"`; subheaders `"Feature importance by model"`, `"Cross-model comparison"`, `"Explain a single prediction"`; `st.number_input("Row in uploaded file", min_value=1, max_value=len(test_df))`; model `st.selectbox("Model to explain", selected_models)`.

Behaviour (from spec):
- Tabs created only when `test_df` is loaded; the existing `elif st.button(...)` / `else` results block moves into "Model comparison" unchanged; the "Upload a labelled test CSV" info stays outside the tabs.
- Cached helpers with `st.cache_data`, keyed on model name, artifact mtime (as `trained_model` does) and the sampled DataFrame(s): one for permutation importance, one for SHAP on the global sample, one for a single row.
- On button click, per selected model in an expander: permutation importance bar chart (or the single-class message), SHAP `bar` and `beeswarm` plots (matplotlib, `show=False`, `st.pyplot`, `plt.close`), caption: units and "categorical features appear grey in the beeswarm".
- Cross-model comparison: `importance_table` for mean |SHAP| and for permutation importance, plus agreement per model; caption that the two measure different things.
- Caption at the top of the tab: sex and race are model inputs, so their influence shows here; fairness analysis comes in P3.2.
- Single prediction section is outside the button branch (always visible in the tab): model select + row picker → waterfall, predicted P(>50K) and actual label (`CLASS_NAMES`).

- [ ] **Step 1: Write failing tests**

```python
EXPLAIN_BUTTON = "Explain selected models"

def select_only(at, names):
    for name in MODEL_NAMES:
        at.sidebar.toggle(key=name).set_value(name in names)
    return at.run()

def click_explain(at):
    next(b for b in at.button if b.label == EXPLAIN_BUTTON).click().run(timeout=180)
    assert not at.exception
    return at

def test_explainability_tab_renders(monkeypatch, holdout_bytes):
    at = run_app(monkeypatch, upload=holdout_bytes)
    assert [t.label for t in at.tabs] == ["Model comparison", "Explainability"]
    at = click_explain(select_only(at, ["Logistic Regression", "XGBoost"]))
    assert {"Feature importance by model", "Cross-model comparison"} <= {s.value for s in at.subheader}

# Review Focus 3
def test_explainability_on_single_class_upload(monkeypatch, holdout_bytes):
    # build the single-class CSV as test_app_handles_single_class_upload does
    at = click_explain(select_only(run_app(monkeypatch, upload=single_class_bytes), ["Logistic Regression"]))
    assert any("both income classes" in m.value for m in at.info + at.warning)
    assert "Cross-model comparison" in {s.value for s in at.subheader}

# Review Focus 5 is covered by the single-model selection above.

def test_row_picker_is_bounded_to_upload(monkeypatch, holdout_bytes):
    at = run_app(monkeypatch, upload=holdout_bytes)
    picker = next(n for n in at.number_input if n.label == "Row in uploaded file")
    assert picker.min == 1 and picker.max == len(load_data(io.BytesIO(holdout_bytes)))
```

- [ ] **Step 2: Run to verify failure** — `venv/bin/pytest tests/test_app.py -k "explain or row_picker" -v` → FAIL.
- [ ] **Step 3: Implement the tabs and Explainability section in `app.py`.**
- [ ] **Step 4: Run full suite** — `venv/bin/pytest -q` → all PASS, every pre-existing app test unchanged.
- [ ] **Step 5: Manual check** — `venv/bin/streamlit run app.py`, upload `artifacts/holdout_test.csv`: comparison tab behaves as before; explaining all six models completes; waterfall updates when row/model changes; no one-hot names anywhere.
- [ ] **Step 6: README** — Explainability tab steps.
- [ ] **Step 7: Commit, push, open PR "P3.1c: Explainability tab"**

```bash
git add app.py tests/test_app.py README.md
git commit -m "Add Explainability tab to the Streamlit app"
```
