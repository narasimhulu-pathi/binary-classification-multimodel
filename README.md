# Machine Learning Assignment - multiple classification models

## Problem Statement

Implement multiple ML classification models to a binary classification problem capturing all the metrics and deploy it on Streamlit Community Cloud.

---

## Dataset Description

### Adult (Census Income) Dataset

The Adult (Census Income) dataset contains demographic and employment-related information used to predict if a person earns more than $50K per year.

### Target Variable: `income`

The target variable represents whether a person earns more than $50K annually:
- **<=50K** - Earns $50,000 or less per year
- **>50K** - Earns more than $50,000 per year

This is a binary categorical variable used for classification.

### Features Description (14 Features)

#### 1. Demographic Features
- **age** – Continuous; age of the individual
- **sex** – Categorical; Male, Female
- **race** – Categorical; White, Black, Asian-Pac-Islander, Amer-Indian-Eskimo, Other
- **native-country** – Categorical; Country of origin

#### 2. Education Features
- **education** – Categorical; highest education level (e.g., Bachelors, HS-grad, Masters)
- **education-num** – Continuous; numerical representation of education level (numeric encoding of education)

#### 3. Employment Features
- **workclass** – Categorical; type of employer (Private, Self-emp, Government, etc.)
- **occupation** – Categorical; job type (Tech-support, Sales, Exec-managerial, etc.)
- **hours-per-week** – Continuous; number of working hours per week

#### 4. Financial Features
- **capital-gain** – Continuous; income from capital gains
- **capital-loss** – Continuous; losses from capital investments

#### 5. Social / Relationship Features
- **marital-status** – Categorical; marital condition (Married, Divorced, Never-married, etc.)
- **relationship** – Categorical; relationship role (Husband, Wife, Own-child, Not-in-family, etc.)
- **fnlwgt** – Continuous; final sampling weight assigned to individuals

---

## Architecture: Separate Training and Inference

Training and inference are two independent workflows:

1. **Training (offline)** – `src/training/train.py` loads `data/adult_income.csv`, makes a reproducible 80/20 stratified split (`random_state=42`), fits every model on the 80% partition only, and saves to `artifacts/`:
   - one fitted pipeline (preprocessing + model) per model as `*.joblib`
   - `holdout_test.csv` – the untouched 20% partition, in the original raw CSV format
   - `metadata.json` – training time, row counts, seed, Python/library versions and holdout metrics
2. **Inference (Streamlit)** – `app.py` loads the saved pipelines and **never retrains**. An uploaded CSV is used strictly as labelled test data: it is validated, scored by the selected models, and the metrics and diagnostics are displayed.

### Project structure

```
binary-classification-multimodel/
├── app.py                      # Streamlit inference app
├── config/settings.py          # paths, column schema, split settings
├── data/adult_income.csv       # training dataset
├── src/
│   ├── data/loader.py          # load, clean and split data
│   ├── data/validation.py      # CSV schema validation
│   ├── preprocessing/pipeline.py  # imputation, scaling, one-hot encoding
│   ├── models/                 # one factory per model + registry and artifact save/load
│   ├── training/train.py       # offline training entry point
│   ├── explainability/         # permutation importance and the explainability report
│   └── evaluation/metrics.py   # shared evaluation metrics
├── artifacts/                  # trained pipelines, holdout CSV, metadata
├── tests/                      # pytest suite
├── requirements.txt
└── requirements-dev.txt
```

### Data loading and preprocessing

- `src/data/loader.load_data()` is the single data loader (built on `read_raw()`, which training also uses to export the holdout rows exactly as they appear in the source file); schema checks live in `src/data/validation.py`. It accepts CSVs with or without a header row and validates the column count, numeric columns and target labels (`<=50K` / `>50K`, also accepting the UCI test-file variant with a trailing `.`), raising `DataValidationError` with a descriptive message.
- Values are whitespace-stripped and `?` markers are converted to missing values. Missing values are **imputed inside each pipeline** (median for numeric, most frequent for categorical) rather than dropping rows, so the same treatment is applied at training and inference.
- Every model factory in `src/models/` builds its own fresh preprocessor (`src/preprocessing/pipeline.py`); no transformer is shared between pipelines.

### Running Locally

Run every command from the repository root – the code imports `config` and `src` as top-level packages.

```bash
# One-time setup
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt

# Start the app (opens http://localhost:8501)
streamlit run app.py
```

Then in the browser:

1. Upload `artifacts/holdout_test.csv` in the sidebar – the 20% holdout the models never saw during training.
2. Choose models with the sidebar toggles (all are selected by default).
3. Click **Run Selected Models for Comparison** to see the metrics table, a confusion matrix, ROC curve and classification report per model, and per-row predictions (actual label, predicted label and probability of >50K for each model). Metrics and predictions can both be downloaded as CSV.
4. Open the **Explainability** tab and click **Explain selected models** to see, for each selected model, its permutation importance, mean |SHAP| bar chart and SHAP summary (beeswarm), followed by a cross-model comparison and how well SHAP and permutation importance agree. The first run takes about two minutes for all six models (mostly K-Nearest Neighbors); results are cached, and both tabs keep showing their results until you upload a different file or change the model selection. Below that, **Explain a single prediction** shows a SHAP waterfall for any row of the uploaded file and model; after the first click it updates as you change the row or model. See [Explainability report](#explainability-report) for what each measure means.

Other commands:

```bash
python -m src.training.train   # retrain all models and regenerate artifacts/
pytest -q                      # run the test suite
```

### Explainability report

```bash
python -m src.explainability.report                          # all models on artifacts/holdout_test.csv
python -m src.explainability.report my_test.csv --models "Logistic Regression" XGBoost
python -m src.explainability.report --out reports --row 1   # also save SHAP plots as PNGs
```

Prints the **permutation importance** of each of the 14 original features for every selected model: the drop in ROC AUC when that feature's values are shuffled, averaged over 5 shuffles on a seeded sample of up to 2,000 rows. A larger drop means the model relies on the feature more; values near zero (or slightly negative) mean it barely uses it. The pipelines are scored on raw rows, so one-hot encoded categories are measured as a single feature. ROC AUC needs both income classes, so permutation importance is skipped if the CSV contains only one. 
It then prints the **SHAP** explanation of each model: the mean absolute SHAP value per feature, i.e. how much that feature moves the predicted probability of >50K on average, over a seeded sample of 50 rows. Every model is explained the same way – SHAP's model-agnostic `PermutationExplainer` applied to the pipeline's `predict_proba` on the original 14 features, with 20 reference rows and 100 model evaluations per row (`EXPLAIN_*` in `config/settings.py`; larger values are slower, mostly for K-Nearest Neighbors) – so the values are in the same units and can be compared across models. For each row, the SHAP values add up to the model's predicted probability minus its average prediction over the reference rows (the baseline). Sampling and the explainer are seeded, so re-running gives the same numbers. The 20 reference rows are a fixed sample of the training holdout (`artifacts/holdout_test.csv`), not of the CSV being explained, so even a one-row file gets a meaningful explanation and the baseline is always the average prediction over the same holdout rows.

Permutation importance and SHAP measure different things (score drop vs. contribution to the probability), so the report shows how well their **rankings agree** for each model (Spearman rank correlation; 1 = same order, `n/a` when permutation importance was skipped).

With `--out DIR`, the report saves a SHAP **beeswarm** plot per model (one dot per explained row: position = effect on P(>50K), colour = feature value; categorical features are grey because they have no numeric value), and with `--row N` also a **waterfall** plot explaining data row N of the CSV (1-based) for each model.

Running all six models on the holdout takes about two minutes, mostly K-Nearest Neighbors.

`sex` and `race` are model inputs, so their influence appears here; fairness is evaluated separately (P3.2).

GitHub Actions (`.github/workflows/tests.yml`) runs `pytest -q` on Python 3.12 for every push and pull request.

Retraining is only needed after changing the data or the models; the trained artifacts are already in `artifacts/`.

**PyCharm:** add a run configuration with **Module name** `streamlit`, parameters `run app.py`, and the project root as the working directory.

### How Pre-Training Works with Streamlit

Streamlit never trains models. Training happens once, offline, and the app only loads the saved pipelines to make predictions.

```
YOUR MACHINE (offline)                         STREAMLIT (local or Cloud)
──────────────────────                         ──────────────────────────
python -m src.training.train                   streamlit run app.py
  │                                              │
  ├─ load data/adult_income.csv                  ├─ load_metadata()  → artifacts/metadata.json
  ├─ 80/20 stratified split (seed 42)            │     (missing? → error + stop)
  ├─ fit 6 pipelines on the 80%                  │
  └─ write artifacts/                            ├─ user uploads a labelled CSV
       ├─ *.joblib  (preprocessing + model)      │     → load_data() validates it
       ├─ holdout_test.csv (the 20%)             │
       └─ metadata.json                          └─ on "Run": get_trained_model(name)
                │                                       → joblib.load(...)   (cached)
                └──── git commit + push ─────────►      → predict + metrics only
```

- `get_trained_model()` in `app.py` uses `@st.cache_resource`, so each `.joblib` file is loaded once per server process and shared by all users and reruns. The file's modification time is part of the cache key, so retrained artifacts are picked up without restarting the app. This is safe because the app only calls `predict` / `predict_proba`.
- The app never calls `fit`; `tests/test_app.py::test_app_evaluates_holdout_without_retraining` fails if it ever tries.
- Each saved pipeline contains the fitted imputer, scaler and encoder, so an uploaded CSV is transformed exactly as the training data was.

### Deploying to Streamlit Community Cloud

Community Cloud builds the app from the GitHub repository: it installs `requirements.txt` and runs `app.py`. It only has the trained models if `artifacts/` is committed to the repository.

To deploy or update the models:

1. Train locally: `python -m src.training.train`
2. Commit the `artifacts/` folder.
3. Push to the branch the Cloud app watches (e.g. `main`). Cloud redeploys automatically on push, and the restart clears the cache, so the new models are loaded.

Things to watch:

- **Library versions** – joblib files are tied to the scikit-learn and xgboost versions that created them. `requirements.txt` pins compatible ranges (`scikit-learn~=1.8.0`, `xgboost~=3.1.3`), and `metadata.json` records the Python, scikit-learn, xgboost, numpy and joblib versions used for training. At startup the app compares them with the running environment (major.minor): a scikit-learn or xgboost mismatch stops the app with an error, other differences show a warning.
- **Python version** – the models were trained with Python 3.12; select the same version in the Cloud app's **Advanced settings**.
- **File size** – `random_forest.joblib` is about 25 MB, well within GitHub's 100 MB file limit. If it grows, cap the tree depth or `n_estimators`, or host the artifacts elsewhere.

---

## Model Comparison Results

Below is the comprehensive analysis of the machine learning models tested. Metrics are computed on the 20% holdout (6,513 rows) that was never used for training.

---

## Performance Metrics Overview

| S.No | Model | Accuracy | AUC | Precision | F1 | Recall | MCC |
|------|-------|----------|-----|-----------|----|----|-----|
| 1 | Logistic Regression | 0.8558 | 0.9078 | 0.7406 | 0.6734 | 0.6173 | 0.5858 |
| 2 | Decision Tree | 0.8142 | 0.7537 | 0.6091 | 0.6228 | 0.6371 | 0.4999 |
| 3 | K-Nearest Neighbors | 0.8366 | 0.8679 | 0.6775 | 0.6439 | 0.6135 | 0.5394 |
| 4 | Naive Bayes (Gaussian) | 0.5382 | 0.7495 | 0.3374 | 0.4983 | 0.9528 | 0.3294 |
| 5 | Random Forest | 0.8578 | 0.9081 | 0.7364 | 0.6835 | 0.6378 | 0.5950 |
| 6 | XGBoost | 0.8767 | 0.9297 | 0.7831 | 0.7249 | 0.6747 | 0.6490 |

---

## Observations on Model Performance

| ML Model Name | Observation about Model Performance |
|---------------|-------------------------------------|
| **Logistic Regression** | Strong baseline model with 85.58% accuracy and excellent AUC (0.9078). Demonstrates good balance between precision (0.7406) and recall (0.6173), making it reliable for general classification tasks with interpretable results. Serves as a strong benchmark for comparison with more complex models. |
| **Decision Tree** | Weakest performer among all models with 81.42% accuracy and lowest AUC (0.7537). Lower precision and F1 scores compared to other models suggest the model may be suffering from overfitting or lacks sufficient complexity to capture underlying patterns. Single decision trees typically struggle with generalization. |
| **K-Nearest Neighbors (kNN)** | Moderate performance with 83.66% accuracy and good AUC (0.8679). Balanced metrics across precision, recall, and F1 score indicate consistent but not exceptional predictive capability. Performance may vary significantly with different values of k parameter. |
| **Naive Bayes (Gaussian)** | Poorest accuracy at only 53.82% with very low precision (0.3374) but exceptionally high recall (0.9528). Aggressively predicts positive class, resulting in many false positives. Best suited for scenarios where minimizing false negatives is critical (e.g., disease screening), but not recommended for general balanced classification tasks. |
| **Random Forest (Ensemble)** | Excellent ensemble method and second-best overall with 85.78% accuracy and high AUC (0.9081). Demonstrates clear improvement over individual Decision Trees with balanced precision-recall trade-off. Robust performance through ensemble averaging reduces overfitting and improves generalization. |
| **XGBoost (Ensemble)** | ⭐ **BEST PERFORMING MODEL** ⭐ Achieves highest accuracy (87.67%), best AUC (0.9297), superior precision (0.7831), F1 score (0.7249), and MCC (0.6490). Strongest on every metric except recall, where the heavily positive-biased Naive Bayes is higher. Leading candidate for deployment, pending cross-validation and fairness evaluation. |

---

## Key Insights

1. **Winner:** XGBoost leads on accuracy, AUC, precision, F1 and MCC; only Naive Bayes has higher recall, at the cost of very low precision
2. **Ensemble Advantage:** Both Random Forest and XGBoost (ensemble methods) significantly outperform individual models
3. **Naive Bayes Bias:** Shows extreme recall at the cost of precision, indicating strong bias toward positive class predictions
4. **Baseline Models:** Logistic Regression provides surprisingly competitive performance as a simple linear model
5. **MCC Analysis:** XGBoost has the highest Matthews Correlation Coefficient (0.6490), indicating the best balance between true/false positives and negatives

---

## Recommendation

**XGBoost** is recommended as the primary model for this classification task due to its superior performance on every metric except recall. These results come from a single holdout split; cross-validation and per-group (sex, race) error analysis are planned before treating it as production-ready. Random Forest serves as an excellent alternative if model interpretability or faster training time is required.

---

*Model comparison completed successfully*
