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
   - `metadata.json` – training time, row counts, seed, scikit-learn version and holdout metrics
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
│   └── evaluation/metrics.py   # shared evaluation metrics
├── artifacts/                  # trained pipelines, holdout CSV, metadata
├── tests/                      # pytest suite
├── requirements.txt
└── requirements-dev.txt
```

### Data loading and preprocessing

- `src/data/loader.load_data()` is the single data loader; schema checks live in `src/data/validation.py`. It accepts CSVs with or without a header row and validates the column count, numeric columns and target labels (`<=50K` / `>50K`, also accepting the UCI test-file variant with a trailing `.`), raising `DataValidationError` with a descriptive message.
- Values are whitespace-stripped and `?` markers are converted to missing values. Missing values are **imputed inside each pipeline** (median for numeric, most frequent for categorical) rather than dropping rows, so the same treatment is applied at training and inference.
- Every model factory in `src/models/` builds its own fresh preprocessor (`src/preprocessing/pipeline.py`); no transformer is shared between pipelines.

### Usage

```bash
pip install -r requirements-dev.txt

python -m src.training.train   # train all models and regenerate artifacts/
pytest -q                      # run the test suite
streamlit run app.py           # upload artifacts/holdout_test.csv to reproduce the results below
```

The trained artifacts are committed so the app can run on Streamlit Community Cloud without training.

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
