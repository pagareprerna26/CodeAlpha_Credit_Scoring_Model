# CreditWise — Credit Scoring Model (Task 1)

A complete Machine Learning **Credit Scoring Model** that predicts an individual's **creditworthiness** using historical financial data, **feature engineering**, three **classification algorithms** (Logistic Regression, Decision Tree, Random Forest), full evaluation metrics (**Precision, Recall, F1-Score, ROC-AUC**), and an interactive **Flask Web Dashboard**.

## Key Features

- **Realistic Financial Dataset (`data/credit_data.csv`)** — 2,500 applicant records generated reproducibly (`generate_dataset.py`, `seed=42`) with income, total & monthly debt, credit limit & balance, credit history, open accounts, late payments, past defaults, savings, loan purpose, home ownership, and realistic missing values handled via median/mode imputation.
- **Feature Engineering (`feature_engineering.py`)** — Shared between training and live inference (zero train/serve skew). Computes 9 domain-specific financial indicators:
  1. `debt_to_income_ratio` (monthly debt ÷ monthly income)
  2. `debt_to_annual_income` (total debt ÷ annual income)
  3. `credit_utilization_ratio` (credit balance ÷ credit limit)
  4. `savings_to_income_ratio` (savings balance ÷ annual income)
  5. `net_monthly_cashflow` (monthly income − monthly debt)
  6. `credit_history_years`
  7. `payment_reliability_score` (0–100 score penalizing late payments & defaults)
  8. `accounts_per_year_history`
  9. `age_to_history_ratio`
- **Model Training & Comparison (`train_model.py`)** — Compares 3 scikit-learn classifiers with 5-fold Stratified Cross-Validation and automatically selects & saves the best model by **ROC-AUC** (`models/best_model.joblib`).
- **Evaluation Reports (`reports/`)** — Generates standalone SVG plots for ROC curves, metric comparison, and top feature importances.
- **Interactive Web Dashboard (`app.py`)** — Flask app featuring:
  - Live **Creditworthiness Prediction** with **300–900 Credit Score gauge**, repayment probability, engineered ratios, and key positive/risk factors
  - 1-click sample profiles (*Low-Risk*, *Borderline*, *High-Risk*)
  - **Model Performance** tab with comparison table, interactive ROC curve, confusion matrix heatmap, and feature importance chart
  - **Light / Dark mode** toggle & responsive layout
- **CLI Mode (`predict_cli.py`)** — Run quick sample predictions from the terminal.

## Model Evaluation Results (20% Holdout Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV AUC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Best)* | **74.80%** | **77.05%** | 72.87% | **74.90%** | **0.8349** | **0.8033 ± 0.0238** |
| Random Forest | 74.00% | 75.20% | **74.03%** | 74.61% | 0.8130 | 0.7950 ± 0.0292 |
| Decision Tree | 72.20% | 72.62% | **74.03%** | 73.32% | 0.7523 | 0.7423 ± 0.0211 |

### Evaluation Charts

![Model Comparison](reports/model_comparison.svg)

![ROC Curve Comparison](reports/roc_curves.svg)

![Top 10 Features](reports/feature_importance.svg)

## Project Structure

```text
credit-scoring-model/
├── generate_dataset.py     # Creates reproducible 2,500-row dataset
├── feature_engineering.py  # Shared feature engineering & factor explanations
├── train_model.py          # Trains, evaluates, selects best model & builds SVG plots
├── predict_cli.py          # Terminal demo predictor
├── app.py                  # Flask server & REST API (/api/predict, /api/metrics)
├── data/
│   └── credit_data.csv     # Synthetic lending dataset
├── models/
│   ├── best_model.joblib   # Best trained scikit-learn pipeline
│   └── model_metrics.json  # Metrics, ROC points, confusion matrices & importances
├── reports/
│   ├── roc_curves.svg
│   ├── model_comparison.svg
│   └── feature_importance.svg
├── templates/
│   └── index.html          # Web dashboard layout
├── static/
│   ├── style.css           # Responsive light/dark theme styling
│   └── script.js           # Live prediction, SVG gauge & charts
├── requirements.txt        # Python dependencies
├── .gitignore              # Ignores cache, virtual envs & OS/IDE files
└── README.md               # Documentation
```

## How to Run Locally

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Re-train Models (Optional — trained artifacts are already included)

```bash
python train_model.py
```

### 3. Run the Interactive Web Dashboard

```bash
python app.py
```

Open **http://127.0.0.1:5001** in your browser.

### 4. Run CLI Prediction Demo (Optional)

```bash
python predict_cli.py
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Renders the interactive dashboard |
| `POST` | `/api/predict` | Evaluates an applicant JSON payload and returns verdict, score (300–900), ratios & factors |
| `GET` | `/api/metrics` | Returns evaluation metrics, ROC curves, confusion matrices & feature importances |
| `GET` | `/api/health` | Health check and active model ROC-AUC |
