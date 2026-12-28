"""
Flask web application for CreditWise — Credit Scoring Model (Task 1).

Routes:
- GET  /            -> Interactive dashboard (Predictor + Model Comparison)
- POST /api/predict -> Predicts creditworthiness, credit score (300-900) & key factors
- GET  /api/metrics -> Returns saved metrics, ROC curves, confusion matrices & feature importances
- GET  /api/health  -> Health check endpoint
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from feature_engineering import (
    ALL_MODEL_FEATURES,
    HOME_OWNERSHIP_OPTIONS,
    LOAN_PURPOSES,
    add_engineered_features,
    explain_applicant_factors,
    get_risk_band,
    probability_to_credit_score,
)
from train_model import train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"

app = Flask(__name__)

# Auto-train on first launch if model artifacts don't exist yet
if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    train_and_evaluate()

best_model = joblib.load(MODEL_PATH)
model_metrics: dict[str, Any] = json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _parse_float(data: dict[str, Any], key: str, low: float, high: float) -> float:
    if key not in data or data[key] in (None, ""):
        raise ValueError(f"Missing required field: {key}")
    try:
        value = float(data[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for '{key}'.") from exc
    if value < low or value > high:
        raise ValueError(f"'{key}' must be between {low} and {high}.")
    return value


@app.route("/")
def index():
    return render_template(
        "index.html",
        best_model=model_metrics.get("best_model", "Random Forest"),
        dataset=model_metrics.get("dataset", {}),
        loan_purposes=LOAN_PURPOSES,
        home_options=HOME_OWNERSHIP_OPTIONS,
    )


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    return jsonify(model_metrics)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        applicant = {
            "age": _parse_float(data, "age", 18, 90),
            "annual_income": _parse_float(data, "annual_income", 50_000, 50_000_000),
            "employment_years": _parse_float(data, "employment_years", 0, 60),
            "total_debt": _parse_float(data, "total_debt", 0, 100_000_000),
            "monthly_debt_payment": _parse_float(data, "monthly_debt_payment", 0, 5_000_000),
            "credit_limit": _parse_float(data, "credit_limit", 1_000, 50_000_000),
            "credit_balance": _parse_float(data, "credit_balance", 0, 50_000_000),
            "credit_history_months": _parse_float(data, "credit_history_months", 1, 600),
            "num_open_accounts": _parse_float(data, "num_open_accounts", 0, 40),
            "late_payments_12m": int(_parse_float(data, "late_payments_12m", 0, 24)),
            "num_defaults": int(_parse_float(data, "num_defaults", 0, 10)),
            "savings_balance": _parse_float(data, "savings_balance", 0, 100_000_000),
            "loan_purpose": str(data.get("loan_purpose", "Personal")),
            "home_ownership": str(data.get("home_ownership", "Rent")),
        }
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    if applicant["loan_purpose"] not in LOAN_PURPOSES:
        return jsonify({"error": "Invalid loan purpose selected."}), 400
    if applicant["home_ownership"] not in HOME_OWNERSHIP_OPTIONS:
        return jsonify({"error": "Invalid home ownership option selected."}), 400

    df_fe = add_engineered_features(pd.DataFrame([applicant]))
    X_input = df_fe[ALL_MODEL_FEATURES]

    prob_good = float(best_model.predict_proba(X_input)[0][1])
    pred_class = int(best_model.predict(X_input)[0])
    credit_score = probability_to_credit_score(prob_good)
    risk_band = get_risk_band(credit_score)
    row_fe = df_fe.iloc[0]

    return jsonify(
        {
            "prediction": pred_class,
            "verdict": "Creditworthy (Approved / Low Risk)" if pred_class == 1 else "High Risk (Review / Decline)",
            "probability_good": round(prob_good * 100, 1),
            "probability_risk": round((1 - prob_good) * 100, 1),
            "credit_score": credit_score,
            "risk_band": risk_band,
            "model_used": model_metrics.get("best_model", "Random Forest"),
            "engineered_ratios": {
                "debt_to_income_pct": round(float(row_fe["debt_to_income_ratio"]) * 100, 1),
                "credit_utilization_pct": round(float(row_fe["credit_utilization_ratio"]) * 100, 1),
                "savings_to_income_pct": round(float(row_fe["savings_to_income_ratio"]) * 100, 1),
                "net_monthly_cashflow": round(float(row_fe["net_monthly_cashflow"])),
                "payment_reliability_score": round(float(row_fe["payment_reliability_score"]), 1),
                "debt_to_annual_income": round(float(row_fe["debt_to_annual_income"]), 2),
            },
            "factors": explain_applicant_factors(applicant),
        }
    )


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "best_model": model_metrics.get("best_model"),
            "roc_auc": model_metrics["models"][model_metrics["best_model"]]["metrics"]["roc_auc"],
        }
    )


if __name__ == "__main__":
    print("=" * 55)
    print("CreditWise — Credit Scoring Model Web App")
    print(f"Best model: {model_metrics.get('best_model')}")
    print("Open http://127.0.0.1:5001 in your browser")
    print("=" * 55)
    app.run(debug=False, host="127.0.0.1", port=5001)
