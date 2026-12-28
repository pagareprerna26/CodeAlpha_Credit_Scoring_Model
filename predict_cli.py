"""
Quick CLI predictor for CreditWise — Credit Scoring Model.

Usage:
    python predict_cli.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from feature_engineering import (
    ALL_MODEL_FEATURES,
    add_engineered_features,
    explain_applicant_factors,
    get_risk_band,
    probability_to_credit_score,
)

BASE_DIR = Path(__file__).resolve().parent


def predict_sample(profile_name: str, applicant: dict) -> None:
    model = joblib.load(BASE_DIR / "models" / "best_model.joblib")
    meta = json.loads((BASE_DIR / "models" / "model_metrics.json").read_text(encoding="utf-8"))

    df_fe = add_engineered_features(pd.DataFrame([applicant]))
    prob_good = float(model.predict_proba(df_fe[ALL_MODEL_FEATURES])[0][1])
    score = probability_to_credit_score(prob_good)
    band = get_risk_band(score)
    pred = "CREDITWORTHY (Low Risk)" if prob_good >= 0.5 else "HIGH RISK (Caution)"

    print(f"\n--- {profile_name} ---")
    print(f"Model: {meta['best_model']}")
    print(f"Prediction: {pred} | Probability Good: {prob_good*100:.1f}% | Credit Score: {score}/900 ({band['label']})")
    print("Key Factors:")
    for f in explain_applicant_factors(applicant):
        tag = "+" if f["type"] == "positive" else ("!" if f["type"] == "risk" else "-")
        print(f"  [{tag}] {f['text']}")


if __name__ == "__main__":
    predict_sample(
        "Low-Risk Applicant",
        {
            "age": 34,
            "annual_income": 1_200_000,
            "employment_years": 9,
            "total_debt": 600_000,
            "monthly_debt_payment": 18_000,
            "credit_limit": 350_000,
            "credit_balance": 55_000,
            "credit_history_months": 108,
            "num_open_accounts": 4,
            "late_payments_12m": 0,
            "num_defaults": 0,
            "savings_balance": 650_000,
            "loan_purpose": "Home",
            "home_ownership": "Own",
        },
    )
    predict_sample(
        "High-Risk Applicant",
        {
            "age": 26,
            "annual_income": 360_000,
            "employment_years": 1,
            "total_debt": 720_000,
            "monthly_debt_payment": 22_000,
            "credit_limit": 120_000,
            "credit_balance": 112_000,
            "credit_history_months": 14,
            "num_open_accounts": 7,
            "late_payments_12m": 4,
            "num_defaults": 1,
            "savings_balance": 15_000,
            "loan_purpose": "Debt Consolidation",
            "home_ownership": "Rent",
        },
    )
