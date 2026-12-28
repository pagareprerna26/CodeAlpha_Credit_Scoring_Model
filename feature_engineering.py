"""
Shared feature engineering pipeline for the Credit Scoring Model.

Keeping this module separate guarantees identical feature transformations
during model training (train_model.py) and live inference (app.py / predict_cli.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_years",
    "total_debt",
    "monthly_debt_payment",
    "credit_limit",
    "credit_balance",
    "credit_history_months",
    "num_open_accounts",
    "late_payments_12m",
    "num_defaults",
    "savings_balance",
]

CATEGORICAL_FEATURES = [
    "loan_purpose",
    "home_ownership",
]

ENGINEERED_FEATURES = [
    "debt_to_income_ratio",
    "debt_to_annual_income",
    "credit_utilization_ratio",
    "savings_to_income_ratio",
    "net_monthly_cashflow",
    "credit_history_years",
    "payment_reliability_score",
    "accounts_per_year_history",
    "age_to_history_ratio",
]

NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES
ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LOAN_PURPOSES = ["Home", "Education", "Auto", "Personal", "Business", "Debt Consolidation"]
HOME_OWNERSHIP_OPTIONS = ["Own", "Mortgage", "Rent"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific financial ratios and risk indicators."""
    out = df.copy()

    # Coerce numeric columns cleanly and protect against division by zero
    income_annual = pd.to_numeric(out["annual_income"], errors="coerce").clip(lower=1.0)
    income_monthly = income_annual / 12.0
    total_debt = pd.to_numeric(out["total_debt"], errors="coerce").clip(lower=0.0)
    monthly_debt = pd.to_numeric(out["monthly_debt_payment"], errors="coerce").clip(lower=0.0)
    credit_limit = pd.to_numeric(out["credit_limit"], errors="coerce").clip(lower=1.0)
    credit_balance = pd.to_numeric(out["credit_balance"], errors="coerce").clip(lower=0.0)
    history_months = pd.to_numeric(out["credit_history_months"], errors="coerce").clip(lower=1.0)
    history_years = history_months / 12.0
    open_accounts = pd.to_numeric(out["num_open_accounts"], errors="coerce").clip(lower=0.0)
    late_payments = pd.to_numeric(out["late_payments_12m"], errors="coerce").clip(lower=0.0)
    defaults = pd.to_numeric(out["num_defaults"], errors="coerce").clip(lower=0.0)
    savings = pd.to_numeric(out["savings_balance"], errors="coerce").clip(lower=0.0)
    age = pd.to_numeric(out["age"], errors="coerce").clip(lower=18.0)

    # 1. Debt-to-Income (monthly debt obligations / monthly income)
    out["debt_to_income_ratio"] = (monthly_debt / income_monthly).clip(0.0, 2.5)

    # 2. Total Debt relative to Annual Income
    out["debt_to_annual_income"] = (total_debt / income_annual).clip(0.0, 6.0)

    # 3. Credit Utilization (revolving balance / total credit limit)
    out["credit_utilization_ratio"] = (credit_balance / credit_limit).clip(0.0, 1.5)

    # 4. Savings Cushion relative to Annual Income
    out["savings_to_income_ratio"] = (savings / income_annual).clip(0.0, 5.0)

    # 5. Disposable monthly cashflow after debt payments
    out["net_monthly_cashflow"] = income_monthly - monthly_debt

    # 6. Credit history in years
    out["credit_history_years"] = history_years

    # 7. Payment Reliability Score (0 to 100 scale, heavily penalizing defaults & late payments)
    out["payment_reliability_score"] = (100.0 - (late_payments * 12.0) - (defaults * 28.0)).clip(0.0, 100.0)

    # 8. Account opening velocity (open accounts per year of credit history)
    out["accounts_per_year_history"] = (open_accounts / history_years.clip(lower=0.5)).clip(0.0, 15.0)

    # 9. Credit maturity relative to applicant age
    out["age_to_history_ratio"] = (history_years / age).clip(0.0, 1.0)

    return out


def probability_to_credit_score(prob_good: float) -> int:
    """Map predicted probability of creditworthiness [0, 1] to a 300-900 credit score scale."""
    clamped = float(np.clip(prob_good, 0.0, 1.0))
    return int(round(300 + clamped * 600))


def get_risk_band(score: int) -> dict[str, str]:
    """Return human-readable risk tier and color category for a 300-900 credit score."""
    if score >= 750:
        return {"label": "Excellent (Low Risk)", "tier": "excellent"}
    if score >= 650:
        return {"label": "Good (Moderate-Low Risk)", "tier": "good"}
    if score >= 520:
        return {"label": "Fair (Medium Risk)", "tier": "fair"}
    return {"label": "Poor (High Risk)", "tier": "poor"}


def explain_applicant_factors(row: dict) -> list[dict[str, str]]:
    """Generate clear, human-readable positive and risk factors from engineered ratios."""
    df_row = add_engineered_features(pd.DataFrame([row])).iloc[0]
    factors: list[dict[str, str]] = []

    dti = float(df_row["debt_to_income_ratio"])
    util = float(df_row["credit_utilization_ratio"])
    sav = float(df_row["savings_to_income_ratio"])
    late = int(row["late_payments_12m"])
    defaults = int(row["num_defaults"])
    hist_years = float(df_row["credit_history_years"])

    if late == 0 and defaults == 0:
        factors.append({"type": "positive", "text": "Clean payment history with zero late payments or past defaults."})
    if late > 0:
        factors.append({"type": "risk", "text": f"{late} late payment(s) in the last 12 months lowers reliability."})
    if defaults > 0:
        factors.append({"type": "risk", "text": f"{defaults} past loan default(s) significantly increases credit risk."})

    if dti <= 0.30:
        factors.append({"type": "positive", "text": f"Healthy Debt-to-Income ratio ({dti * 100:.1f}% ≤ 30%)."})
    elif dti > 0.45:
        factors.append({"type": "risk", "text": f"High Debt-to-Income ratio ({dti * 100:.1f}%) strains monthly cashflow."})
    else:
        factors.append({"type": "neutral", "text": f"Moderate Debt-to-Income ratio ({dti * 100:.1f}%)."})

    if util <= 0.30:
        factors.append({"type": "positive", "text": f"Low credit utilization ({util * 100:.1f}% of credit limit)."})
    elif util > 0.65:
        factors.append({"type": "risk", "text": f"High credit utilization ({util * 100:.1f}%). Keeping it below 30% helps."})

    if sav >= 0.35:
        factors.append({"type": "positive", "text": f"Strong savings buffer ({sav * 100:.0f}% of annual income)."})
    elif sav < 0.08:
        factors.append({"type": "risk", "text": "Low emergency savings cushion relative to annual income."})

    if hist_years >= 7:
        factors.append({"type": "positive", "text": f"Established credit history ({hist_years:.1f} years)."})
    elif hist_years < 2:
        factors.append({"type": "risk", "text": f"Short credit history ({hist_years:.1f} years) limits track record."})

    return factors
