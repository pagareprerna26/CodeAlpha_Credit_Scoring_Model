"""
Generate a realistic synthetic dataset of 2,500 loan applicants for the
Credit Scoring Model (Task 1).

Values use INR (₹) scales typical for Indian retail lending. Includes a small
percentage of realistic missing values so the preprocessing pipeline cleanly
demonstrates imputation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from feature_engineering import HOME_OWNERSHIP_OPTIONS, LOAN_PURPOSES


def generate_credit_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 68, size=n_samples)
    max_work = np.clip(age - 20, 0, 42)
    employment_years = np.round(rng.uniform(0.0, 1.0, size=n_samples) * max_work, 1)

    # Log-normal realistic annual income in INR (approx ₹2.4L to ₹40L)
    annual_income = np.round(np.clip(rng.lognormal(mean=13.55, sigma=0.55, size=n_samples), 200_000, 4_500_000), -3)

    home_ownership = rng.choice(HOME_OWNERSHIP_OPTIONS, size=n_samples, p=[0.30, 0.34, 0.36])
    loan_purpose = rng.choice(LOAN_PURPOSES, size=n_samples, p=[0.22, 0.14, 0.18, 0.22, 0.12, 0.12])

    # Credit history correlated with age
    max_hist_months = np.clip((age - 18) * 12, 6, 360)
    credit_history_months = np.round(rng.uniform(0.15, 0.90, size=n_samples) * max_hist_months).astype(int)
    credit_history_months = np.clip(credit_history_months, 6, 360)

    # Credit limit scales with income and history
    credit_limit = np.round(
        np.clip(annual_income * rng.uniform(0.12, 0.55, size=n_samples), 40_000, 2_500_000), -3
    )

    # Credit utilization skewed realistically (some careful, some heavily utilized)
    util_raw = np.clip(rng.beta(a=2.1, b=3.0, size=n_samples) * 1.12, 0.01, 1.08)
    credit_balance = np.round(credit_limit * util_raw, -2)

    # Debt correlates with home ownership & purpose
    base_debt_ratio = np.where(home_ownership == "Mortgage", rng.uniform(0.4, 2.8, size=n_samples), rng.uniform(0.05, 1.4, size=n_samples))
    total_debt = np.round(np.clip(annual_income * base_debt_ratio, 0, 12_000_000), -3)

    # Monthly debt payment reflects debt size and tenure
    monthly_debt_payment = np.round(
        total_debt * rng.uniform(0.012, 0.042, size=n_samples) + credit_balance * 0.035, -2
    )
    monthly_debt_payment = np.clip(monthly_debt_payment, 0, annual_income / 12 * 1.35)

    num_open_accounts = rng.integers(1, 13, size=n_samples)
    savings_balance = np.round(
        np.clip(annual_income * rng.gamma(shape=1.6, scale=0.28, size=n_samples), 0, 5_000_000), -2
    )

    # Payment delinquency tends to rise with high DTI and high utilization
    dti = monthly_debt_payment / (annual_income / 12.0)
    risk_tendency = np.clip(0.35 + 1.4 * dti + 1.3 * util_raw - 0.08 * (employment_years / 5.0), 0.05, 3.8)
    late_payments_12m = np.clip(rng.poisson(lam=risk_tendency * 0.45), 0, 8)
    default_prob = np.clip(0.03 + 0.09 * late_payments_12m + 0.10 * np.maximum(dti - 0.45, 0), 0.01, 0.65)
    num_defaults = rng.binomial(n=2, p=default_prob)

    # Ground-truth latent creditworthiness score (logistic function + noise for realism)
    logit = (
        1.65
        - 3.4 * dti
        - 2.6 * util_raw
        - 0.72 * late_payments_12m
        - 1.45 * num_defaults
        + 1.35 * np.minimum(savings_balance / annual_income, 1.2)
        + 0.06 * np.minimum(credit_history_months / 12.0, 20)
        + 0.045 * np.minimum(employment_years, 15)
        + 0.25 * (home_ownership == "Own").astype(float)
        + 0.08 * (home_ownership == "Mortgage").astype(float)
        - 0.22 * (loan_purpose == "Debt Consolidation").astype(float)
        + rng.normal(0.0, 0.85, size=n_samples)
    )
    prob_good = 1.0 / (1.0 + np.exp(-logit))
    creditworthy = (rng.uniform(0.0, 1.0, size=n_samples) < prob_good).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income.astype(int),
            "employment_years": employment_years,
            "total_debt": total_debt.astype(int),
            "monthly_debt_payment": monthly_debt_payment.astype(int),
            "credit_limit": credit_limit.astype(int),
            "credit_balance": credit_balance.astype(int),
            "credit_history_months": credit_history_months,
            "num_open_accounts": num_open_accounts,
            "late_payments_12m": late_payments_12m,
            "num_defaults": num_defaults,
            "savings_balance": savings_balance.astype(int),
            "loan_purpose": loan_purpose,
            "home_ownership": home_ownership,
            "creditworthy": creditworthy,
        }
    )

    # Inject a small realistic fraction (~1.5%) of missing values for preprocessing demo
    miss_emp = rng.choice(n_samples, size=int(n_samples * 0.015), replace=False)
    miss_sav = rng.choice(n_samples, size=int(n_samples * 0.012), replace=False)
    df.loc[miss_emp, "employment_years"] = np.nan
    df.loc[miss_sav, "savings_balance"] = np.nan

    return df


def main() -> None:
    output_path = Path(__file__).resolve().parent / "data" / "credit_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_credit_dataset()
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} records to {output_path}")
    print(f"Target balance -> Good (1): {(df['creditworthy'] == 1).mean():.1%} | High Risk (0): {(df['creditworthy'] == 0).mean():.1%}")
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])


if __name__ == "__main__":
    main()
