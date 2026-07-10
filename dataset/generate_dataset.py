"""
generate_dataset.py
--------------------
Generates a realistic synthetic loan-applicant dataset that mirrors the
classic "Loan Prediction" schema used by Smart Lender.

If you already have a real dataset (e.g. train_ctrl.csv from Kaggle /
Analytics Vidhya "Loan Prediction Practice Problem"), just place it at
dataset/loan_data.csv with the same column names and SKIP running this
script - train_model.py will pick it up automatically.

Columns produced:
    Loan_ID, Gender, Married, Dependents, Education, Self_Employed,
    ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
    Credit_History, Property_Area, Loan_Status
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1200  # number of synthetic applicants


def generate():
    gender = np.random.choice(["Male", "Female"], N, p=[0.78, 0.22])
    married = np.random.choice(["Yes", "No"], N, p=[0.65, 0.35])
    dependents = np.random.choice(["0", "1", "2", "3+"], N, p=[0.55, 0.18, 0.17, 0.10])
    education = np.random.choice(["Graduate", "Not Graduate"], N, p=[0.78, 0.22])
    self_employed = np.random.choice(["Yes", "No"], N, p=[0.14, 0.86])
    property_area = np.random.choice(["Urban", "Semiurban", "Rural"], N, p=[0.38, 0.38, 0.24])

    # Income correlated loosely with education/employment
    base_income = np.random.gamma(shape=5.0, scale=1200, size=N) + 1500
    income_boost = np.where(education == "Graduate", 1.25, 0.85)
    self_emp_variance = np.where(self_employed == "Yes",
                                  np.random.normal(1.0, 0.35, N),
                                  np.random.normal(1.0, 0.12, N))
    applicant_income = (base_income * income_boost * self_emp_variance).round(0).clip(150, 81000)

    coapplicant_income = np.where(
        married == "Yes",
        (np.random.gamma(2.0, 900, N) * np.random.choice([0, 1], N, p=[0.35, 0.65])).round(0),
        0
    )

    total_income = applicant_income + coapplicant_income
    loan_amount = (total_income * np.random.uniform(0.08, 0.22, N) / 10).round(0).clip(9, 700)

    loan_term = np.random.choice(
        [360, 180, 240, 120, 300, 60, 84], N,
        p=[0.72, 0.09, 0.06, 0.05, 0.04, 0.02, 0.02]
    )

    credit_history = np.random.choice([1.0, 0.0], N, p=[0.84, 0.16])

    df = pd.DataFrame({
        "Loan_ID": [f"LP{100000 + i}" for i in range(N)],
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income.astype(int),
        "CoapplicantIncome": coapplicant_income.astype(int),
        "LoanAmount": loan_amount.astype(int),
        "Loan_Amount_Term": loan_term.astype(float),
        "Credit_History": credit_history,
        "Property_Area": property_area,
    })

    # ---- Simulate the "true" approval process (what the model will learn) ----
    debt_to_income = df["LoanAmount"] * 1000 / (total_income + 1)
    score = (
        4.0 * df["Credit_History"]
        - 1.6 * debt_to_income
        + 0.35 * (df["Education"] == "Graduate").astype(int)
        + 0.15 * (df["Married"] == "Yes").astype(int)
        - 0.25 * (df["Self_Employed"] == "Yes").astype(int)
        + 0.10 * (df["Property_Area"] == "Semiurban").astype(int)
        + np.random.normal(0, 0.8, N)  # noise -> keeps accuracy realistic (~80-85%)
    )
    # Calibrate threshold so ~69% are approved, matching typical real-world
    # loan-approval base rates (and the classic Loan Prediction dataset).
    threshold = np.quantile(score, 0.31)
    df["Loan_Status"] = np.where(score > threshold, "Y", "N")

    # Inject a few missing values, like a real-world dataset
    for col in ["Gender", "Married", "Dependents", "Self_Employed", "LoanAmount",
                "Loan_Amount_Term", "Credit_History"]:
        mask = np.random.rand(N) < 0.03
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    data = generate()
    out_path = "/home/claude/smart_lender/dataset/loan_data.csv"
    data.to_csv(out_path, index=False)
    print(f"Synthetic dataset generated: {out_path}")
    print(data["Loan_Status"].value_counts(normalize=True))
    print(data.head())
