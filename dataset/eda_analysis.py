"""
eda_analysis.py
----------------
Exploratory Data Analysis for the Smart Lender loan dataset.
Generates:
  - Count plots for categorical features (Gender, Married, Education,
    Self_Employed, Property_Area, Credit_History, Loan_Status)
  - Distribution plots for numerical features (ApplicantIncome,
    CoapplicantIncome, LoanAmount)
  - Bar charts showing how approval rate varies by key features
    (Education, Credit_History, Property_Area, Married)

All charts are saved to static/eda/ so the Flask app can display them
on an "Insights" page.

Run:
    cd dataset
    python eda_analysis.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "loan_data.csv")
OUT_DIR = os.path.join(BASE_DIR, "static", "eda")
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_style("whitegrid")
PALETTE = ["#2F6E5D", "#B5432E", "#C9A227", "#5B6472"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=140)
    plt.close(fig)


def load():
    df = pd.read_csv(DATA_PATH)
    return df


def count_plots(df):
    cat_cols = ["Gender", "Married", "Dependents", "Education",
                "Self_Employed", "Property_Area", "Credit_History", "Loan_Status"]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    for ax, col in zip(axes, cat_cols):
        sns.countplot(x=df[col].astype(str), ax=ax, hue=df[col].astype(str),
                       palette=PALETTE, legend=False)
        ax.set_title(f"{col} — counts")
        ax.set_xlabel("")
        ax.tick_params(axis='x', rotation=20)
    save(fig, "count_plots.png")
    print("Saved count_plots.png")


def distribution_plots(df):
    num_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, col in zip(axes, num_cols):
        sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#2F6E5D", bins=30)
        ax.set_title(f"{col} — distribution")
    save(fig, "distribution_plots.png")
    print("Saved distribution_plots.png")

    # Log-transformed versions (income/loan amount are right-skewed;
    # log transform is a standard step before modeling)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    import numpy as np
    sns.histplot(np.log1p(df["ApplicantIncome"].dropna()), kde=True, ax=axes[0], color="#C9A227", bins=30)
    axes[0].set_title("ApplicantIncome (log-transformed)")
    sns.histplot(np.log1p(df["LoanAmount"].dropna()), kde=True, ax=axes[1], color="#C9A227", bins=30)
    axes[1].set_title("LoanAmount (log-transformed)")
    save(fig, "distribution_plots_log.png")
    print("Saved distribution_plots_log.png")


def approval_rate_bar_charts(df):
    d = df.copy()
    d["Approved"] = d["Loan_Status"].map({"Y": 1, "N": 0})

    factors = ["Education", "Credit_History", "Property_Area", "Married",
               "Self_Employed", "Gender"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    axes = axes.flatten()
    for ax, col in zip(axes, factors):
        rates = d.groupby(col)["Approved"].mean().sort_values(ascending=False) * 100
        sns.barplot(x=rates.index.astype(str), y=rates.values, ax=ax,
                    hue=rates.index.astype(str), palette=PALETTE, legend=False)
        ax.set_ylabel("Approval rate (%)")
        ax.set_xlabel("")
        ax.set_title(f"Approval rate by {col}")
        ax.set_ylim(0, 100)
        for i, v in enumerate(rates.values):
            ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=9)
    save(fig, "approval_rate_by_factor.png")
    print("Saved approval_rate_by_factor.png")


def income_vs_loan_scatter(df):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(
        data=df, x="ApplicantIncome", y="LoanAmount",
        hue="Loan_Status", palette={"Y": "#2F6E5D", "N": "#B5432E"}, ax=ax, alpha=0.75
    )
    ax.set_title("Applicant income vs. loan amount, by approval outcome")
    ax.set_xlim(0, df["ApplicantIncome"].quantile(0.97))
    save(fig, "income_vs_loanamount.png")
    print("Saved income_vs_loanamount.png")


def correlation_heatmap(df):
    d = df.copy()
    d["Approved"] = d["Loan_Status"].map({"Y": 1, "N": 0})
    num = d[["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
             "Loan_Amount_Term", "Credit_History", "Approved"]]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax)
    ax.set_title("Correlation between numeric features and approval")
    save(fig, "correlation_heatmap.png")
    print("Saved correlation_heatmap.png")


def print_summary(df):
    print("\n" + "=" * 55)
    print("EDA SUMMARY")
    print("=" * 55)
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    print("\nLoan_Status distribution:")
    print(df["Loan_Status"].value_counts(normalize=True).round(3) * 100)
    print("\nMissing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("\nApproval rate by Credit_History:")
    d = df.copy()
    d["Approved"] = d["Loan_Status"].map({"Y": 1, "N": 0})
    print((d.groupby("Credit_History")["Approved"].mean() * 100).round(1))


if __name__ == "__main__":
    df = load()
    print_summary(df)
    count_plots(df)
    distribution_plots(df)
    approval_rate_bar_charts(df)
    income_vs_loan_scatter(df)
    correlation_heatmap(df)
    print(f"\nAll charts saved to {OUT_DIR}")
