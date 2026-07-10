"""
train_model.py
---------------
Machine Learning Pipeline for Smart Lender, matching the project
architecture:

    Dataset Collection
        -> Data Preprocessing (missing values, encoding, outlier
           handling, SMOTE balancing, feature scaling)
        -> Train-Test Split
        -> Model Training (Decision Tree, Random Forest, KNN, XGBoost)
        -> Model Evaluation (Accuracy, Confusion Matrix,
           Classification Report, Cross Validation)
        -> Best Model Selection
        -> Model Storage (rdf.pkl, pickle/joblib serialization)

Run:
    python train_model.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "loan_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education",
                     "Self_Employed", "Property_Area"]
NUMERIC_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                 "Loan_Amount_Term", "Credit_History"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS
TARGET_COL = "Loan_Status"
OUTLIER_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]


# ---------------------------------------------------------------------
# 1. Dataset Collection
# ---------------------------------------------------------------------
def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"[1] Dataset Collection: loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------
# 2. Data Preprocessing
# ---------------------------------------------------------------------
def handle_missing_values(df):
    df = df.copy()
    for col in ["Gender", "Married", "Dependents", "Self_Employed"]:
        df[col] = df[col].fillna(df[col].mode()[0])
    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].mean())
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0])
    df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])
    print("    - Missing values handled (mean for numeric, mode for categorical)")
    return df


def handle_outliers(df):
    """Cap extreme values using the IQR method so a handful of very high
    incomes/loan amounts don't distort the model."""
    df = df.copy()
    for col in OUTLIER_COLS:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_capped = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower, upper)
        print(f"    - Outlier handling on {col}: capped {n_capped} values to [{lower:.0f}, {upper:.0f}]")
    return df


def encode_categorical(df, encoders=None, fit=True):
    df = df.copy()
    if encoders is None:
        encoders = {}
    for col in CATEGORICAL_COLS:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].astype(str).map(lambda v: v if v in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col])
    print("    - Categorical variables encoded (LabelEncoder)")
    return df, encoders


def preprocess(df):
    print("[2] Data Preprocessing:")
    df = handle_missing_values(df)
    df = handle_outliers(df)

    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["LoanAmount_log"] = np.log1p(df["LoanAmount"])
    df["TotalIncome_log"] = np.log1p(df["TotalIncome"])

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].map({"Y": 1, "N": 0})

    X_enc, encoders = encode_categorical(X, fit=True)
    return X_enc, y, encoders


# ---------------------------------------------------------------------
# 3. Train-Test Split, Feature Scaling, SMOTE Balancing
# ---------------------------------------------------------------------
def split_scale_balance(X, y):
    print("[3] Train-Test Split:")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    - Train: {X_train.shape[0]} rows, Test: {X_test.shape[0]} rows")

    print("    - Feature scaling (StandardScaler, fit on train only)")
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

    print(f"    - Class balance before SMOTE: {dict(y_train.value_counts())}")
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
    print(f"    - Class balance after SMOTE:  {dict(pd.Series(y_train_bal).value_counts())}")

    return X_train_bal, X_test_scaled, y_train_bal, y_test, scaler


# ---------------------------------------------------------------------
# 4 & 5. Model Training + Model Evaluation
# ---------------------------------------------------------------------
def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")

    print(f"\n{'-'*55}\n{name}")
    print(f"  Train accuracy      : {train_acc*100:.1f}%")
    print(f"  Test accuracy       : {test_acc*100:.1f}%")
    print(f"  5-fold CV accuracy  : {cv_scores.mean()*100:.1f}% (+/- {cv_scores.std()*100:.1f}%)")
    print("  Classification report (test set):")
    print(classification_report(y_test, model.predict(X_test), target_names=["Rejected", "Approved"]))

    return model, train_acc, test_acc, cv_scores.mean()


def plot_comparison(results):
    names = list(results.keys())
    train_accs = [results[n]["train_acc"] * 100 for n in names]
    test_accs = [results[n]["test_acc"] * 100 for n in names]
    cv_accs = [results[n]["cv_acc"] * 100 for n in names]

    x = np.arange(len(names))
    width = 0.26

    plt.figure(figsize=(9.5, 5.5))
    plt.bar(x - width, train_accs, width, label="Train Accuracy", color="#4C72B0")
    plt.bar(x, test_accs, width, label="Test Accuracy", color="#DD8452")
    plt.bar(x + width, cv_accs, width, label="5-fold CV Accuracy", color="#55A868")
    plt.xticks(x, names)
    plt.ylabel("Accuracy (%)")
    plt.title("Model Comparison — Smart Lender")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "model_comparison.png"), dpi=140)
    plt.close()


def plot_confusion(name, model, X_test, y_test):
    cm = confusion_matrix(y_test, model.predict(X_test))
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Rejected", "Approved"],
                yticklabels=["Rejected", "Approved"])
    plt.title(f"Confusion Matrix — {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "confusion_matrix_best.png"), dpi=140)
    plt.close()


def main():
    df = load_data()
    X, y, encoders = preprocess(df)
    X_train, X_test, y_train, y_test, scaler = split_scale_balance(X, y)

    results = {}
    fitted_models = {}

    print("\n[4] Model Training + [5] Model Evaluation")

    dt = DecisionTreeClassifier(max_depth=6, min_samples_leaf=8, random_state=42)
    dt, tr, te, cv = evaluate("Decision Tree", dt, X_train, X_test, y_train, y_test)
    results["Decision Tree"] = {"train_acc": tr, "test_acc": te, "cv_acc": cv}
    fitted_models["Decision Tree"] = dt

    rf = RandomForestClassifier(n_estimators=300, max_depth=8,
                                 min_samples_leaf=4, random_state=42, n_jobs=-1)
    rf, tr, te, cv = evaluate("Random Forest", rf, X_train, X_test, y_train, y_test)
    results["Random Forest"] = {"train_acc": tr, "test_acc": te, "cv_acc": cv}
    fitted_models["Random Forest"] = rf

    knn = KNeighborsClassifier(n_neighbors=15)
    knn, tr, te, cv = evaluate("KNN", knn, X_train, X_test, y_train, y_test)
    results["KNN"] = {"train_acc": tr, "test_acc": te, "cv_acc": cv}
    fitted_models["KNN"] = knn

    xgb = XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.7,
        min_child_weight=5, reg_alpha=0.3, reg_lambda=2.0,
        eval_metric="logloss", random_state=42
    )
    xgb, tr, te, cv = evaluate("XGBoost", xgb, X_train, X_test, y_train, y_test)
    results["XGBoost"] = {"train_acc": tr, "test_acc": te, "cv_acc": cv}
    fitted_models["XGBoost"] = xgb

    # ---- 6. Best Model Selection ----
    best_name = max(results, key=lambda n: results[n]["test_acc"])
    best_model = fitted_models[best_name]
    print(f"\n{'='*55}\n[6] BEST MODEL SELECTED: {best_name} "
          f"(test accuracy {results[best_name]['test_acc']*100:.1f}%)\n{'='*55}")

    plot_comparison(results)
    plot_confusion(best_name, best_model, X_test, y_test)

    # ---- 7. Model Storage ----
    joblib.dump(best_model, os.path.join(MODEL_DIR, "rdf.pkl"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "encoders.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    meta = {
        "best_model": best_name,
        "feature_cols": FEATURE_COLS,
        "results": {k: {"train_acc": round(v["train_acc"] * 100, 2),
                         "test_acc": round(v["test_acc"] * 100, 2),
                         "cv_acc": round(v["cv_acc"] * 100, 2)}
                    for k, v in results.items()},
    }
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n[7] Model Storage: saved model/rdf.pkl, model/encoders.pkl, "
          "model/scaler.pkl, model/meta.json")
    print("Saved charts to static/model_comparison.png and "
          "static/confusion_matrix_best.png")


if __name__ == "__main__":
    main()
