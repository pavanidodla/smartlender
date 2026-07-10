"""
app.py
------
Smart Lender - Flask Application Layer.

Matches the project architecture:
    Routing using Flask
    -> Form handling using POST requests
    -> Input validation
    -> Prediction request processing (Flask loads rdf.pkl, converts
       user input into a feature vector)
    -> Result rendering

Routes:
    GET  /          -> home.html    (Home Page Introduction)
    GET  /predict    -> predict.html (Loan Eligibility Prediction Interface / input form)
    POST /submit     -> submit.html  (Prediction Result Display)
    POST /api/predict -> JSON API for batch scoring
    GET  /insights, /about -> supporting analysis pages

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

app = Flask(__name__)

# ---- Prediction Engine: load rdf.pkl + preprocessing artifacts once, at startup ----
model = joblib.load(os.path.join(MODEL_DIR, "rdf.pkl"))
encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

with open(os.path.join(MODEL_DIR, "meta.json")) as f:
    META = json.load(f)

FEATURE_COLS = META["feature_cols"]
BEST_MODEL_NAME = META["best_model"]

CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education",
                     "Self_Employed", "Property_Area"]
NUMERIC_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                 "Loan_Amount_Term", "Credit_History"]

VALID_VALUES = {
    "Gender": {"Male", "Female"},
    "Married": {"Yes", "No"},
    "Dependents": {"0", "1", "2", "3+"},
    "Education": {"Graduate", "Not Graduate"},
    "Self_Employed": {"Yes", "No"},
    "Property_Area": {"Urban", "Semiurban", "Rural"},
}


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------
def validate_input(form):
    """Validates the submitted form. Returns (cleaned_dict, errors_list)."""
    errors = []
    cleaned = {}

    for field, label in [("gender", "Gender"), ("married", "Married status"),
                          ("dependents", "Dependents"), ("education", "Education"),
                          ("self_employed", "Employment status"),
                          ("property_area", "Property area")]:
        val = (form.get(field) or "").strip()
        if not val:
            errors.append(f"{label} is required.")
        cleaned[field] = val

    key_map = {"gender": "Gender", "married": "Married", "dependents": "Dependents",
               "education": "Education", "self_employed": "Self_Employed",
               "property_area": "Property_Area"}
    for field, col in key_map.items():
        if cleaned[field] and cleaned[field] not in VALID_VALUES[col]:
            errors.append(f"'{cleaned[field]}' is not a valid value for {col}.")

    for field, label, allow_zero in [
        ("applicant_income", "Applicant income", False),
        ("coapplicant_income", "Co-applicant income", True),
        ("loan_amount", "Loan amount", False),
    ]:
        raw = form.get(field, "")
        try:
            value = float(raw)
            if value < 0:
                errors.append(f"{label} cannot be negative.")
            elif value == 0 and not allow_zero:
                errors.append(f"{label} must be greater than 0.")
            cleaned[field] = value
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid number.")
            cleaned[field] = None

    try:
        cleaned["loan_term"] = float(form.get("loan_term", 360))
    except (TypeError, ValueError):
        errors.append("Loan term must be a valid number.")
        cleaned["loan_term"] = None

    if form.get("credit_history") not in ("0", "1"):
        errors.append("Credit history must be selected.")
        cleaned["credit_history"] = None
    else:
        cleaned["credit_history"] = float(form.get("credit_history"))

    return cleaned, errors


# ---------------------------------------------------------------------
# Prediction request processing
# ---------------------------------------------------------------------
def build_feature_vector(clean):
    """Converts validated user input into the feature vector the model expects."""
    row = {
        "Gender": clean["gender"],
        "Married": clean["married"],
        "Dependents": clean["dependents"],
        "Education": clean["education"],
        "Self_Employed": clean["self_employed"],
        "ApplicantIncome": clean["applicant_income"],
        "CoapplicantIncome": clean["coapplicant_income"],
        "LoanAmount": clean["loan_amount"],
        "Loan_Amount_Term": clean["loan_term"],
        "Credit_History": clean["credit_history"],
        "Property_Area": clean["property_area"],
    }
    df = pd.DataFrame([row])[FEATURE_COLS]

    for col in CATEGORICAL_COLS:
        le = encoders[col]
        val = str(df.at[0, col])
        if val not in le.classes_:
            val = le.classes_[0]
        df[col] = le.transform([val])

    X = scaler.transform(df)
    X = pd.DataFrame(X, columns=df.columns)
    return X, row


def run_prediction(clean):
    X, raw_row = build_feature_vector(clean)
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    approved = bool(pred == 1)
    confidence = round(float(proba[1] if approved else proba[0]) * 100, 1)

    risk_flag = None
    if raw_row["Credit_History"] == 0:
        risk_flag = "No credit history on file — recommend manual document verification."
    elif raw_row["Self_Employed"] == "Yes" and confidence < 70:
        risk_flag = "Irregular self-employed income with low model confidence — flagged for further scrutiny."

    return {
        "approved": approved,
        "status_text": "Loan Approved" if approved else "Loan Rejected",
        "confidence": confidence,
        "risk_flag": risk_flag,
        "model_used": BEST_MODEL_NAME,
        "input": raw_row,
    }


# ---------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------
@app.route("/")
def home():
    """Home Page Introduction."""
    return render_template("home.html", model_name=BEST_MODEL_NAME,
                            results=META["results"])


@app.route("/predict", methods=["GET"])
def predict():
    """Loan Eligibility Prediction Interface — the input form."""
    return render_template("predict.html", model_name=BEST_MODEL_NAME,
                            results=META["results"], errors=[], values={})


@app.route("/submit", methods=["POST"])
def submit():
    """Form handling (POST) -> input validation -> prediction -> result rendering."""
    clean, errors = validate_input(request.form)

    if errors:
        return render_template("predict.html", model_name=BEST_MODEL_NAME,
                                results=META["results"], errors=errors,
                                values=request.form)

    result = run_prediction(clean)

    if request.headers.get("Accept") == "application/json" or request.is_json:
        return jsonify(result)

    return render_template("submit.html", result=result)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API for batch / programmatic use (multiple applicants at once)."""
    payload = request.get_json(force=True)
    applicants = payload if isinstance(payload, list) else [payload]

    predictions = []
    for applicant in applicants:
        clean, errors = validate_input(applicant)
        if errors:
            predictions.append({"input": applicant, "errors": errors})
            continue
        predictions.append(run_prediction(clean))

    return jsonify({"model_used": BEST_MODEL_NAME, "predictions": predictions})


@app.route("/insights")
def insights():
    return render_template("insights.html")


@app.route("/about")
def about():
    return render_template("about.html", results=META["results"],
                            model_name=BEST_MODEL_NAME)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
