<<<<<<< HEAD
# Smart Lender

ML-powered loan eligibility prediction system. Built to match this
architecture:

```
User Layer → Frontend Layer (HTML templates) → Flask Application Layer
    → Machine Learning Pipeline → Prediction Engine → Result back to user
```

## Project layout

```
smart_lender/
├── app.py                     # Flask Application Layer (routing, validation,
│                               #   prediction request processing, result rendering)
├── requirements.txt
├── dataset/
│   ├── generate_dataset.py    # Synthetic dataset generator (fallback/demo only)
│   ├── eda_analysis.py        # Exploratory data analysis — count/dist/bar charts
│   └── loan_data.csv          # Training data (real Loan Prediction dataset, 614 rows)
├── model/
│   ├── train_model.py         # Full ML pipeline (see below)
│   ├── rdf.pkl                # Saved best model (generated — pickle serialization)
│   ├── encoders.pkl           # LabelEncoders for categorical fields
│   ├── scaler.pkl             # StandardScaler (fit on training data)
│   └── meta.json              # Accuracy / CV comparison across all 4 models
├── templates/                 # Frontend Layer — HTML templates
│   ├── base.html
│   ├── home.html              # Home Page Introduction
│   ├── predict.html           # Loan Eligibility Prediction Interface (input form)
│   ├── submit.html            # Prediction Result Display
│   ├── insights.html          # EDA charts page
│   └── about.html             # Model comparison / "Model Room" page
└── static/
    ├── style.css
    ├── eda/                   # Generated EDA charts (count/dist/bar/heatmap)
    ├── model_comparison.png   # Train/test/CV accuracy bar chart
    └── confusion_matrix_best.png
```

## Machine Learning Pipeline (`model/train_model.py`)

```
Dataset Collection
  → Data Preprocessing
        - Handling missing values   (mean for numeric, mode for categorical)
        - Encoding categorical variables (LabelEncoder)
        - Outlier handling          (IQR capping on income / loan amount)
        - SMOTE balancing           (applied to the training set only)
        - Feature scaling           (StandardScaler)
  → Train-Test Split                (80/20, stratified)
  → Model Training                  (Decision Tree, Random Forest, KNN, XGBoost)
  → Model Evaluation                (Accuracy, Confusion Matrix,
                                      Classification Report, 5-fold Cross Validation)
  → Best Model Selection            (highest test accuracy)
  → Model Storage                   (rdf.pkl, pickle/joblib serialization)
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Dataset

`dataset/loan_data.csv` already contains the real Loan Prediction dataset
(614 applicants) with these columns:

```
Loan_ID, Gender, Married, Dependents, Education, Self_Employed,
ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
Credit_History, Property_Area, Loan_Status
```

To use your own data, replace this file with the same column names.

## 2. Explore the data (EDA)

```bash
cd dataset
python3 eda_analysis.py
cd ..
```

Saves count plots, distribution plots, approval-rate bar charts, a
scatter plot, and a correlation heatmap to `static/eda/`. View them at
**http://127.0.0.1:5000/insights** once the app is running.

## 3. Train the models

```bash
cd model
python3 train_model.py
cd ..
```

Prints preprocessing steps, per-model accuracy (train/test/cross-validation),
and a full classification report for each of the 4 models, then saves the
winner as `model/rdf.pkl`.

## 4. Run the web app

```bash
python3 app.py
```

Open **http://127.0.0.1:5000**

| Route | Purpose |
|---|---|
| `/` | Home page introduction |
| `/predict` (GET) | Loan application input form |
| `/submit` (POST) | Validates input, runs the prediction, renders the result |
| `/api/predict` (POST) | JSON API — accepts one applicant or a list, for batch scoring |
| `/insights` | EDA charts |
| `/about` | Model comparison across all 4 algorithms |

### Batch scoring example

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '[
        {"gender":"Male","married":"Yes","dependents":"0","education":"Graduate",
         "self_employed":"No","applicant_income":5400,"coapplicant_income":0,
         "loan_amount":128,"loan_term":360,"credit_history":1,"property_area":"Urban"},
        {"gender":"Female","married":"No","dependents":"0","education":"Not Graduate",
         "self_employed":"Yes","applicant_income":2100,"coapplicant_income":0,
         "loan_amount":90,"loan_term":360,"credit_history":0,"property_area":"Rural"}
      ]'
```

## Deploying to IBM Cloud

1. `pip freeze > requirements.txt` (already provided here)
2. Add a `Procfile`: `web: gunicorn app:app` (install `gunicorn` too)
3. Push via IBM Cloud Foundry CLI (`ibmcloud cf push`) or containerize
   with the included files and deploy via IBM Cloud Code Engine.
4. Make sure `model/rdf.pkl`, `model/encoders.pkl`, `model/scaler.pkl`,
   and `model/meta.json` are committed/uploaded — the app loads them at
   startup rather than retraining on every boot.

## Note on best-model selection

The pipeline always saves whichever model scores highest on the held-out
test set — on this real dataset, that's currently **Random Forest**
(XGBoost tends to overfit on a dataset this size, ~600 rows). This is a
normal, defensible outcome of real model comparison, not a bug. The app
reads the winning model's name dynamically, so nothing needs to change
if retraining on different/more data shifts the winner to XGBoost.
=======
# smartlender
>>>>>>> 42a2ed5cd8c8f78c8c3873c415ad2cc87fd2cc4c
