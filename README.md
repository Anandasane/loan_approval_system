# 💎 LoanIQ — Intelligent Loan Approval Prediction System

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-2.x-black?style=flat-square&logo=flask)
![XGBoost](https://img.shields.io/badge/XGBoost-ML_Model-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> An end-to-end Machine Learning project that predicts loan approval decisions using XGBoost, served via a Flask API and a modern dark-themed frontend UI.

---

## 📸 Project Overview

LoanIQ is a full-stack loan approval prediction system consisting of three parts:

- **ML Model** — XGBoost classifier trained on historical loan data with 9 models compared
- **Flask Backend** — REST API that loads the trained model and serves predictions
- **Frontend UI** — 4-step wizard interface with real-time EMI calculator and animated result panel

---

## 🗂️ Project Structure

```
Loan_Approval_System/
│
├── app.py                        # Flask backend server
├── check.py                      # Diagnostic script to verify setup
├── requirements.txt              # Python dependencies
│
├── loan_model.pkl                # Trained XGBoost model
├── encoders.pkl                  # Label encoders + fill values
├── feature_cols.pkl              # Ordered feature column list
│
├── templates/
│   └── index.html                # Frontend UI (4-step wizard)
│
├── Loan_approval.csv             # Your uploaded test dataset (367 rows)
│
└── notebooks/
    └── loan_approval_model.ipynb # Google Colab training notebook
```

---

## 🚀 Quick Start

### 1. Clone / Download the Project

```bash
git clone https://github.com/yourusername/LoanIQ.git
cd LoanIQ
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Add Model Files

Download the three `.pkl` files from Google Colab (see Training section) and place them in the root folder:

```
loan_model.pkl
encoders.pkl
feature_cols.pkl
```

### 4. Run the Server

Open a terminal (NOT the VS Code Run button) and run:

```bash
python app.py
```

You should see:

```
✅ Model loaded!
   Features : 16
   Encoders : ['Gender', 'Married', 'Education', 'Self_Employed']
🚀 Starting Flask server...
   URL: http://127.0.0.1:5000
 * Running on http://127.0.0.1:5000
```

### 5. Open in Browser

```
http://127.0.0.1:5000
```

---

## 📦 Requirements

Install all dependencies at once:

```bash
pip install flask flask-cors xgboost lightgbm scikit-learn pandas numpy imbalanced-learn joblib shap matplotlib seaborn
```

Or using `requirements.txt`:

```bash
pip install -r requirements.txt
```

**requirements.txt contents:**

```
flask
flask-cors
xgboost
lightgbm
scikit-learn
pandas
numpy
imbalanced-learn
joblib
shap
matplotlib
seaborn
```

---

## 🧠 ML Model Details

### Dataset

| Property         | Details                                      |
|------------------|----------------------------------------------|
| Training Source  | Public Loan Prediction Dataset (614 rows)    |
| Test File        | `Loan_approval.csv` (367 rows, no labels)    |
| Target Column    | `Loan_Status` — Y (Approved) / N (Rejected)  |
| Approval Rate    | ~69% Approved, ~31% Rejected                 |

### Input Features

| Feature               | Type        | Description                          |
|-----------------------|-------------|--------------------------------------|
| `Gender`              | Categorical | Male / Female                        |
| `Married`             | Categorical | Yes / No                             |
| `Dependents`          | Numerical   | 0 / 1 / 2 / 3+                       |
| `Education`           | Categorical | Graduate / Not Graduate              |
| `Self_Employed`       | Categorical | Yes / No                             |
| `ApplicantIncome`     | Numerical   | Monthly income of applicant          |
| `CoapplicantIncome`   | Numerical   | Monthly income of co-applicant       |
| `LoanAmount`          | Numerical   | Loan amount in thousands             |
| `Loan_Amount_Term`    | Numerical   | Repayment term in months             |
| `Credit_History`      | Binary      | 1 = Good, 0 = Bad                    |
| `Property_Area`       | Categorical | Urban / Semiurban / Rural            |

### Engineered Features

| New Feature              | Formula                                    |
|--------------------------|--------------------------------------------|
| `TotalIncome`            | ApplicantIncome + CoapplicantIncome         |
| `EMI`                    | LoanAmount / (Loan_Amount_Term + 1)         |
| `Loan_to_Income`         | LoanAmount / (TotalIncome + 1)             |
| `Balance_Income`         | TotalIncome − (EMI × 1000)                 |
| `LoanAmount_log`         | log1p(LoanAmount)                          |
| `TotalIncome_log`        | log1p(TotalIncome)                         |
| `ApplicantIncome_log`    | log1p(ApplicantIncome)                     |
| `Income_per_Loan_Term`   | TotalIncome / (Loan_Amount_Term + 1)       |

### Models Compared

| Model                | Notes                          |
|----------------------|--------------------------------|
| Logistic Regression  | Baseline linear model          |
| Decision Tree        | Simple rule-based              |
| Random Forest        | Ensemble of 100 trees          |
| Gradient Boosting    | Sequential boosting            |
| AdaBoost             | Adaptive boosting              |
| **XGBoost** ✅       | **Best model — used in prod**  |
| LightGBM             | Fast gradient boosting         |
| SVM                  | Support Vector Machine         |
| KNN                  | K-Nearest Neighbors            |

### Best Model — Tuned XGBoost

```python
XGBClassifier(
    n_estimators     = 200,
    max_depth        = 5,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    eval_metric      = 'logloss',
    random_state     = 42
)
```

### Preprocessing Pipeline

```
Raw Data
   ↓  Drop Loan_ID
   ↓  Impute missing values (mode → categorical, median → numerical)
   ↓  Feature Engineering (EMI, TotalIncome, log transforms, ratios)
   ↓  Label Encoding (binary columns)
   ↓  One-Hot Encoding (Property_Area)
   ↓  SMOTE — balance class imbalance
   ↓  Train/Test Split (80% / 20%)
   ↓  StandardScaler (distance-based models only)
   ↓  XGBoost Training + GridSearchCV Tuning
   ↓  Save as .pkl files
```

---

## 🌐 API Reference

### `GET /`

Returns the frontend HTML page.

---

### `POST /predict`

Accepts applicant data as JSON and returns a loan decision.

**Request Body:**

```json
{
  "gender"            : "Male",
  "married"           : "Yes",
  "dependents"        : 0,
  "education"         : "Graduate",
  "self_employed"     : "No",
  "applicant_income"  : 5000,
  "coapplicant_income": 2000,
  "loan_amount"       : 150,
  "loan_term"         : 360,
  "credit_history"    : 1,
  "property_area"     : "Urban"
}
```

**Success Response:**

```json
{
  "approved"   : true,
  "probability": 87.34,
  "confidence" : "Very High Confidence",
  "stats": {
    "emi"           : 415.05,
    "loan_to_income": 21.42,
    "balance_income": 6584.95,
    "total_income"  : 7000.0,
    "loan_amount"   : 150000,
    "credit_history": 1.0
  }
}
```

**Error Response:**

```json
{
  "error": "Description of what went wrong"
}
```

**Confidence Levels:**

| Probability   | Confidence Label       |
|---------------|------------------------|
| > 80%         | Very High Confidence   |
| 65% – 80%     | High Confidence        |
| 50% – 65%     | Moderate Confidence    |
| < 50%         | Low Confidence         |

---

## 🖥️ Frontend Features

The UI is a 4-step wizard at `templates/index.html`:

| Step | Section        | Fields                                                              |
|------|----------------|---------------------------------------------------------------------|
| 1    | Personal Info  | Gender, Married, Education, Self Employed, Dependents, Property Area |
| 2    | Financial Info | Applicant Income, Co-applicant Income, Credit History               |
| 3    | Loan Details   | Loan Amount slider, Loan Term slider, Live Summary card             |
| 4    | Result         | Decision, Probability bar, Stats grid, Factor bars                  |

**Live Summary Card (Step 3)** updates in real-time as you drag sliders:
- Estimated Monthly EMI
- Loan-to-Income Ratio (color-coded: green / yellow / red)
- Balance Income after EMI

**Result Panel (Step 4):**
- Approved ✅ / Rejected ❌ with pulsing animated icon
- Animated approval probability fill bar
- 6 key statistics cards
- Animated feature importance bars for 6 decision factors
- Confidence level label

---

## 📊 Training the Model (Google Colab)

To retrain the model from scratch:

1. Open the Colab notebook: `notebooks/loan_approval_model.ipynb`
2. Run all cells from top to bottom in order
3. The final cell downloads 3 files:

```python
from google.colab import files
files.download('loan_model.pkl')
files.download('encoders.pkl')
files.download('feature_cols.pkl')
```

4. Place all 3 files in the root `Loan_Approval_System/` folder next to `app.py`

---

## 🔧 Troubleshooting

### ❌ Flask exits immediately (code=0 in 0.07 seconds)

**Cause:** Using VS Code's "Run Code" button — it doesn't keep servers alive.

**Fix:** Use the integrated terminal instead:
```bash
cd "d:\machine learning\Loan_Approval_System"
python app.py
```

---

### ❌ `NameError: name 'encoders' is not defined`

**Cause:** The `encoders` variable wasn't captured properly in Colab.

**Fix:** Make sure you capture all 3 return values:
```python
X, y, encoders = preprocess(train_df, is_train=True)
joblib.dump(encoders, 'encoders.pkl')
```

---

### ❌ `FileNotFoundError: loan_model.pkl`

**Cause:** The `.pkl` files are missing or in the wrong folder.

**Fix:** Run the diagnostic script:
```bash
python check.py
```
All 3 files must be in the same folder as `app.py`.

---

### ❌ Frontend shows "Could not connect to server"

**Cause:** Flask server is not running.

**Fix:**
- Start Flask: `python app.py` in terminal
- Confirm it says `Running on http://127.0.0.1:5000`
- Check that the fetch URL in `index.html` is `http://127.0.0.1:5000/predict`

---

### ❌ Prediction always the same result

**Cause:** Feature column mismatch between training and inference.

**Fix:** Inspect your feature columns:
```python
import joblib
print(joblib.load('feature_cols.pkl'))
```
Ensure all 16 column names match exactly.

---

## 📁 File Reference

| File                  | Purpose                                           |
|-----------------------|---------------------------------------------------|
| `app.py`              | Flask server — loads model, serves `/predict`     |
| `check.py`            | Diagnostic — verifies all files and packages      |
| `templates/index.html`| Frontend — 4-step wizard + animated result panel  |
| `loan_model.pkl`      | Trained XGBoost model                             |
| `encoders.pkl`        | `fill_vals` dict + `label_encoders` dict          |
| `feature_cols.pkl`    | Ordered list of 16 training feature names         |
| `Loan_approval.csv`   | Test dataset — 367 applicants (no labels)         |
| `requirements.txt`    | All Python package dependencies                   |

---

## 🛠️ Tech Stack

| Layer      | Technology                                       |
|------------|--------------------------------------------------|
| ML Model   | Python, XGBoost, scikit-learn, SMOTE, SHAP       |
| Backend    | Flask, Flask-CORS, joblib, pandas, numpy         |
| Frontend   | HTML5, CSS3, Vanilla JavaScript                  |
| Fonts      | Google Fonts — Syne + DM Sans                    |
| Training   | Google Colab                                     |

---

## 🚀 Future Improvements

- Deploy to cloud (Render / Railway / Heroku) for a public URL
- Add batch prediction endpoint for uploading CSV files
- Show SHAP explanation per prediction directly in the UI
- Add database logging of all prediction results
- Build an admin dashboard for prediction analytics
- Add user authentication for production use

---

## 📄 License

This project is licensed under the **MIT License** — free to use for educational and personal projects.

---

> ⚠️ **Disclaimer:** This system is for **educational and demonstration purposes only**. It should not be used as the sole basis for real financial or credit decisions.
