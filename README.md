# Loan Approval Prediction System

A Streamlit application that predicts `Approved` or `Rejected` using the
project's loan dataset and a scikit-learn pipeline. Applicant features match
the supplied dataset and notebook, including employment status and age.

## Project structure

```text
loan_prediction/
├── dataset/
│   └── loan_data.csv
├── models/
│   └── best_model.pkl
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── evaluate.py
│   ├── train.py
│   └── predict.py
├── app.py
├── model_results.csv
├── requirements.txt
├── README.md
└── loan.ipynb
```

`model_results.csv` and `models/best_model.pkl` are produced by training.
The checked-in model is included so the app can start before retraining.

## Models and evaluation

Training compares K-Nearest Neighbors, Support Vector Classifier, Gaussian
Naive Bayes, and Decision Tree pipelines. Each pipeline imputes missing values,
scales numerical features, one-hot encodes categories, and is tuned with a
stratified five-fold grid search. The best model is selected by the F1 score
for the `Approved` class. Accuracy, precision, recall, and F1 are reported on
a held-out test split.

## Run locally

From the project root, create and activate a virtual environment in
PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\train.py
python src\predict.py
streamlit run app.py
```

The app opens at `http://localhost:8501`. It has a loan prediction page and a
model performance page.

## Deploy with Streamlit Community Cloud

1. Push this repository to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/).
3. Create an app from the repository's `main` branch and set the main file to
   `app.py`.
4. Deploy. The checked-in model lets the app start without running training
   again; use `python src/train.py` locally to replace it and regenerate the
   comparison results.

Predictions are for demonstration purposes only and are not lending decisions
or financial advice.
