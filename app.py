from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
RESULTS_PATH = PROJECT_ROOT / "model_results.csv"

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
)


@st.cache_resource
def load_model(model_path: str, modified_time: float):
    del modified_time  # Streamlit includes it in the cache key to detect model updates.
    return joblib.load(model_path)


st.title("Loan Approval Prediction System")
st.caption("Machine-learning classification using the project's trained model.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python src/train.py` to create it.")
    st.stop()

model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
page = st.sidebar.radio("Navigation", ["Loan Prediction", "Model Performance"])

if page == "Loan Prediction":
    st.header("Applicant details")
    st.caption(
        "Enter values using the same units and definitions as the training dataset."
    )

    with st.form("loan_application"):
        left, right = st.columns(2)
        with left:
            gender = st.selectbox("Gender", ["Female", "Male"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", [0, 1, 2, 3])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            employment_status = st.selectbox(
                "Employment status",
                ["Salaried", "Self-Employed", "Unemployed"],
            )
            applicant_income = st.number_input(
                "Applicant income (dataset units)",
                min_value=0.0,
                value=60000.0,
                step=1000.0,
            )
        with right:
            coapplicant_income = st.number_input(
                "Co-applicant income (dataset units)",
                min_value=0.0,
                value=15000.0,
                step=1000.0,
            )
            loan_amount = st.number_input(
                "Loan amount (dataset units)",
                min_value=0.0,
                value=150000.0,
                step=5000.0,
            )
            loan_term = st.selectbox(
                "Loan term (months)", [60, 120, 180, 240, 300, 360], index=3
            )
            credit_history = st.selectbox("Credit history", [1, 0])
            property_area = st.selectbox(
                "Property area", ["Semiurban", "Rural", "Urban"]
            )
            age = st.number_input(
                "Age (years)", min_value=18, max_value=100, value=35, step=1
            )

        submitted = st.form_submit_button("Predict loan status", type="primary")

    if submitted:
        applicant = pd.DataFrame(
            [
                {
                    "Gender": gender,
                    "Married": married,
                    "Dependents": dependents,
                    "Education": education,
                    "Employment_Status": employment_status,
                    "Applicant_Income": applicant_income,
                    "Coapplicant_Income": coapplicant_income,
                    "Loan_Amount": loan_amount,
                    "Loan_Term": loan_term,
                    "Credit_History": credit_history,
                    "Property_Area": property_area,
                    "Age": age,
                }
            ]
        )
        prediction = str(model.predict(applicant)[0]).strip()
        st.subheader("Prediction result")
        if prediction.casefold() == "approved":
            st.success("Predicted status: Approved")
        elif prediction.casefold() == "rejected":
            st.error("Predicted status: Rejected")
        else:
            st.error(f"The model returned an unrecognized status: {prediction}")
        st.dataframe(applicant, width="stretch", hide_index=True)
        st.caption(
            "This is a model prediction for demonstration purposes, not a lending "
            "decision or financial advice."
        )

elif page == "Model Performance":
    st.header("Model performance comparison")
    if not RESULTS_PATH.exists():
        st.warning("Model results are not available. Run `python src/train.py` first.")
    else:
        results = pd.read_csv(RESULTS_PATH)
        required_columns = {
            "Model",
            "CV F1 Score",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
        }
        missing_columns = required_columns.difference(results.columns)
        if missing_columns:
            st.error(
                "The model results file is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )
        else:
            st.dataframe(results, width="stretch", hide_index=True)
            for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:
                st.subheader(f"{metric} comparison")
                chart_data = results.set_index("Model")[[metric]]
                st.bar_chart(chart_data)
            best_model = results.loc[results["CV F1 Score"].idxmax()]
            st.success(f"Best model by cross-validation F1: {best_model['Model']}")
