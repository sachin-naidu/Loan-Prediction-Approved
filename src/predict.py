from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run `python src/train.py` first."
        )

    model = joblib.load(MODEL_PATH)
    applicant = pd.DataFrame(
        [
            {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": 1,
                "Education": "Graduate",
                "Employment_Status": "Salaried",
                "Applicant_Income": 60000,
                "Coapplicant_Income": 15000,
                "Loan_Amount": 150000,
                "Loan_Term": 240,
                "Credit_History": 1,
                "Property_Area": "Urban",
                "Age": 35,
            }
        ]
    )
    prediction = model.predict(applicant)[0]
    print(f"Loan Status: {prediction}")


if __name__ == "__main__":
    main()
