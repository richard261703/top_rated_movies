from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / "models" / "champion.joblib")

example = pd.DataFrame([{
    "tenure": 4,
    "MonthlyCharges": 95.50,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
    "TechSupport": "No",
    "PaperlessBilling": "Yes",
    "SeniorCitizen": 0
}])

prediction = int(model.predict(example)[0])
probability = float(model.predict_proba(example)[0, 1])
print(f"Predicción Churn: {prediction} (1=Sí, 0=No)")
print(f"Probabilidad estimada de churn: {probability:.1%}")
