
import pandas as pd
import joblib

# Load Saved Model
model = joblib.load("churn_model.pkl")

# New Customer Data
customer = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 140.0
}])

# Make Prediction
prediction = model.predict(customer)

# Display Result
if prediction[0] == 1:
    print("Prediction: Customer is likely to Churn")
else:
    print("Prediction: Customer is likely to Stay")
