from fastapi import FastAPI, UploadFile, File
import pandas as pd
import joblib
import numpy as np
import io

app = FastAPI(title="Creditech Fraud Detection API")

# Load trained model
model = joblib.load("model/best_xgboost_model.joblib")

@app.get("/")
def root():
    return {"message": "Creditech Fraud Detection API is active"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accepts a CSV file, extracts only the features required by the trained model,
    and returns prediction results for each row.
    """
    # Read uploaded CSV
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))

    # Define numeric features your model was trained on
    required_features = ["Age", "Transaction_Amount", "Account_Balance", "Device_Type_Mobile"]

    # Check for missing columns
    missing = [c for c in required_features if c not in df.columns]
    if missing:
        return {"error": f"Missing required columns: {missing}"}

    # Extract only the required numeric features
    X = df[required_features].copy()

    # Ensure numeric conversion
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Validate shape
    if X.shape[1] != model.n_features_in_:
        return {
            "error": f"Feature count mismatch: model expects {model.n_features_in_}, got {X.shape[1]}"
        }

    # Predict
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    # Attach results to the original data
    df["is_fraud"] = y_pred
    df["probability"] = y_proba

    # Convert to JSON output
    results = df.to_dict(orient="records")

    return {
        "file_name": file.filename,
        "total_rows": len(df),
        "total_fraud_detected": int(df["is_fraud"].sum()),
        "predictions": results,
    }
