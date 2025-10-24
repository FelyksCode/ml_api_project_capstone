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

    # Convert all columns to numeric
    X = df.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Check column count matches model input
    if X.shape[1] != model.n_features_in_:
        return {
            "error": f"Feature count mismatch: model expects {model.n_features_in_}, got {X.shape[1]}"
        }

    # Predict
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    # Attach results to the original data
    df["is_fraud"] = (y_pred > 0).astype(int)
    df["probability"] = y_proba

    return {
        "file_name": file.filename,
        "total_rows": len(df),
        "total_fraud_detected": int(df['is_fraud'].sum()),
        "predictions": df.to_dict(orient="records")
    }
