
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import FastAPI, HTTPException

from app.schemas import HouseFeatures


# 1. Model path
ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models" / "house_price_pipeline.joblib"
)


# 2. Create FastAPI application
app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices using Machine Learning and SHAP",
    version="1.0.0"
)


# 3. Load trained model
@lru_cache(maxsize=1)
def load_bundle():

    if not MODEL_PATH.exists():

        raise RuntimeError(
            "Model not found. Run python train.py first."
        )

    return joblib.load(MODEL_PATH)


# 4. Home endpoint
@app.get("/")
def home():

    return {
        "message": "House Price Prediction API is running",
        "docs": "/docs",
        "endpoints": [
            "/health",
            "/predict",
            "/explain"
        ]
    }


# 5. Health check endpoint
@app.get("/health")
def health():

    try:

        load_bundle()

        return {
            "status": "healthy",
            "model_loaded": True
        }

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


# 6. Convert user input into DataFrame
def prepare_input(house, bundle):

    values = house.to_feature_dict()

    frame = pd.DataFrame(
        [values],
        columns=bundle["feature_names"]
    )

    return frame


# 7. SHAP explanation function
def explain_one(input_frame, bundle):

    pipeline = bundle["pipeline"]

    preprocessor = pipeline.named_steps["preprocessor"]

    model = pipeline.named_steps["model"]

    # Apply the same preprocessing used during training
    transformed = preprocessor.transform(input_frame)

    # Create SHAP TreeExplainer
    explainer = shap.TreeExplainer(model)

    # Calculate feature contributions
    shap_values = np.asarray(
        explainer.shap_values(transformed)
    ).reshape(-1)

    base_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    contributions = {
        name: float(value)
        for name, value in zip(
            bundle["feature_names"],
            shap_values
        )
    }

    return base_value, contributions


# 8. House price prediction endpoint
@app.post("/predict")
def predict(house: HouseFeatures):

    try:

        bundle = load_bundle()

        frame = prepare_input(house, bundle)

        prediction = float(
            bundle["pipeline"].predict(frame)[0]
        )

        # Dataset target is measured in $100,000 units
        price_usd = prediction * 100000

        return {
            "predicted_value_usd": round(price_usd, 2),

            "predicted_value_dataset_units": round(
                prediction, 4
            ),

            "currency": "USD",

            "note": "Educational estimate based on California Housing dataset."
        }

    except RuntimeError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


# 9. SHAP explanation endpoint
@app.post("/explain")
def explain(house: HouseFeatures):

    try:

        bundle = load_bundle()

        frame = prepare_input(house, bundle)

        prediction = float(
            bundle["pipeline"].predict(frame)[0]
        )

        base_value, contributions = explain_one(
            frame,
            bundle
        )

        # Sort features by absolute SHAP contribution
        ranked = sorted(
            contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True
        )

        return {

            "predicted_value_usd": round(
                prediction * 100000, 2
            ),

            "shap_base_value_dataset_units": round(
                base_value, 6
            ),

            "shap_contributions_dataset_units": {
                name: round(value, 6)
                for name, value in ranked
            },

            "interpretation": (
                "Positive SHAP values push the prediction "
                "above the baseline. Negative SHAP values "
                "push it below the baseline. Values are "
                "in units of $100,000."
            )
        }

    except RuntimeError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Could not create SHAP explanation: {exc}"
        )
