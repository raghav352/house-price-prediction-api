
from pathlib import Path
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# 1. Define project paths
ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models"

MODEL_PATH = MODEL_DIR / "house_price_pipeline.joblib"


# 2. Load dataset
print("Loading California Housing Dataset...")

dataset = fetch_california_housing(as_frame=True)

X = dataset.data
y = dataset.target

feature_names = X.columns.tolist()

print("Dataset shape:", X.shape)


# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# 4. Create preprocessing pipeline
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, feature_names)
    ],
    remainder="drop",
    verbose_feature_names_out=False
)


# 5. Create complete ML pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),

        ("model", RandomForestRegressor(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ]
)


# 6. Train model
print("\nTraining Random Forest model...")

pipeline.fit(X_train, y_train)

print("Model training completed!")


# 7. Make predictions
y_pred = pipeline.predict(X_test)


# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)


print("\nMODEL EVALUATION RESULTS")

print("-------------------------")

print("MAE:", round(mae, 4))

print("MSE:", round(mse, 4))

print("RMSE:", round(rmse, 4))

print("R2 Score:", round(r2, 4))


# 9. Save trained pipeline
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "pipeline": pipeline,
        "feature_names": feature_names,
        "metrics": {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2)
        }
    },
    MODEL_PATH
)

print("\nModel saved successfully!")

print("Saved at:", MODEL_PATH)
