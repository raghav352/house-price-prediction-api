
from pathlib import Path
import joblib
import shap
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "house_price_pipeline.joblib"


# Load trained model
bundle = joblib.load(MODEL_PATH)

pipeline = bundle["pipeline"]

preprocessor = pipeline.named_steps["preprocessor"]

model = pipeline.named_steps["model"]


# Load dataset
dataset = fetch_california_housing(as_frame=True)

X = dataset.data
y = dataset.target

_, X_test, _, _ = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Select one house
sample = X_test.iloc[[0]]

# Apply preprocessing
transformed = preprocessor.transform(sample)

# Calculate SHAP values
explainer = shap.TreeExplainer(model)

shap_values = explainer(transformed)

# Add feature names
explanation = shap.Explanation(
    values=shap_values.values[0],
    base_values=shap_values.base_values[0],

    # Display original feature values
    data=sample.iloc[0].to_numpy(),

    feature_names=bundle["feature_names"]
)

# Generate waterfall plot
shap.plots.waterfall(
    explanation,
    show=False
)

plt.tight_layout()

plt.savefig(
    ROOT / "shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("SHAP waterfall plot saved successfully!")
