"""
house_price_model.py
--------------------
Core ML module for house price prediction.
Contains model training, evaluation, and utility functions.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "floors",
            "age_years", "garage", "location_score"]
TARGET = "price"
MODEL_PATH = "saved_model.pkl"
SCALER_PATH = "saved_scaler.pkl"


# ──────────────────────────────────────────────
# Data Loading & Preprocessing
# ──────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset from a CSV file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    df = pd.read_csv(filepath)
    print(f"✅ Loaded {len(df)} records from '{filepath}'")
    return df


def preprocess(df: pd.DataFrame):
    """
    Split features and target, scale features.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler
    """
    df = df.dropna()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ──────────────────────────────────────────────
# Model Building
# ──────────────────────────────────────────────
def get_models() -> dict:
    """Return a dictionary of candidate models."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    }


def train_model(model, X_train, y_train):
    """Train a single model and return it."""
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> dict:
    """Evaluate a model and return key metrics."""
    preds = model.predict(X_test)
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}


def compare_models(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """Train and evaluate all candidate models; return a comparison DataFrame."""
    models = get_models()
    results = []
    trained = {}

    for name, model in models.items():
        trained_model = train_model(model, X_train, y_train)
        metrics = evaluate_model(trained_model, X_test, y_test)
        metrics["Model"] = name
        results.append(metrics)
        trained[name] = trained_model
        print(f"  {name:25s} → MAE: ${metrics['MAE']:,.0f}  RMSE: ${metrics['RMSE']:,.0f}  R²: {metrics['R2']}")

    return pd.DataFrame(results).set_index("Model"), trained


# ──────────────────────────────────────────────
# Save & Load
# ──────────────────────────────────────────────
def save_model(model, scaler, model_path=MODEL_PATH, scaler_path=SCALER_PATH):
    """Persist the trained model and scaler to disk."""
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"💾 Model saved to '{model_path}', scaler to '{scaler_path}'")


def load_model(model_path=MODEL_PATH, scaler_path=SCALER_PATH):
    """Load a previously saved model and scaler."""
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print(f"📂 Model loaded from '{model_path}'")
    return model, scaler


# ──────────────────────────────────────────────
# Prediction
# ──────────────────────────────────────────────
def predict_price(model, scaler, input_dict: dict) -> float:
    """
    Predict house price for a single property.

    Parameters
    ----------
    input_dict : dict with keys matching FEATURES
        e.g. {"area_sqft": 1800, "bedrooms": 3, ...}

    Returns
    -------
    Predicted price as a float.
    """
    row = pd.DataFrame([input_dict])[FEATURES]
    row_scaled = scaler.transform(row)
    prediction = model.predict(row_scaled)[0]
    return round(prediction, 2)


def feature_importance(model, model_name: str) -> pd.Series:
    """Return feature importances (only for tree-based models)."""
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=FEATURES)
        return imp.sort_values(ascending=False)
    else:
        print(f"ℹ️  '{model_name}' does not support feature importances.")
        return pd.Series(dtype=float)
