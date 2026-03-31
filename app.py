"""
app.py
------
Main entry point for the House Price Prediction project.

Usage
-----
  python app.py                   # Full pipeline (train + predict demo)
  python app.py --predict-only    # Load saved model and predict
"""

import argparse
import pandas as pd
from house_price_model import (
    load_data,
    preprocess,
    compare_models,
    save_model,
    load_model,
    predict_price,
    feature_importance,
    MODEL_PATH,
    SCALER_PATH,
)

DATASET_PATH = "house_price_dataset.csv"

# ── Sample house for demo prediction ──────────────────────────────────────────
SAMPLE_HOUSE = {
    "area_sqft":     1850,
    "bedrooms":      3,
    "bathrooms":     2,
    "floors":        2,
    "age_years":     8,
    "garage":        1,
    "location_score": 7,
}


def run_training_pipeline():
    """Load data, train models, pick the best one, and save it."""
    print("\n" + "="*55)
    print("   🏠  HOUSE PRICE PREDICTION — TRAINING PIPELINE")
    print("="*55)

    # 1. Load & preprocess
    df = load_data(DATASET_PATH)
    print(f"\n📊 Dataset shape : {df.shape}")
    print(f"   Columns       : {list(df.columns)}\n")

    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    # 2. Train & compare all models
    print("🔄 Training and evaluating models...\n")
    results_df, trained_models = compare_models(X_train, X_test, y_train, y_test)

    print("\n📈 Model Comparison:\n")
    print(results_df.to_string())

    # 3. Pick best model by R² score
    best_name = results_df["R2"].idxmax()
    best_model = trained_models[best_name]
    print(f"\n🏆 Best model: {best_name} (R² = {results_df.loc[best_name, 'R2']})")

    # 4. Feature importance
    imp = feature_importance(best_model, best_name)
    if not imp.empty:
        print("\n🔍 Feature Importances:")
        for feat, val in imp.items():
            bar = "█" * int(val * 40)
            print(f"   {feat:16s} {bar} {val:.4f}")

    # 5. Save
    save_model(best_model, scaler)
    return best_model, scaler


def run_prediction(model=None, scaler=None):
    """Make a prediction using the saved (or passed) model."""
    print("\n" + "="*55)
    print("   🔮  HOUSE PRICE PREDICTION — DEMO")
    print("="*55)

    if model is None or scaler is None:
        model, scaler = load_model()

    print("\n🏡 Sample House Details:")
    for k, v in SAMPLE_HOUSE.items():
        print(f"   {k:20s}: {v}")

    price = predict_price(model, scaler, SAMPLE_HOUSE)
    print(f"\n💰 Predicted Price : ${price:,.2f}")
    print("="*55 + "\n")


def interactive_predict(model, scaler):
    """Let the user enter their own house details interactively."""
    print("\n" + "="*55)
    print("   📝  INTERACTIVE PRICE PREDICTOR")
    print("="*55)
    print("Enter your house details below (press Enter for defaults):\n")

    defaults = SAMPLE_HOUSE
    fields = {
        "area_sqft":      ("Area in sq ft",       1500),
        "bedrooms":       ("Number of bedrooms",   3),
        "bathrooms":      ("Number of bathrooms",  2),
        "floors":         ("Number of floors",     1),
        "age_years":      ("Age of house (years)", 10),
        "garage":         ("Garage spaces (0-3)",  1),
        "location_score": ("Location score (1-10)", 6),
    }

    user_input = {}
    for key, (label, default) in fields.items():
        raw = input(f"   {label} [{default}]: ").strip()
        user_input[key] = float(raw) if raw else default

    price = predict_price(model, scaler, user_input)
    print(f"\n💰 Estimated House Price: ${price:,.2f}\n")


def main():
    parser = argparse.ArgumentParser(description="House Price Prediction App")
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Skip training; load saved model and run prediction demo"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive prediction prompt after training"
    )
    args = parser.parse_args()

    if args.predict_only:
        run_prediction()
    else:
        model, scaler = run_training_pipeline()
        run_prediction(model, scaler)
        if args.interactive:
            interactive_predict(model, scaler)


if __name__ == "__main__":
    main()
