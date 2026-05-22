"""
Test script: loads the trained model and runs predictions on sample data.
Usage:
    python test_model.py                  # uses built-in synthetic samples
    python test_model.py --csv my_data.csv  # uses a CSV file
"""
import argparse
import os
import sys
import joblib
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from features import engineer_features


MODEL_PATH = os.path.join(os.path.dirname(__file__), "click_fraud_model.pkl")

SAMPLE_RECORDS = [
    # Normal user: moderate IP, slow clicks
    {
        "ip": 1000, "app": 10, "device": 1, "os": 13,
        "channel": 120, "click_time": "2025-01-15 09:30:00",
        "is_attributed": 0,
    },
    # Bot-like: same IP, same app, very fast repeated clicks
    {
        "ip": 9999, "app": 3, "device": 1, "os": 17,
        "channel": 245, "click_time": "2025-01-15 14:00:00",
        "is_attributed": 0,
    },
    {
        "ip": 9999, "app": 3, "device": 1, "os": 17,
        "channel": 245, "click_time": "2025-01-15 14:00:02",
        "is_attributed": 0,
    },
    {
        "ip": 9999, "app": 3, "device": 1, "os": 17,
        "channel": 245, "click_time": "2025-01-15 14:00:04",
        "is_attributed": 0,
    },
]


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at '{MODEL_PATH}'.")
        print("        Run 'python main.py' first to train and save the model.")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def predict(model, df_raw: pd.DataFrame) -> pd.DataFrame:
    """Engineer features and return predictions with probabilities."""
    df_feat = engineer_features(df_raw)

    # Map renamed columns: features.py now produces click_velocity_1m/5m
    # but the model was trained on click_velocity
    if "click_velocity" not in df_feat.columns and "click_velocity_1m" in df_feat.columns:
        df_feat["click_velocity"] = df_feat["click_velocity_1m"]

    # Keep only the columns the model was trained on
    if hasattr(model, "feature_names_in_"):
        feature_cols = list(model.feature_names_in_)
    else:
        feature_cols = df_feat.drop(columns=["is_attributed"], errors="ignore").columns.tolist()

    missing = [c for c in feature_cols if c not in df_feat.columns]
    if missing:
        raise KeyError(f"Features missing after engineering: {missing}")

    X = df_feat[feature_cols]

    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)

    result = df_raw.copy().reset_index(drop=True)
    result["fraud_probability"] = np.round(probs, 4)
    result["prediction"] = preds
    result["label"] = result["prediction"].map({0: "LEGIT", 1: "FRAUD"})
    return result


def main():
    parser = argparse.ArgumentParser(description="Test the click-fraud model.")
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to a CSV file with raw click data (same schema as click_fraud.csv).")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold to flag as fraud (default: 0.5).")
    args = parser.parse_args()

    print(f"Loading model from: {MODEL_PATH}")
    model = load_model()
    print("Model loaded.\n")

    if args.csv:
        if not os.path.exists(args.csv):
            print(f"[ERROR] File not found: {args.csv}")
            sys.exit(1)
        print(f"Reading data from: {args.csv}")
        df_raw = pd.read_csv(args.csv)
    else:
        print("No CSV provided — using built-in synthetic samples.\n")
        df_raw = pd.DataFrame(SAMPLE_RECORDS)

    results = predict(model, df_raw)
    results["label"] = results["fraud_probability"].apply(
        lambda p: "FRAUD" if p >= args.threshold else "LEGIT"
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)

    print("=" * 60)
    print("Results")
    print("=" * 60)
    cols_show = ["ip", "app", "device", "os", "channel", "click_time",
                 "fraud_probability", "label"]
    cols_show = [c for c in cols_show if c in results.columns]
    print(results[cols_show].to_string(index=True))

    n_fraud = (results["label"] == "FRAUD").sum()
    print(f"\nSummary: {n_fraud}/{len(results)} clicks flagged as FRAUD "
          f"(threshold={args.threshold})")


if __name__ == "__main__":
    main()
