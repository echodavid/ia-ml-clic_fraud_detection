import shap
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def explain_model(model, X_test):
    """
    Generates SHAP values and plots for model explanation.
    """
    print("Generating SHAP explanations...")
    
    # Use the generic Explainer which automatically chooses the best method
    # For HistGradientBoosting, it might use Kernel or Exact explainer if Tree isn't linked
    # We'll use a small sample for speed if it falls back to Kernel
    explainer = shap.Explainer(model.predict, X_test.head(50))
    shap_values = explainer(X_test.head(50))
    
    # 1. Summary Plot
    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    plt.savefig('shap_summary.png')
    print("Summary plot saved as 'shap_summary.png'")
    
    # 2. Individual Prediction (Waterfall plot)
    plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    plt.tight_layout()
    plt.savefig('shap_individual.png')
    print("Individual explanation saved as 'shap_individual.png'")

if __name__ == "__main__":
    model = joblib.load('click_fraud_model.pkl')
    # Load a small sample of processed data
    df = pd.read_csv('features_processed.csv').drop(columns=['is_attributed'])
    explain_model(model, df)

if __name__ == "__main__":
    model = joblib.load('click_fraud_model.pkl')
    # Load a small sample of processed data
    df = pd.read_csv('features_processed.csv').drop(columns=['is_attributed'])
    explain_model(model, df.head(100))
