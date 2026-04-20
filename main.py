import os
import pandas as pd
from data_generator import generate_synthetic_data
from features import engineer_features
from model import train_model
from explain import explain_model

def main():
    print("--- Starting Click Fraud Detection Pipeline ---")
    
    # 1. Generate Data
    if os.path.exists('click_fraud.csv'):
        os.remove('click_fraud.csv') # Force regeneration for new features/size
        
    print("Step 1: Generating synthetic data (50k samples)...")
    df_raw = generate_synthetic_data(n_samples=50000, fraud_rate=0.10)
    df_raw.to_csv('click_fraud.csv', index=False)
    
    # 2. Feature Engineering
    print("\nStep 2: Engineering features...")
    df_features = engineer_features(df_raw)
    df_features.to_csv('features_processed.csv', index=False)
    
    # 3. Train Model
    print("\nStep 3: training model...")
    model, X_test, y_test = train_model(df_features)
    
    # 4. Explain Model
    print("\nStep 4: Generating explanations (using 30 samples for speed)...")
    explain_model(model, X_test.head(30))
    
    print("\n--- Pipeline Completed Successfully ---")
    print("Final Performance Check:")
    print(f"Metrics saved in logs. Check output for ROC-AUC and F1.")

if __name__ == "__main__":
    main()
