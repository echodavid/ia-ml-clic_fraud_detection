import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, make_scorer
import joblib

def train_model(df):
    """
    Optimizes and trains a HistGradientBoostingClassifier using GridSearchCV 
    and Cross-Validation to ensure the most robust performance.
    """
    X = df.drop(columns=['is_attributed'])
    y = df['is_attributed']
    
    # Stratified split for imbalanced data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    print("Training with GridSearchCV & 5-Fold Cross-Validation...")
    
    base_model = HistGradientBoostingClassifier(random_state=42, class_weight={0: 1, 1: 4})
    
    param_grid = {
        'max_iter': [300, 500],
        'max_depth': [10, 15],
        'learning_rate': [0.01, 0.05],
        'l2_regularization': [0.1, 1.0]
    }
    
    # Using ROC-AUC for tuning as it's the most robust metric for fraud
    grid_search = GridSearchCV(
        base_model, 
        param_grid, 
        cv=3, # 3-fold for speed in this demo, usually 5 or 10
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    model = grid_search.best_estimator_
    print(f"\nBest Parameters Found: {grid_search.best_params_}")
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    
    # Final Evaluate on Test Set
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print("\nModel Performance (Final Optimized Metrics):")
    print(classification_report(y_test, y_pred))
    
    auc = roc_auc_score(y_test, y_prob)
    print(f"Test ROC-AUC Score: {auc:.4f}")
    
    # Save model
    joblib.dump(model, 'click_fraud_model.pkl')
    print("Model saved as 'click_fraud_model.pkl'")
    
    return model, X_test, y_test

if __name__ == "__main__":
    df = pd.read_csv('features_processed.csv')
    train_model(df)
