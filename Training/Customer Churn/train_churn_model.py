import os
import pandas as pd
import numpy as np
import json
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, roc_auc_score, 
                             precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    BOOSTERS_AVAILABLE = True
except ImportError:
    BOOSTERS_AVAILABLE = False


# PATHS

DATA_DIR = "Datasets"
MODEL_DIR = "Models"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

CSV_FILENAME = "Churn Dataset.csv"
file_path = os.path.join(DATA_DIR, CSV_FILENAME)

print(f"Looking for dataset at: {file_path}")
try:
    df = pd.read_csv(file_path)
    print(f"Dataset loaded. Records: {df.shape[0]}")
except FileNotFoundError:
    print(f"ERROR: Could not find {file_path}")
    exit()


# PREPROCESSING

if 'loyalty_member' in df.columns:
    df['loyalty_member'] = df['loyalty_member'].map({'No': 0, 'Yes': 1, 0: 0, 1: 1})
if 'churned' in df.columns:
    df['churned'] = df['churned'].map({'No': 0, 'Yes': 1, 0: 0, 1: 1})


# FEATURE ENGINEERING

median_days = None
median_browsing = None

if 'days_since_last_purchase' in df.columns:
    median_days = df['days_since_last_purchase'].median()
    df['is_recently_active'] = (df['days_since_last_purchase'] <= median_days).astype(int)
    df['is_slipping_away'] = ((df['days_since_last_purchase'] > median_days) &
                              (df['days_since_last_purchase'] <= median_days * 2)).astype(int)

    if 'browsing_frequency_per_week' in df.columns and 'satisfaction_score' in df.columns:
        median_browsing = df['browsing_frequency_per_week'].median()
        df['is_happy_lurker'] = (
            (df['days_since_last_purchase'] > median_days) &
            (df['browsing_frequency_per_week'] > median_browsing) &
            (df['satisfaction_score'] >= 8)
        ).astype(int)

    df = df.drop('days_since_last_purchase', axis=1)

if 'engagement_score' in df.columns:
    df = df.drop('engagement_score', axis=1)


# ISOLATE TARGET & IDs

if 'Customer_ID' in df.columns:
    customer_ids = df['Customer_ID']
    df = df.drop('Customer_ID', axis=1)
else:
    customer_ids = pd.Series(range(len(df)), name='Generated_ID')

y = df['churned']
X = df.drop('churned', axis=1)


# PERCENTILE SCALING

features_to_scale = [col for col in X.columns
                     if pd.api.types.is_numeric_dtype(X[col]) and X[col].nunique() > 10]

for col in features_to_scale:
    X[f'{col}_percentile'] = X[col].rank(pct=True)
    X = X.drop(columns=[col])

pipeline_config = {"scaled_features": features_to_scale}
with open(os.path.join(MODEL_DIR, 'churn_pipeline_config.json'), 'w') as f:
    json.dump(pipeline_config, f)

X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
    X, y, customer_ids, test_size=0.2, random_state=42, stratify=y
)


# MODEL BENCHMARKING

print("\n--- Initiating Model Benchmarking ---")

active_count = len(y_train[y_train == 0])
churned_count = len(y_train[y_train == 1])
raw_weight = active_count / churned_count if churned_count > 0 else 1.0
equilibrium_weight = raw_weight ** 0.75
print(f"Auto-calculated raw class ratio: {raw_weight:.2f}")
print(f"Applied Equilibrium Weight (Power 0.75): {equilibrium_weight:.2f}\n")

models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
    "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=200, max_depth=5, random_state=42, n_jobs=-1),
}

if BOOSTERS_AVAILABLE:
    models["XGBoost"] = XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=3, reg_lambda=10,
        scale_pos_weight=equilibrium_weight, eval_metric='auc', random_state=42, early_stopping_rounds=20
    )
    models["LightGBM"] = LGBMClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=3, reg_lambda=10,
        scale_pos_weight=equilibrium_weight, random_state=42
    )

def evaluate_and_optimize(y_true, y_prob):
    test_auc = roc_auc_score(y_true, y_prob)
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    pr_df = pd.DataFrame({'Threshold': thresholds, 'Precision': precisions[:-1], 'Recall': recalls[:-1]})
    pr_df['F1_Score'] = 2 * (pr_df['Precision'] * pr_df['Recall']) / (pr_df['Precision'] + pr_df['Recall'] + 1e-9)

    viable_thresholds = pr_df[pr_df['Recall'] >= 0.89]
    if len(viable_thresholds) > 0:
        optimal_spot = viable_thresholds.sort_values(by='F1_Score', ascending=False).iloc[0]
    else:
        optimal_spot = pr_df.sort_values(by='F1_Score', ascending=False).iloc[0]

    optimal_threshold = optimal_spot['Threshold']
    y_pred_optimal = (y_prob >= optimal_threshold).astype(int)

    return {
        'test_auc': test_auc,
        'optimal_threshold': optimal_threshold,
        'f1_score': optimal_spot['F1_Score'],
        'precision': optimal_spot['Precision'],
        'recall': optimal_spot['Recall'],
        'y_pred_optimal': y_pred_optimal,
        'classification_report_str': classification_report(y_true, y_pred_optimal, zero_division=0)
    }

results_list = []
for name, model in models.items():
    print(f"Training {name}...")

    if name in ["XGBoost", "LightGBM"]:
        eval_set = [(X_train, y_train), (X_test, y_test)]
        if name == "LightGBM":
            from lightgbm import early_stopping
            model.fit(X_train, y_train, eval_set=eval_set, eval_metric='auc', 
                      callbacks=[early_stopping(20, verbose=False)])
        else:
            model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
    else:
        model.fit(X_train, y_train)

    y_prob_test = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_and_optimize(y_test, y_prob_test)

    print(f"\n--- {name} (Threshold: {metrics['optimal_threshold']:.4f}) ---")
    print(metrics['classification_report_str'])

    results_list.append({
        'Model': name,
        'Test_AUC': metrics['test_auc'],
        'F1_Score': metrics['f1_score'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall'],
        'Best_Threshold': metrics['optimal_threshold'],
        'Model_Object': model,
        'Predictions': metrics['y_pred_optimal']
    })
    print(f"{name} evaluation complete.\n")


# SELECT BEST & SAVE ARTIFACT

results_df = pd.DataFrame(results_list)
best_model_row = results_df.sort_values(by='F1_Score', ascending=False).iloc[0]
best_model_name = best_model_row['Model']
best_model_object = best_model_row['Model_Object']
best_threshold = best_model_row['Best_Threshold']

print("\n--- Model Comparison Summary ---")
print("Optimization Goal: Maximize F1 Score while maintaining Recall >= 0.89")
display_cols = ['Model', 'F1_Score', 'Precision', 'Recall', 'Test_AUC', 'Best_Threshold']
print(results_df[display_cols].round(4).to_string(index=False))
print(f"\nBest Performing Model: {best_model_name}")

# Save unified artifact with everything needed for inference
artifact = {
    "model": best_model_object,
    "columns": list(X_train.columns),
    "threshold": float(best_threshold),
    "median_days": float(median_days) if median_days is not None else None,
    "median_browsing": float(median_browsing) if median_browsing is not None else None,
    "best_model_name": best_model_name
}
model_path = os.path.join(MODEL_DIR, "Churn Model.joblib")
joblib.dump(artifact, model_path)
print(f"\nBest model ({best_model_name}) saved to '{model_path}'")
print("Ready for Inference Deployment!")