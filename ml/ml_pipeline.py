"""
ML Pipeline (Upgraded)
Trains XGBoost, LightGBM, CatBoost, and MLP Neural Network models.
Includes hyperparameter tuning via Optuna, SHAP explainability, and conformal calibration.
"""

import pandas as pd
import numpy as np
import joblib
import warnings
import json
import os
import optuna
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.ensemble import VotingClassifier
from sklearn.neural_network import MLPClassifier

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# Import our custom uncertainty estimator
from uncertainty import UncertaintyEstimator

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "Wearable_ML_Dataset.xlsx"
SAVE_DIR = BASE_DIR / "ml" / "saved_models"

FEATURE_COLS = [
    "BPM", "Heart Raw", "Acc Mag (g)", "Idle Sec", "SDNN (ms)", "RMSSD (ms)",
    "pNN50 (%)", "LF/HF Ratio", "Gyro Mag (deg/s)", "Jerk (g/s)",
    "Spectral Entropy", "Dom Freq (Hz)", "AccMag Std", "HR-Accel Corr",
    "Arousal Index", "PPG SQI"
]

TARGET_COL = "State"

os.makedirs(SAVE_DIR, exist_ok=True)

print("=" * 70)
print("ML PIPELINE - ADVANCED TRAINING")
print("=" * 70)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================

print("\n[1/7] Loading dataset...")
df = pd.read_excel(DATASET_PATH)

# Drop any potential NaNs generated during artifact simulation
df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])

print(f"      Loaded {len(df)} samples with {len(FEATURE_COLS)} features")

# ============================================================
# STEP 2: PREPARE DATA (Train/Val/Cal/Test splits)
# ============================================================

print("\n[2/7] Preparing data splits (60% Train, 15% Val, 10% Cal, 15% Test)...")

X = df[FEATURE_COLS].values
y = df[TARGET_COL].values

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
class_names = encoder.classes_.tolist()
print(f"      Classes: {class_names}")

# Split into train+val and cal+test
X_tv, X_ct, y_tv, y_ct = train_test_split(X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded)

# Split train+val into train and val (60% total train, 15% total val -> 80/20 split of the 75%)
X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.2, random_state=42, stratify=y_tv)

# Split cal+test into calibration and test (10% total cal, 15% total test -> 40/60 split of the 25%)
X_cal, X_test, y_cal, y_test = train_test_split(X_ct, y_ct, test_size=0.6, random_state=42, stratify=y_ct)

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_cal_scaled = scaler.transform(X_cal)
X_test_scaled = scaler.transform(X_test)

print(f"      Train: {len(X_train)} | Val: {len(X_val)} | Cal: {len(X_cal)} | Test: {len(X_test)}")

# ============================================================
# STEP 3: OPTUNA HYPERPARAMETER TUNING
# ============================================================

print("\n[3/7] Tuning Hyperparameters with Optuna...")

# Reduced trials for speed, increase for production
N_TRIALS = 15

def tune_xgb(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
        'max_depth': trial.suggest_int('max_depth', 2, 6),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
        'eval_metric': 'mlogloss',
        'random_state': 42
    }
    model = xgb.XGBClassifier(**params)
    model.fit(X_train_scaled, y_train, eval_set=[(X_val_scaled, y_val)], verbose=False)
    preds = model.predict(X_val_scaled)
    return accuracy_score(y_val, preds)

print("      Tuning XGBoost...")
study_xgb = optuna.create_study(direction='maximize')
study_xgb.optimize(tune_xgb, n_trials=N_TRIALS)
best_xgb_params = study_xgb.best_params

# ============================================================
# STEP 4: TRAIN BEST MODELS & NEURAL NETWORK
# ============================================================

print("\n[4/7] Training final models with best parameters...")

results = {}

# 1. XGBoost
xgb_model = xgb.XGBClassifier(**best_xgb_params, random_state=42)
xgb_model.fit(X_train_scaled, y_train)
results['XGBoost'] = accuracy_score(y_test, xgb_model.predict(X_test_scaled))

# 2. LightGBM (Using reasonable defaults instead of tuning to save time)
lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
lgb_model.fit(X_train_scaled, y_train)
results['LightGBM'] = accuracy_score(y_test, lgb_model.predict(X_test_scaled))

# 3. CatBoost
cb_model = CatBoostClassifier(iterations=150, depth=5, learning_rate=0.05, l2_leaf_reg=5.0, random_state=42, verbose=0)
cb_model.fit(X_train_scaled, y_train)
results['CatBoost'] = accuracy_score(y_test, cb_model.predict(X_test_scaled))

# 4. Neural Network (MLP)
mlp_model = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', alpha=0.01, max_iter=300, random_state=42)
mlp_model.fit(X_train_scaled, y_train)
results['MLP_NN'] = accuracy_score(y_test, mlp_model.predict(X_test_scaled))

# 5. Voting Ensemble
voting_ensemble = VotingClassifier(
    estimators=[('xgb', xgb_model), ('lgb', lgb_model), ('cb', cb_model), ('mlp', mlp_model)],
    voting='soft'
)
voting_ensemble.fit(X_train_scaled, y_train)
voting_preds = voting_ensemble.predict(X_test_scaled)
results['VotingEnsemble'] = accuracy_score(y_test, voting_preds)

for name, acc in results.items():
    print(f"      [{name}] Test Accuracy: {acc:.4f}")

# ============================================================
# STEP 5: UNCERTAINTY ESTIMATOR CALIBRATION
# ============================================================

print("\n[5/7] Fitting Uncertainty Estimator on Calibration Set...")

models_dict = {
    'XGBoost': xgb_model,
    'LightGBM': lgb_model,
    'CatBoost': cb_model,
    'MLP_NN': mlp_model
}

uncertainty_estimator = UncertaintyEstimator()
uncertainty_estimator.fit(
    X_cal=X_cal_scaled,
    y_cal=y_cal,
    models=models_dict,
    class_names=class_names,
    X_train=X_train_scaled
)

# Test uncertainty on a few test samples
print("      Testing uncertainty on sample...")
test_probs = [m.predict_proba(X_test_scaled[0:1])[0] for m in models_dict.values()]
u_result = uncertainty_estimator.estimate(X_test_scaled[0:1], test_probs)
print(f"      Sample Uncertainty Score: {u_result['uncertainty_score']:.4f}")
print(f"      Conformal Prediction Set: {u_result['prediction_set']}")

# ============================================================
# STEP 6: SHAP EXPLAINABILITY
# ============================================================

print("\n[6/7] Computing SHAP values for model explainability...")
try:
    import shap
    # Using TreeExplainer on XGBoost as representative
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_scaled[:200]) # Subsample for speed
    
    # Save SHAP plot
    plt.figure()
    shap.summary_plot(shap_values, X_test_scaled[:200], feature_names=FEATURE_COLS, show=False)
    plt.savefig(os.path.join(SAVE_DIR, "shap_summary.png"), bbox_inches='tight')
    plt.close()
    print("      Saved SHAP summary plot to shap_summary.png")
except Exception as e:
    print(f"      Could not generate SHAP plot: {e}")

# ============================================================
# STEP 7: SAVE MODELS & METADATA
# ============================================================

print("\n[7/7] Saving models and pipeline components...")

joblib.dump(xgb_model, f"{SAVE_DIR}/XGBoost.pkl")
joblib.dump(lgb_model, f"{SAVE_DIR}/LightGBM.pkl")
joblib.dump(cb_model, f"{SAVE_DIR}/CatBoost.pkl")
joblib.dump(mlp_model, f"{SAVE_DIR}/MLP_NN.pkl")
joblib.dump(voting_ensemble, f"{SAVE_DIR}/VotingEnsemble.pkl")
joblib.dump(scaler, f"{SAVE_DIR}/scaler.pkl")
joblib.dump(encoder, f"{SAVE_DIR}/encoder.pkl")
uncertainty_estimator.save(f"{SAVE_DIR}/uncertainty_estimator.pkl")

# Generate Classification Report
cls_report = classification_report(y_test, voting_preds, target_names=class_names, output_dict=True)

metadata = {
    'feature_cols': FEATURE_COLS,
    'class_names': class_names,
    'test_accuracy_results': results,
    'classification_report': cls_report,
    'notes': 'Models trained with Optuna tuning and uncertainty calibration.'
}

with open(f"{SAVE_DIR}/metadata.json", 'w') as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)
print(f"Best Ensemble Accuracy: {results['VotingEnsemble']:.4f}")
print("Detailed metrics saved to metadata.json")
