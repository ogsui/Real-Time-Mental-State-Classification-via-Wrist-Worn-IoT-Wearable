"""
NeuroPulse Inference Engine (Upgraded)
Performs real-time prediction with uncertainty estimation and person-specific calibration.
"""

import joblib
import numpy as np
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
import warnings

# Import modules safely
try:
    from ml.uncertainty import UncertaintyEstimator, get_confidence_tier
    from ml.calibration import PersonCalibrator
except ImportError:
    from uncertainty import UncertaintyEstimator, get_confidence_tier
    from calibration import PersonCalibrator

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "ml" / "saved_models"
PROFILES_DIR = BASE_DIR / "ml" / "data" / "profiles"

FEATURE_COLS = [
    "BPM", "Heart Raw", "Acc Mag (g)", "Idle Sec", "SDNN (ms)", "RMSSD (ms)",
    "pNN50 (%)", "LF/HF Ratio", "Gyro Mag (deg/s)", "Jerk (g/s)",
    "Spectral Entropy", "Dom Freq (Hz)", "AccMag Std", "HR-Accel Corr",
    "Arousal Index", "PPG SQI"
]

class NeuroPulseInference:
    """
    Real-time inference engine with uncertainty and calibration.
    """
    def __init__(self):
        self.models = {}
        self.scaler = None
        self.encoder = None
        self.class_names = None
        self.primary_model = None
        self.uncertainty_estimator = None
        self.calibrator = None
        self._load_models()

    def _load_models(self):
        print("[Inference] Loading models and calibrators...")
        
        # Load preprocessors
        self.scaler = joblib.load(MODEL_DIR / "scaler.pkl")
        self.encoder = joblib.load(MODEL_DIR / "encoder.pkl")
        self.class_names = self.encoder.classes_.tolist()
        
        # Load models
        self.models['XGBoost'] = joblib.load(MODEL_DIR / "XGBoost.pkl")
        self.models['LightGBM'] = joblib.load(MODEL_DIR / "LightGBM.pkl")
        self.models['CatBoost'] = joblib.load(MODEL_DIR / "CatBoost.pkl")
        self.models['MLP_NN'] = joblib.load(MODEL_DIR / "MLP_NN.pkl")
        
        self.primary_model = joblib.load(MODEL_DIR / "VotingEnsemble.pkl")
        self.models['VotingEnsemble'] = self.primary_model
        
        # Load Uncertainty Estimator
        self.uncertainty_estimator = UncertaintyEstimator()
        try:
            self.uncertainty_estimator.load(MODEL_DIR / "uncertainty_estimator.pkl")
            print("[Inference] Loaded Uncertainty Estimator")
        except Exception as e:
            print(f"[Inference] Warning: Could not load uncertainty estimator: {e}")
            
        # Initialize Person Calibrator
        self.calibrator = PersonCalibrator(str(PROFILES_DIR))
        print(f"[Inference] Loaded {len(self.calibrator.profiles)} user profiles")

    def _prepare_input(self, sensor_data: Dict[str, Any], user_id: Optional[str] = None) -> np.ndarray:
        """Convert sensor dictionary to scaled feature array."""
        # 1. Extract raw features
        features = []
        for col in FEATURE_COLS:
            # Flexible feature matching (handles space/underscore, symbols like (%), (°/s), /)
            val = sensor_data.get(col)
            if val is None:
                # Try replacing units/symbols
                alt_key = col.replace(" (°/s)", " (deg/s)")
                val = sensor_data.get(alt_key)
            if val is None:
                # Standardize to alphanumeric
                def clean(s):
                    return "".join(c for c in s if c.isalnum()).lower()
                clean_col = clean(col)
                for k, v in sensor_data.items():
                    if clean(k) == clean_col:
                        val = v
                        break
            if val is not None:
                features.append(float(val))
            else:
                raise ValueError(f"Missing required feature: {col}")

        # Construct raw dict for calibrator
        raw_dict = dict(zip(FEATURE_COLS, features))

        # 2. Person-specific normalization (if profile exists)
        if user_id and user_id in self.calibrator.profiles:
            norm_dict = self.calibrator.normalize_features(user_id, raw_dict)
            norm_features = [norm_dict[col] for col in FEATURE_COLS]
            return np.array(norm_features).reshape(1, -1)

        # 3. Global scaling for uncalibrated input
        X = np.array(features).reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        return X_scaled

    def predict(self, sensor_data: Dict[str, Any], user_id: Optional[str] = None) -> Dict[str, Any]:
        """Perform inference with uncertainty estimation."""
        X_scaled = self._prepare_input(sensor_data, user_id)
        
        # Get individual model probabilities for uncertainty estimation
        model_probs = []
        model_names = ['XGBoost', 'LightGBM', 'CatBoost', 'MLP_NN']
        for name in model_names:
            try:
                probs = self.models[name].predict_proba(X_scaled)[0]
                model_probs.append(probs)
            except Exception:
                continue

        # Get primary prediction
        voting_probs = self.primary_model.predict_proba(X_scaled)[0]
        pred_idx = np.argmax(voting_probs)
        final_pred = self.class_names[pred_idx]
        
        # Estimate Uncertainty
        if self.uncertainty_estimator and self.uncertainty_estimator.is_fitted:
            uncertainty_info = self.uncertainty_estimator.estimate(X_scaled, model_probs, model_names)
        else:
            # Fallback
            max_prob = float(np.max(voting_probs))
            uncertainty_info = {
                'uncertainty_score': 1.0 - max_prob,
                'confidence_tier': get_confidence_tier(max_prob),
                'is_ood': False
            }

        return {
            'prediction': final_pred,
            'confidence': float(np.max(voting_probs)),
            'probabilities': {self.class_names[i]: float(voting_probs[i]) for i in range(len(self.class_names))},
            'uncertainty': uncertainty_info,
            'user_id': user_id,
            'is_calibrated': user_id in self.calibrator.profiles if user_id else False
        }

# Singleton instance
_inference_instance = None

def get_inference_engine() -> NeuroPulseInference:
    global _inference_instance
    if _inference_instance is None:
        _inference_instance = NeuroPulseInference()
    return _inference_instance

def predict(sensor_data: Dict[str, Any], user_id: Optional[str] = None) -> Dict[str, Any]:
    return get_inference_engine().predict(sensor_data, user_id)
