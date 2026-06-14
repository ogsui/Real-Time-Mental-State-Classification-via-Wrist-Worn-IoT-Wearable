"""
Uncertainty Estimation Module

Provides multiple uncertainty quantification methods:
1. Ensemble disagreement (Jensen-Shannon divergence)
2. Prediction entropy (Shannon entropy)
3. Conformal prediction (calibrated prediction sets)
4. OOD detection (Mahalanobis distance)
5. Confidence tiering (HIGH/MEDIUM/LOW)
"""

import numpy as np
from scipy.spatial.distance import mahalanobis
from scipy.stats import entropy
from typing import Dict, List, Any
import joblib
import warnings

warnings.filterwarnings('ignore')

CONFIDENCE_THRESHOLDS = {'HIGH': 0.75, 'MEDIUM': 0.50, 'LOW': 0.0}

def get_confidence_tier(max_prob: float) -> str:
    if max_prob >= CONFIDENCE_THRESHOLDS['HIGH']:
        return 'HIGH'
    elif max_prob >= CONFIDENCE_THRESHOLDS['MEDIUM']:
        return 'MEDIUM'
    return 'LOW'


class UncertaintyEstimator:
    """Multi-method uncertainty quantification for mental state predictions."""

    def __init__(self):
        self.is_fitted = False
        self.conformal_scores = None
        self.conformal_alpha = 0.10
        self.train_mean = None
        self.train_cov_inv = None
        self.ood_threshold = None
        self.class_names = None
        self.n_classes = None

    def fit(self, X_cal, y_cal, models, class_names, X_train=None):
        """Fit on calibration data. models = dict of {name: model}."""
        self.class_names = class_names
        self.n_classes = len(class_names)
        self._fit_conformal(X_cal, y_cal, models)
        X_ref = X_train if X_train is not None else X_cal
        self._fit_ood(X_ref)
        self.is_fitted = True

    def _fit_conformal(self, X_cal, y_cal, models):
        all_probs = []
        for name, model in models.items():
            try:
                all_probs.append(model.predict_proba(X_cal))
            except Exception:
                continue
        if not all_probs:
            self.conformal_scores = np.array([0.5])
            return
        avg_probs = np.mean(all_probs, axis=0)
        self.conformal_scores = np.array([
            1.0 - avg_probs[i, y_cal[i]] for i in range(len(y_cal))
        ])

    def _fit_ood(self, X_ref):
        self.train_mean = np.mean(X_ref, axis=0)
        cov = np.cov(X_ref, rowvar=False) + np.eye(X_ref.shape[1]) * 1e-4
        try:
            self.train_cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            self.train_cov_inv = np.linalg.pinv(cov)
        distances = [self._maha(X_ref[i]) for i in range(len(X_ref))]
        self.ood_threshold = float(np.percentile(distances, 95))

    def _maha(self, x):
        try:
            return float(mahalanobis(x, self.train_mean, self.train_cov_inv))
        except Exception:
            return 0.0

    def estimate(self, X, model_probs, model_names=None):
        """Compute full uncertainty estimate for a single sample (1, n_features)."""
        avg_probs = np.mean(model_probs, axis=0)
        max_prob = float(np.max(avg_probs))

        if not self.is_fitted:
            return {
                'uncertainty_score': round(1.0 - max_prob, 4),
                'prediction_entropy': round(float(entropy(avg_probs + 1e-10)), 4),
                'ensemble_disagreement': 0.0,
                'confidence_tier': get_confidence_tier(max_prob),
                'prediction_set': list(self.class_names or []),
                'is_ood': False, 'mahalanobis_distance': 0.0, 'details': {}
            }

        disagreement = self._ensemble_disagreement(model_probs)
        pred_entropy = float(entropy(avg_probs + 1e-10))
        max_ent = float(np.log(self.n_classes))
        norm_entropy = pred_entropy / max_ent if max_ent > 0 else 0.0
        prediction_set = self._conformal_predict(avg_probs)
        maha_dist = self._maha(X.flatten())
        is_ood = maha_dist > self.ood_threshold if self.ood_threshold else False

        uncertainty = float(np.clip(
            0.35 * (1.0 - max_prob) + 0.25 * norm_entropy +
            0.25 * disagreement + 0.15 * min(maha_dist / (self.ood_threshold + 1e-10), 1.0),
            0.0, 1.0
        ))

        return {
            'uncertainty_score': round(uncertainty, 4),
            'prediction_entropy': round(pred_entropy, 4),
            'ensemble_disagreement': round(disagreement, 4),
            'confidence_tier': get_confidence_tier(max_prob),
            'prediction_set': prediction_set,
            'is_ood': bool(is_ood),
            'mahalanobis_distance': round(maha_dist, 4),
            'details': {
                'max_probability': round(max_prob, 4),
                'normalized_entropy': round(norm_entropy, 4),
                'ood_threshold': round(self.ood_threshold, 4) if self.ood_threshold else None,
                'conformal_set_size': len(prediction_set),
                'n_models_in_ensemble': len(model_probs)
            }
        }

    def _ensemble_disagreement(self, model_probs):
        if len(model_probs) < 2:
            return 0.0
        total_jsd, n_pairs = 0.0, 0
        for i in range(len(model_probs)):
            for j in range(i + 1, len(model_probs)):
                p, q = model_probs[i] + 1e-10, model_probs[j] + 1e-10
                m = 0.5 * (p + q)
                total_jsd += 0.5 * entropy(p, m) + 0.5 * entropy(q, m)
                n_pairs += 1
        return float(np.clip((total_jsd / n_pairs) / np.log(2), 0.0, 1.0)) if n_pairs else 0.0

    def _conformal_predict(self, avg_probs):
        if self.conformal_scores is None or self.class_names is None:
            return list(self.class_names or [])
        q = np.quantile(self.conformal_scores, 1 - self.conformal_alpha)
        threshold = 1.0 - q
        sorted_idx = np.argsort(-avg_probs)
        pset = []
        for idx in sorted_idx:
            pset.append(self.class_names[idx])
            if avg_probs[idx] < threshold and len(pset) > 1:
                pset.pop()
                break
        return pset if pset else [self.class_names[np.argmax(avg_probs)]]

    def save(self, path):
        joblib.dump({k: getattr(self, k) for k in [
            'conformal_scores', 'conformal_alpha', 'train_mean',
            'train_cov_inv', 'ood_threshold', 'class_names', 'n_classes', 'is_fitted'
        ]}, path)

    def load(self, path):
        for k, v in joblib.load(path).items():
            setattr(self, k, v)
