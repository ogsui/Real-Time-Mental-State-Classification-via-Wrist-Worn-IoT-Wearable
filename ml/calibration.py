"""
Person-Specific Calibration Module

Provides a mechanism to adapt global models to individual users by:
1. Storing per-user baseline statistics (mean/std of features at rest)
2. Normalizing features relative to the user's personal baseline
3. Detecting drift in baselines over time (e.g., due to illness or fatigue)
4. Fine-tuning the final layer on labeled user data (optional)
"""

import numpy as np
import pandas as pd
import joblib
import json
import os
from typing import Dict, List, Any, Optional
from datetime import datetime

class PersonCalibrator:
    """Handles person-specific calibration profiles."""
    
    def __init__(self, profiles_dir: str):
        self.profiles_dir = profiles_dir
        os.makedirs(self.profiles_dir, exist_ok=True)
        self.profiles = {}
        self._load_profiles()
        
    def _load_profiles(self):
        """Load all existing profiles from disk."""
        if not os.path.exists(self.profiles_dir):
            return
            
        for filename in os.listdir(self.profiles_dir):
            if filename.endswith(".json"):
                user_id = filename.replace(".json", "")
                filepath = os.path.join(self.profiles_dir, filename)
                try:
                    with open(filepath, 'r') as f:
                        self.profiles[user_id] = json.load(f)
                except Exception as e:
                    print(f"Error loading profile for {user_id}: {e}")

    def save_profile(self, user_id: str):
        """Save a specific user profile to disk."""
        if user_id not in self.profiles:
            return
            
        filepath = os.path.join(self.profiles_dir, f"{user_id}.json")
        with open(filepath, 'w') as f:
            json.dump(self.profiles[user_id], f, indent=2)

    def calibrate(self, user_id: str, baseline_data: List[Dict[str, float]], 
                  timestamp: Optional[str] = None) -> Dict[str, Any]:
        """
        Create or update a calibration profile using a 'rest' recording.
        
        Args:
            user_id: Unique identifier for the user
            baseline_data: List of sensor data dictionaries during a 2-minute rest
            timestamp: Optional ISO timestamp
            
        Returns:
            The created/updated profile
        """
        if not baseline_data:
            raise ValueError("Baseline data cannot be empty")
            
        df = pd.DataFrame(baseline_data)
        
        # Calculate mean and std for each feature
        baseline_stats = {}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                baseline_stats[col] = {
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std())
                }
                
        now = timestamp or datetime.now().isoformat()
        
        # Check for drift if profile already exists
        drift_detected = False
        drift_metrics = {}
        if user_id in self.profiles:
            old_stats = self.profiles[user_id].get("baseline_stats", {})
            for col, stats in baseline_stats.items():
                if col in old_stats:
                    # Simple drift check: if new mean is > 2 std deviations from old mean
                    old_mean = old_stats[col]["mean"]
                    old_std = old_stats[col]["std"] or 1e-5
                    z_score = abs(stats["mean"] - old_mean) / old_std
                    if z_score > 2.0:
                        drift_detected = True
                        drift_metrics[col] = z_score

        # Update or create profile
        profile = {
            "user_id": user_id,
            "last_calibrated": now,
            "baseline_stats": baseline_stats,
            "drift_detected": drift_detected,
            "drift_metrics": drift_metrics,
            "calibration_samples": len(baseline_data)
        }
        
        self.profiles[user_id] = profile
        self.save_profile(user_id)
        return profile

    def normalize_features(self, user_id: str, features: Dict[str, float]) -> Dict[str, float]:
        """
        Normalize features using the user's personal baseline.
        
        Args:
            user_id: User identifier
            features: Dictionary of raw features
            
        Returns:
            Dictionary of normalized features
        """
        if user_id not in self.profiles:
            # If no profile, return raw features (fallback to global model's scaler)
            return features
            
        baseline = self.profiles[user_id].get("baseline_stats", {})
        normalized = {}
        
        for feature, value in features.items():
            if feature in baseline:
                mean = baseline[feature]["mean"]
                std = baseline[feature]["std"]
                # Avoid division by zero
                std = std if std > 1e-5 else 1e-5
                # Z-score normalization
                normalized[feature] = (value - mean) / std
            else:
                normalized[feature] = value
                
        return normalized
        
    def get_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get a user's calibration profile."""
        return self.profiles.get(user_id)
