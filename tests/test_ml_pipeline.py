import unittest
import numpy as np
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "ml"))

from ml.inference import get_inference_engine, predict
from ml.calibration import PersonCalibrator

SAMPLE_SENSOR_DATA = {
    "BPM": 72.0,
    "Heart_Raw": 1900.0,
    "Acc_Mag_g": 1.0,
    "Idle_Sec": 30.0,
    "SDNN_ms": 45.0,
    "RMSSD_ms": 35.0,
    "pNN50": 15.0,
    "LF_HF_Ratio": 1.5,
    "Gyro_Mag_deg_s": 5.0,
    "Jerk_g_s": 0.4,
    "Spectral_Entropy": 0.4,
    "Dom_Freq_Hz": 0.6,
    "AccMag_Std": 0.03,
    "HR_Accel_Corr": 0.15,
    "Arousal_Index": 0.35,
    "PPG_SQI": 0.8
}

class TestMLPipeline(unittest.TestCase):
    def test_inference_engine_loading(self):
        engine = get_inference_engine()
        self.assertIsNotNone(engine)
        self.assertIn("XGBoost", engine.models)
        self.assertIsNotNone(engine.primary_model)
        self.assertEqual(len(engine.class_names), 3)

    def test_predict_uncalibrated(self):
        res = predict(SAMPLE_SENSOR_DATA)
        self.assertIn("prediction", res)
        self.assertIn(res["prediction"], ["RELAXED", "STRESSED", "PROCRASTINATED"])
        self.assertIn("confidence", res)
        self.assertTrue(0.0 <= res["confidence"] <= 1.0)
        self.assertIn("uncertainty", res)

    def test_person_calibration(self):
        calibrator = PersonCalibrator(str(BASE_DIR / "tests" / "tmp_profiles"))
        user_id = "test_user_001"
        baseline = [SAMPLE_SENSOR_DATA.copy() for _ in range(5)]
        profile = calibrator.calibrate(user_id, baseline)
        
        self.assertEqual(profile["user_id"], user_id)
        self.assertIn("BPM", profile["baseline_stats"])
        self.assertIn(user_id, calibrator.profiles)
        
        res = predict(SAMPLE_SENSOR_DATA, user_id=user_id)
        self.assertEqual(res["user_id"], user_id)

if __name__ == "__main__":
    unittest.main()
