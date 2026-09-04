import unittest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.main import app

client = TestClient(app)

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

class TestBackendAPI(unittest.TestCase):
    def test_status_endpoint(self):
        response = client.get("/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("models_loaded", data)

    def test_sensor_data_prediction(self):
        response = client.post("/sensor_data", json=SAMPLE_SENSOR_DATA)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("prediction", data)
        self.assertIn("confidence", data)
        self.assertIn("uncertainty", data)

    def test_calibration_and_profile_endpoint(self):
        calib_payload = {
            "user_id": "test_api_user",
            "baseline_samples": [SAMPLE_SENSOR_DATA for _ in range(3)]
        }
        res_cal = client.post("/calibrate", json=calib_payload)
        self.assertEqual(res_cal.status_code, 200)
        self.assertEqual(res_cal.json()["status"], "success")

        res_prof = client.get("/profile/test_api_user")
        self.assertEqual(res_prof.status_code, 200)
        self.assertEqual(res_prof.json()["user_id"], "test_api_user")

if __name__ == "__main__":
    unittest.main()
