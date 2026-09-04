"""
NeuroPulse Backend Test Script
Tests all API endpoints without needing hardware
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

# Test sensor data profiles
PROFILES = {
    "relaxed": {
        "BPM": 65,
        "Heart_Raw": 1800,
        "Acc_Mag_g": 1.0,
        "Idle_Sec": 60,
        "SDNN_ms": 55.0,
        "RMSSD_ms": 45.0,
        "pNN50": 18.0,
        "LF_HF_Ratio": 1.2,
        "Gyro_Mag_deg_s": 5.0,
        "Jerk_g_s": 0.3,
        "Spectral_Entropy": 0.3,
        "Dom_Freq_Hz": 0.5,
        "AccMag_Std": 0.02,
        "HR_Accel_Corr": 0.1,
        "Arousal_Index": 0.3,
        "PPG_SQI": 0.85
    },
    "stressed": {
        "BPM": 110,
        "Heart_Raw": 2200,
        "Acc_Mag_g": 1.3,
        "Idle_Sec": 0,
        "SDNN_ms": 20.0,
        "RMSSD_ms": 15.0,
        "pNN50": 3.0,
        "LF_HF_Ratio": 3.5,
        "Gyro_Mag_deg_s": 50.0,
        "Jerk_g_s": 3.0,
        "Spectral_Entropy": 0.85,
        "Dom_Freq_Hz": 1.2,
        "AccMag_Std": 0.25,
        "HR_Accel_Corr": 0.6,
        "Arousal_Index": 0.9,
        "PPG_SQI": 0.55
    },
    "procrastinated": {
        "BPM": 78,
        "Heart_Raw": 1950,
        "Acc_Mag_g": 1.02,
        "Idle_Sec": 120,
        "SDNN_ms": 35.0,
        "RMSSD_ms": 28.0,
        "pNN50": 8.0,
        "LF_HF_Ratio": 1.8,
        "Gyro_Mag_deg_s": 10.0,
        "Jerk_g_s": 0.5,
        "Spectral_Entropy": 0.5,
        "Dom_Freq_Hz": 0.7,
        "AccMag_Std": 0.05,
        "HR_Accel_Corr": 0.2,
        "Arousal_Index": 0.4,
        "PPG_SQI": 0.72
    }
}

def test_api():
    print("=" * 60)
    print("NEUROPULSE BACKEND API TEST")
    print("=" * 60)

    # Test 1: Root endpoint (serves dashboard HTML)
    print("\n[TEST 1] GET /")
    try:
        response = requests.get(f"{BASE_URL}/")
        print(f"  Status: {response.status_code}")
        print(f"  Content-Type: {response.headers.get('content-type')}")
    except Exception as e:
        print(f"  ERROR: {e}")
        print("  >> Make sure backend is running: python backend\\main.py")
        return False

    # Test 2: Status endpoint
    print("\n[TEST 2] GET /status")
    try:
        response = requests.get(f"{BASE_URL}/status")
        data = response.json()
        print(f"  Status: {data['status']}")
        print(f"  Models loaded: {len(data['models_loaded'])}")
        print(f"  Classes: {data['classes']}")
    except Exception as e:
        print(f"  ERROR: {e}")
        return False

    # Test 3: Prediction for each profile
    print("\n[TEST 3] POST /sensor_data (3 profiles)")
    for profile_name, sensor_data in PROFILES.items():
        try:
            response = requests.post(f"{BASE_URL}/sensor_data", json=sensor_data)
            result = response.json()
            print(f"\n  {profile_name.upper()} Profile:")
            print(f"    Prediction: {result['prediction']}")
            print(f"    Confidence: {result['confidence']:.1%}")
            print(f"    Recommendation: {result['recommendation'][:60]}...")
        except Exception as e:
            print(f"  ERROR for {profile_name}: {e}")
            return False

    # Test 4: History endpoint
    print("\n[TEST 4] GET /history")
    try:
        response = requests.get(f"{BASE_URL}/history")
        history = response.json()
        print(f"  Total predictions in history: {len(history)}")
        if history:
            print(f"  Latest: {history[-1]['prediction']}")
    except Exception as e:
        print(f"  ERROR: {e}")
        return False

    # Test 5: Batch predictions
    print("\n[TEST 5] Batch predictions (10 random samples)")
    import random
    for i in range(10):
        profile = random.choice(list(PROFILES.values()))
        # Add small noise
        noisy_data = {k: v * (1 + random.uniform(-0.05, 0.05)) if isinstance(v, (int, float)) else v
                      for k, v in profile.items()}
        try:
            response = requests.post(f"{BASE_URL}/sensor_data", json=noisy_data)
            result = response.json()
            print(f"  [{i+1}] {result['prediction']} ({result['confidence']:.1%})")
        except Exception as e:
            print(f"  [{i+1}] ERROR: {e}")

    # Test 6: Calibration endpoints
    print("\n[TEST 6] POST /calibrate & GET /profile/test_user")
    calib_payload = {
        "user_id": "test_user_demo",
        "baseline_samples": [PROFILES["relaxed"] for _ in range(5)]
    }
    try:
        response = requests.post(f"{BASE_URL}/calibrate", json=calib_payload)
        print(f"  Calibrate response: {response.json()['status']}")
        prof_resp = requests.get(f"{BASE_URL}/profile/test_user_demo")
        print(f"  Profile loaded for: {prof_resp.json()['user_id']}")
    except Exception as e:
        print(f"  ERROR: {e}")
        return False

    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED!")
    print("=" * 60)
    print("\nNext: Open dashboard/index.html in your browser to see the UI")
    return True

if __name__ == "__main__":
    test_api()
