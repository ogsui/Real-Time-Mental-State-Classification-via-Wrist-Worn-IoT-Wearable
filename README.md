# Mental Well-Being Wearable

Real-time mental state classification using wearable IoT sensors, featuring person-specific calibration, uncertainty estimation, and a robust ML pipeline.

> **Status**: Active Development | Firmware v1.1 | ML Pipeline v2.0

---

## System Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌─────────────┐
│   ESP32     │────▶│  FastAPI     │───▶│  ML Models  │───▶│  Dashboard  │
│  Sensors    │     │  Backend     │     │  Inference  │     │  (Web UI)   │
└─────────────┘     └──────────────┘     └─────────────┘     └─────────────┘
     │                    │                    │                    │
  MPU6050              Port 8000            XGBoost          Real-time Charts
  MAX30105             REST API             LightGBM         Calibration
  Vibration            User Profiles        CatBoost         Uncertainty UI
  RGB LED                                   MLP NN
                                         Voting Ensemble
                                         Conformal Predictor
```

### Data Flow

1. **ESP32 Firmware** samples sensors at 100Hz, extracts 16 physiological features
2. **FastAPI Backend** receives features, applies user calibration, runs ML inference
3. **ML Pipeline** returns mental state prediction with uncertainty metrics
4. **Dashboard** visualizes trends, provides actionable insights

## Mental States Detected

| State | Description | Feedback |
|-------|-------------|----------|
| **RELAXED** | Calm, focused state | Green LED, short vibration |
| **STRESSED** | High stress detected | Red LED, double vibration |
| **PROCRASTINATED** | Low engagement | Orange LED, medium vibration |

---

## Major Features (v2.0)

### Person-Specific Calibration
Humans have vastly different physiological baselines (e.g., resting heart rate). The `/calibrate` endpoint allows a user to record 2 minutes of "rest" data. The system then computes their unique baseline statistics and normalizes all future sensor readings (z-score) against their personal profile. This dramatically improves real-world accuracy.

### Uncertainty Estimation
Mental states are rarely discrete boundaries. The pipeline estimates uncertainty for every prediction using:
1. **Conformal Prediction**: Generates guaranteed prediction sets (e.g., {"RELAXED", "PROCRASTINATED"}) rather than point estimates.
2. **Ensemble Disagreement**: Measures Jensen-Shannon divergence across the 4 models.
3. **Prediction Entropy**: Evaluates the flatness of the output probability distribution.
4. **OOD Detection**: Flags anomalies using Mahalanobis distance from the training manifold.

### Realistic Data Generation
The synthetic dataset generator simulates:
- Circadian rhythms (time-of-day variations in BPM)
- Temporal autocorrelation (mental states evolve smoothly over 5-minute sessions)
- Physiological coupling (e.g., high BPM causes low HRV)
- Motion artifacts and sensor dropouts

---

## Quick Start

### 1. Install Dependencies

```bash
cd C:\Users\lenovo\Desktop\NeuroPulse
pip install -r requirements.txt
```

### 2. Generate Synthetic Data
Generates ~15,000 samples across 50 simulated subjects.
```bash
python ml\generate_realistic_data.py
```

### 3. Train Models
Trains XGBoost, LightGBM, CatBoost, and MLP Neural Network. Tunes hyperparameters using Optuna and calibrates the uncertainty estimator.
```bash
python ml\ml_pipeline.py
```
*(Expect real-world-like accuracy of 70-85%, not overfitted 100%.)*

### 4. Start Backend

```bash
python backend\main.py
```
Server runs on: `http://localhost:8000`
API Docs: `http://localhost:8000/docs`

---

## Firmware Setup

### Hardware Requirements

| Component | Quantity | Purpose |
|-----------|----------|---------|
| ESP32 DevKit v1 | 1 | Main controller |
| MPU6050 | 1 | Accelerometer + Gyro |
| MAX30102/HW-827 | 1 | Heart rate sensor |
| Vibration Motor | 1 | Haptic feedback |
| RGB LED | 1 | Visual feedback |

### Wiring Diagram

```
ESP32          MPU6050        MAX30102       RGB LED        Vibration
───────        ───────        ────────       ───────        ───────────
3V3   ───────── VCC          ───────── VCC  ───────── VCC
GND   ───────── GND          ───────── GND  ───────── GND  ─────────── GND
GPIO 21 (SDA) ─ SDA          ───────── SDA
GPIO 22 (SCL) ─ SCL          ───────── SCL
GPIO 25       ─────────────────────────────── R
GPIO 33       ─────────────────────────────── G
GPIO 32       ─────────────────────────────── B
GPIO 26       ───────────────────────────────────────────────────── +
```

### Build & Upload Firmware

1. **Install PlatformIO** (VS Code extension or CLI)

2. **Configure WiFi and Backend** in `firmware/NeuroPulse_ESP32/NeuroPulse_ESP32.cpp`:
   ```cpp
   #define WIFI_SSID "YOUR_WIFI_SSID"
   #define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
   #define BACKEND_IP "192.168.1.100" // Your PC's IP
   ```

3. **Build and Upload**:
   ```bash
   cd firmware
   pio run -t upload
   ```

4. **Open Serial Monitor**:
   ```bash
   pio device monitor
   ```

### Firmware Features

- **100Hz sensor sampling** with 1-second feature windows
- **16 physiological features** extracted on-device
- **WiFi auto-reconnect** with fallback handling
- **Real-time feedback** via LED patterns and vibration
- **Error handling** for sensor failures

### LED Status Indicators

| Color | Pattern | Meaning |
|-------|---------|---------|
| Blue (solid) | Init | System initializing |
| Yellow (solid) | Connecting | WiFi connecting |
| Green (solid) | Ready | Connected, collecting data |
| Green (pulse) | Relaxed | Calm state detected |
| Red (fast blink) | Stressed | High stress alert |
| Orange (slow pulse) | Procrastinating | Low engagement |

### Troubleshooting

| Issue | Solution |
|-------|----------|
| MPU6050 not found | Check I2C wiring (SDA/SCL), ensure 3.3V power |
| MAX30102 not found | Verify I2C address, try pulling SDA/SCL high with 4.7k resistors |
| WiFi won't connect | Double-check credentials, ensure 2.4GHz network (ESP32 doesn't support 5GHz) |
| Backend connection fails | Verify `BACKEND_IP` matches your PC's IP, check firewall allows port 8000 |
| LED not lighting | Check GPIO pin connections, ensure common cathode LED wiring |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/status` | System health, model info, calibration count |
| POST | `/sensor_data` | Get prediction and uncertainty metrics |
| POST | `/calibrate` | Create a person-specific baseline profile |

### Example: POST /sensor_data
Submit data with an optional `user_id` to use their calibrated profile.

```json
{
  "user_id": "user_123",
  "sensor_data": {
    "BPM": 85,
    "Heart_Raw": 1900,
    ...
  }
}
```

Response:
```json
{
  "prediction": "RELAXED",
  "confidence": 0.82,
  "uncertainty": {
    "uncertainty_score": 0.25,
    "confidence_tier": "HIGH",
    "is_ood": false,
    "prediction_set": ["RELAXED"]
  },
  "recommendation": "Great state! Maintain this calm focus.",
  "is_calibrated": true
}
```

---

## ML Models

| Model | Purpose |
|-------|---------|
| XGBoost | Primary boosted tree, handles non-linear interactions well. |
| LightGBM | Fast, leaf-wise tree growth, provides ensemble diversity. |
| CatBoost | Handles robust symmetric trees. |
| MLP Neural Network | Captures complex patterns missed by tree-based models. |
| **Voting Ensemble** | Averages probabilities (soft voting) for the final robust prediction. |
| **Uncertainty Estimator** | Computes OOD, entropy, and conformal prediction sets. |

### Model Explainability (SHAP)
During training, the pipeline generates a SHAP summary plot (`ml/saved_models/shap_summary.png`) explaining which physiological features (e.g., HRV RMSSD, Movement) drive the classifications.

---

## Dataset

The project includes two datasets for ML training:

| Dataset | Samples | Subjects | Purpose |
|---------|---------|----------|---------|
| `Wearable_Dataset.xlsx` | ~15,000 | 50 | Initial training with realistic synthetic data |
| `Wearable_ML_Dataset.xlsx` | Extended | 50+ | Enhanced feature set for model training |

### Data Features

- **Circadian rhythms**: Time-of-day variations in BPM
- **Temporal autocorrelation**: Mental states evolve smoothly over 5-minute sessions
- **Physiological coupling**: High BPM causes low HRV
- **Motion artifacts**: Simulated sensor dropouts for robustness

---

## Current Progress & Roadmap

### Completed (v2.0)

- [x] ML pipeline with 4 models + ensemble
- [x] Person-specific calibration system
- [x] Uncertainty estimation (conformal prediction, OOD detection)
- [x] Realistic synthetic data generator
- [x] FastAPI backend with REST API
- [x] ESP32 firmware with 16-feature extraction
- [x] WiFi auto-reconnection and error handling

### In Progress

- [ ] Dashboard web UI implementation
- [ ] WebSocket real-time streaming
- [ ] Multi-user profile management
- [ ] Mobile app integration

### Planned

- [ ] OOD model retraining on edge cases
- [ ] Battery optimization for ESP32
- [ ] Cloud deployment support
- [ ] Additional mental states (focused, anxious, fatigued)

---

## License

Apache-2.0 license - See LICENSE file for details.
