"""
FastAPI Backend
Real-time API for mental state classification from wearable sensors.
Includes Person-Specific Calibration and Uncertainty Estimation.
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any, Set
from datetime import datetime
import json
import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from ml.inference import predict, get_inference_engine

# ============================================================
# CONFIGURATION
# ============================================================

HISTORY_FILE = Path(__file__).parent / "prediction_history.json"
DASHBOARD_FILE = Path(__file__).parent.parent / "dashboard" / "index.html"
MAX_HISTORY = 500

app = FastAPI(
    title="NeuroPulse Mental State API",
    description="Real-time mental state classification with Uncertainty & Calibration",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# PYDANTIC MODELS
# ============================================================

class SensorData(BaseModel):
    BPM: float
    Heart_Raw: float
    Acc_Mag_g: float
    Idle_Sec: float
    SDNN_ms: float
    RMSSD_ms: float
    pNN50: float
    LF_HF_Ratio: float
    Gyro_Mag_deg_s: float
    Jerk_g_s: float
    Spectral_Entropy: float
    Dom_Freq_Hz: float
    AccMag_Std: float
    HR_Accel_Corr: float
    Arousal_Index: float
    PPG_SQI: float

class CalibrationRequest(BaseModel):
    user_id: str
    baseline_samples: List[SensorData]

# ============================================================
# GLOBAL STATE
# ============================================================

class AppState:
    def __init__(self):
        self.start_time = datetime.now()
        self.prediction_count = 0
        self.history: List[dict] = []
        self.latest: Optional[dict] = None
        self.latest_sensor: Optional[dict] = None
        self.last_device_ping: Optional[datetime] = None
        self.connected_ws: Set[WebSocket] = set()
        self._load_history()

    def _load_history(self):
        if HISTORY_FILE.exists():
            try:
                with open(HISTORY_FILE, 'r') as f:
                    self.history = json.load(f)
            except:
                pass

    def _save_history(self):
        with open(HISTORY_FILE, 'w') as f:
            json.dump(self.history[-MAX_HISTORY:], f, indent=2)

    def add_prediction(self, result: dict, sensor_data: dict):
        self.prediction_count += 1
        self.history.append(result)
        self.latest = result
        self.latest_sensor = sensor_data
        self.last_device_ping = datetime.now()
        self._save_history()

    def get_recommendation(self, prediction: str, uncertainty: Dict[str, Any]) -> str:
        confidence_tier = uncertainty.get("confidence_tier", "LOW")
        is_ood = uncertainty.get("is_ood", False)

        if is_ood:
            return "Unusual sensor patterns detected. Ensure wearable is positioned correctly."
        if confidence_tier == "LOW":
            return "Mental state is ambiguous or transitioning. Continuing to monitor."

        recommendations = {
            "RELAXED": "Great state! Maintain this calm focus. Consider deep work tasks.",
            "STRESSED": "Stress detected. Take a break, practice deep breathing, or do a quick walk.",
            "PROCRASTINATED": "Low engagement detected. Break tasks into smaller steps. Start with 5 minutes."
        }
        return recommendations.get(prediction, "Continue monitoring your state.")

    def is_device_connected(self) -> bool:
        if not self.last_device_ping:
            return False
        return (datetime.now() - self.last_device_ping).total_seconds() < 10

state = AppState()

# ============================================================
# WEBSOCKET BROADCAST
# ============================================================

async def broadcast(data: dict):
    dead = set()
    for ws in state.connected_ws:
        try:
            await ws.send_json(data)
        except:
            dead.add(ws)
    state.connected_ws -= dead

# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
async def startup_event():
    print("[API] Starting NeuroPulse Backend...")
    get_inference_engine()
    print("[API] All models loaded. System ready.")

# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/", tags=["Dashboard"])
async def serve_dashboard():
    """Serve the NeuroPulse monitoring dashboard."""
    return FileResponse(DASHBOARD_FILE)

@app.post("/sensor_data", tags=["Prediction"])
async def submit_sensor_data(data: SensorData, user_id: Optional[str] = None):
    """Accept sensor data from ESP32 and return mental state prediction."""
    sensor_dict = data.model_dump()

    try:
        result = predict(sensor_dict, user_id=user_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    result['timestamp'] = datetime.now().isoformat()
    result['recommendation'] = state.get_recommendation(
        result['prediction'], result['uncertainty']
    )

    state.add_prediction(result, sensor_dict)

    # Broadcast to all connected dashboard clients
    await broadcast({
        "type": "prediction",
        **result,
        "sensor_data": sensor_dict
    })

    return result

@app.post("/calibrate", tags=["Calibration"])
async def calibrate_user(request: CalibrationRequest):
    """Calibrate user resting baseline profile."""
    engine = get_inference_engine()
    if not engine.calibrator:
        raise HTTPException(status_code=500, detail="Person Calibrator is not initialized.")
    
    samples = [sample.model_dump() for sample in request.baseline_samples]
    try:
        profile = engine.calibrator.calibrate(request.user_id, samples)
        return {
            "status": "success",
            "message": f"User {request.user_id} calibrated successfully with {len(samples)} baseline samples.",
            "profile": profile
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/profile/{user_id}", tags=["Calibration"])
async def get_user_profile(user_id: str):
    """Retrieve personal baseline profile for a user."""
    engine = get_inference_engine()
    profile = engine.calibrator.get_profile(user_id) if engine.calibrator else None
    if not profile:
        raise HTTPException(status_code=404, detail=f"No profile found for user: {user_id}")
    return profile

@app.get("/latest", tags=["Data"])
async def get_latest():
    """Get the most recent prediction and device status."""
    if not state.latest:
        return {"status": "waiting", "device_connected": False}

    uptime = (datetime.now() - state.start_time).total_seconds()

    return {
        "status": "active",
        "prediction": state.latest,
        "sensor_data": state.latest_sensor,
        "device_connected": state.is_device_connected(),
        "total_predictions": state.prediction_count,
        "uptime_seconds": uptime
    }

@app.get("/history", tags=["Data"])
async def get_history(limit: int = 50):
    """Get prediction history."""
    return state.history[-limit:]

@app.get("/status", tags=["System"])
async def get_status():
    """Get system health and model info."""
    engine = get_inference_engine()
    uptime = (datetime.now() - state.start_time).total_seconds()
    return {
        "status": "healthy",
        "models_loaded": list(engine.models.keys()),
        "classes": engine.class_names,
        "uncertainty_enabled": engine.uncertainty_estimator is not None and engine.uncertainty_estimator.is_fitted,
        "calibrated_users": len(engine.calibrator.profiles) if engine.calibrator else 0,
        "uptime_seconds": uptime,
        "total_predictions": state.prediction_count,
        "device_connected": state.is_device_connected()
    }

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket for real-time dashboard updates."""
    await websocket.accept()
    state.connected_ws.add(websocket)
    try:
        await websocket.send_json({
            "type": "connected",
            "message": "NeuroPulse monitoring active"
        })
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        state.connected_ws.discard(websocket)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
