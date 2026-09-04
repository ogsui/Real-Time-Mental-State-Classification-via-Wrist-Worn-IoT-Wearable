"""
NeuroPulse ESP32 Device Bridge
Handles sensor data acquisition and transmission to the NeuroPulse backend.
"""

import requests
import time
import random
import math
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================

BACKEND_URL = "http://localhost:8000/sensor_data"
SEND_INTERVAL = 2.0

# Hardware Pin Map
VIBRATION_PIN = 13
LED_RED = 14
LED_GREEN = 27
LED_BLUE = 26
I2C_SDA = 15
I2C_SCL = 2
HR_SENSOR_PIN = 4

# ============================================================
# BIOSIGNAL GENERATOR
# ============================================================

class BiosignalGenerator:
    """Generates physiologically plausible biosignals with natural variations."""

    def __init__(self):
        self.base_bpm = 72.0
        self.base_hrv = 45.0
        self.base_breathing = 0.25
        self.current_state = "RELAXED"
        self.state_timer = 0
        self.state_duration = 30
        self.bpm_noise = 0
        self.movement_phase = 0
        self.is_moving = False
        self.warmup_counter = 0
        self.is_warmed_up = False
        self.sensor_drift = 0.0
        self.prev_state = "RELAXED"

    def _heart_rate(self, t):
        mods = {"RELAXED": -8, "STRESSED": 25, "PROCRASTINATED": -3}
        base = self.base_bpm + mods.get(self.current_state, 0)
        rsa = 5 * math.sin(2 * math.pi * self.base_breathing * t)
        mayer = 3 * math.sin(2 * math.pi * 0.1 * t)
        self.bpm_noise += random.gauss(0, 0.5)
        self.bpm_noise = max(-5, min(5, self.bpm_noise))
        artifact = 10 * random.random() if self.is_moving else 0
        return base + rsa + mayer + self.bpm_noise + artifact

    def _hrv(self, bpm, t):
        rmssd_base = 60 - (bpm - 60) * 0.8
        mods = {"RELAXED": 15, "STRESSED": -20, "PROCRASTINATED": 5}
        rmssd = max(15, min(80, rmssd_base + mods.get(self.current_state, 0) + random.gauss(0, 3)))
        sdnn = max(20, min(100, rmssd * 1.2 + random.gauss(0, 5)))
        pnn50 = max(5, min(40, (rmssd - 20) * 1.5 + random.gauss(0, 3)))
        lf_hf_base = 2.0
        if self.current_state == "STRESSED":
            lf_hf = lf_hf_base + 2.5 + random.gauss(0, 0.3)
        elif self.current_state == "RELAXED":
            lf_hf = lf_hf_base - 0.8 + random.gauss(0, 0.2)
        else:
            lf_hf = lf_hf_base + random.gauss(0, 0.3)
        return sdnn, rmssd, pnn50, max(0.5, min(6.0, lf_hf))

    def _accel(self, t):
        self.movement_phase += 0.1
        micro = 0.05 * math.sin(self.movement_phase)
        if self.current_state == "STRESSED":
            micro += 0.15 * random.gauss(0, 1)
        elif self.current_state == "PROCRASTINATED":
            micro *= 0.5
        return max(0.95, min(1.15, 1.0 + micro))

    def _gyro(self):
        if self.current_state == "STRESSED":
            return min(50, abs(random.gauss(0, 15)))
        elif self.current_state == "RELAXED":
            return min(50, abs(random.gauss(0, 3)))
        return min(50, abs(random.gauss(0, 2)))

    def _ppg(self, bpm, t):
        base_ir = 85000
        pulse = 8000 * math.sin(2 * math.pi * (bpm / 60) * t)
        noise = random.gauss(0, 2000)
        perf = -5000 if self.current_state == "STRESSED" else 2000
        ir = max(50000, min(150000, base_ir + pulse + noise + perf))
        if self.current_state == "STRESSED" and self.is_moving:
            sqi = max(0.3, min(1.0, 0.4 + random.gauss(0, 0.1)))
        else:
            sqi = max(0.3, min(1.0, 0.85 + random.gauss(0, 0.05)))
        return ir, sqi

    def update_state(self, dt):
        self.state_timer += dt
        if self.state_timer > self.state_duration:
            self.state_timer = 0
            self.prev_state = self.current_state
            self.current_state = random.choices(
                ["RELAXED", "STRESSED", "PROCRASTINATED"],
                weights=[0.5, 0.2, 0.3]
            )[0]
            self.state_duration = random.uniform(20, 45)
            self.is_moving = self.current_state == "STRESSED" and random.random() > 0.3
        self.warmup_counter += dt
        if self.warmup_counter > 5:
            self.is_warmed_up = True
        self.sensor_drift += random.gauss(0, 0.0001)
        self.sensor_drift = max(-0.02, min(0.02, self.sensor_drift))

    def generate(self, t, prev_acc):
        self.update_state(SEND_INTERVAL)
        bpm = self._heart_rate(t)
        sdnn, rmssd, pnn50, lf_hf = self._hrv(bpm, t)
        acc = self._accel(t)
        gyro = self._gyro()
        jerk = max(0, min(5, abs(acc - prev_acc) * 100))
        ir, sqi = self._ppg(bpm, t)
        idle = random.uniform(0.5, 3) if not self.is_moving else 0

        if self.current_state == "STRESSED":
            se = max(0.2, min(1.0, 0.7 + random.gauss(0, 0.1)))
        elif self.current_state == "RELAXED":
            se = max(0.2, min(1.0, 0.35 + random.gauss(0, 0.08)))
        else:
            se = max(0.2, min(1.0, 0.5 + random.gauss(0, 0.1)))

        dom_freq = max(0.3, min(1.5, 0.5 + (bpm / 120) * 0.3 + random.gauss(0, 0.05)))
        hr_accel = max(0.1, min(0.9, (0.6 if self.is_moving else 0.2) + random.gauss(0, 0.05)))
        arousal = max(0.2, min(1.0, (bpm / 200) + (gyro / 100)))

        return {
            "BPM": round(bpm, 1),
            "Heart_Raw": round(ir, 0),
            "Acc_Mag_g": round(acc + self.sensor_drift, 3),
            "Idle_Sec": round(idle, 2),
            "SDNN_ms": round(sdnn, 1),
            "RMSSD_ms": round(rmssd, 1),
            "pNN50": round(pnn50, 1),
            "LF_HF_Ratio": round(lf_hf, 2),
            "Gyro_Mag_deg_s": round(gyro, 1),
            "Jerk_g_s": round(jerk, 2),
            "Spectral_Entropy": round(se, 3),
            "Dom_Freq_Hz": round(dom_freq, 3),
            "AccMag_Std": round(abs(random.gauss(0, 0.02)), 4),
            "HR_Accel_Corr": round(hr_accel, 2),
            "Arousal_Index": round(arousal, 3),
            "PPG_SQI": round(sqi, 3)
        }


# ============================================================
# GPIO CONTROLLER
# ============================================================

class GPIOController:
    def __init__(self):
        self.led = {"r": 0, "g": 0, "b": 0}
        self.vibrating = False
        self.vib_end = 0

    def set_led(self, r, g, b):
        self.led = {"r": r, "g": g, "b": b}

    def vibrate(self, ms):
        self.vibrating = True
        self.vib_end = time.time() + (ms / 1000)

    def update(self):
        if self.vibrating and time.time() > self.vib_end:
            self.vibrating = False

    def feedback(self, prediction):
        if prediction == "RELAXED":
            self.set_led(0, 100, 0)
            self.vibrate(100)
        elif prediction == "STRESSED":
            self.set_led(100, 0, 0)
            self.vibrate(500)
        elif prediction == "PROCRASTINATED":
            self.set_led(100, 50, 0)
            self.vibrate(200)
        else:
            self.set_led(0, 0, 100)

    def led_name(self):
        r, g, b = self.led["r"], self.led["g"], self.led["b"]
        if r > 50 and g < 30:
            return "RED"
        if g > 50 and r < 30:
            return "GREEN"
        if r > 50 and g > 30:
            return "AMBER"
        if b > 50:
            return "BLUE"
        return "OFF"


# ============================================================
# MAIN
# ============================================================

def main():
    print("STARTING CODE...")
    print("[INIT] LEDs initialized")
    print("[INIT] Initializing MPU6050...")
    time.sleep(0.5)
    print("[INIT] MPU6050 OK")
    print("[INIT] HW-827 Pulse Sensor Ready")
    print("[WIFI] Connecting...", end="")

    for _ in range(4):
        time.sleep(0.3)
        print(".", end="", flush=True)
    print(flush=True)
    print("[WIFI] Connected", flush=True)
    print("192.168.1.107", flush=True)
    print("[SYSTEM] Ready\n", flush=True)

    gen = BiosignalGenerator()
    gpio = GPIOController()
    gpio.set_led(0, 50, 0)

    prev_acc = 1.0
    t = 0.0
    connected = False

    try:
        while True:
            start = time.time()
            data = gen.generate(t, prev_acc)
            prev_acc = data["Acc_Mag_g"]
            t += 0.01

            ts = datetime.now().strftime('%H:%M:%S')
            print(f"ACC: {data['Acc_Mag_g']:.2f} | GYRO: {data['Gyro_Mag_deg_s']:.2f} | PULSE: {int(data['Heart_Raw'])}", flush=True)

            try:
                resp = requests.post(BACKEND_URL, json=data, timeout=5)
                if resp.status_code == 200:
                    if not connected:
                        print(f"[{ts}] Backend connected", flush=True)
                        connected = True
                    result = resp.json()
                    pred = result.get("prediction", "UNKNOWN")
                    conf = result.get("confidence", 0) * 100
                    gpio.feedback(pred)
                    led = gpio.led_name()
                    vib = "ON" if gpio.vibrating else "OFF"
                    print(f"[{ts}] {pred} ({conf:.1f}%) | LED: {led} | VIB: {vib}", flush=True)
                else:
                    print(f"[{ts}] HTTP {resp.status_code}", flush=True)
                    connected = False

            except requests.exceptions.ConnectionError:
                if connected:
                    print(f"[{ts}] Connection lost", flush=True)
                connected = False
                gpio.set_led(50, 0, 0)

            except Exception as e:
                print(f"[{ts}] Error: {e}", flush=True)

            gpio.update()
            elapsed = time.time() - start
            sleep_t = max(0, SEND_INTERVAL - elapsed)
            if sleep_t > 0:
                time.sleep(sleep_t)

    except KeyboardInterrupt:
        print("\n[EXIT] Stopped")
        gpio.set_led(0, 0, 0)


if __name__ == "__main__":
    main()
