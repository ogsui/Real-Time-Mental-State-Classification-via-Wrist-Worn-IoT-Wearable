/*
 * ============================================================
 * ESP32 Firmware
 * ============================================================
 *
 * Wearable mental well-being monitoring system
 *
 * Hardware:
 *   - ESP32 DevKit v1
 *   - MPU6050 (Accelerometer + Gyroscope): SDA=15, SCL=2
 *   - HW-827 Heart Rate Sensor (MAX30102 compatible): Signal=4
 *   - Vibration Motor (GPIO 13)
 *   - RGB LED (R=14, G=27, B=26)
 *
 * Features:
 *   - Real-time sensor data acquisition
 *   - Feature extraction (16 features)
 *   - WiFi connectivity to backend
 *   - WebSocket/HTTP communication
 *   - Haptic and visual feedback
 *
 * ============================================================
 */
#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <MAX30105.h>

// ============================================================
// CONFIGURATION
// ============================================================

// WiFi Credentials
#define WIFI_SSID "Shivani"
#define WIFI_PASSWORD "Shivani123"

// Backend Server
#define BACKEND_IP "10.182.69.15" // Change to your PC's IP
#define BACKEND_PORT 8000

// Helper function to build backend URL
String getBackendUrl() {
  return "http://" + String(BACKEND_IP) + ":" + String(BACKEND_PORT) + "/sensor_data";
}

// Sampling
#define SAMPLE_RATE_HZ 100 // 100 Hz sampling
#define WINDOW_SIZE_SEC 1  // 1 second windows
#define SAMPLES_PER_WINDOW (SAMPLE_RATE_HZ * WINDOW_SIZE_SEC)

// Pin Definitions
#define VIBRATION_PIN 13
#define LED_RED 14
#define LED_GREEN 27
#define LED_BLUE 26

// I2C Pin Definitions
#define I2C_SDA 15
#define I2C_SCL 2

// HW-827 Heart Rate Sensor
#define HR_SENSOR_PIN 4

// ============================================================
// GLOBAL OBJECTS
// ============================================================

Adafruit_MPU6050 mpu;
MAX30105 particleSensor;

// ============================================================
// DATA BUFFERS
// ============================================================

struct SensorData
{
  float bpm[SAMPLES_PER_WINDOW];
  float heartRaw[SAMPLES_PER_WINDOW];
  float accMag[SAMPLES_PER_WINDOW];
  float gyroMag[SAMPLES_PER_WINDOW];
  float idleSec[SAMPLES_PER_WINDOW];
  uint16_t sampleCount = 0;
  unsigned long windowStart = 0;
};

SensorData sensorData;

// Feature storage
struct Features
{
  float bpm;
  float heartRaw;
  float accMag;
  float idleSec;
  float sdnn;
  float rmssd;
  float pnn50;
  float lfHfRatio;
  float gyroMag;
  float jerk;
  float spectralEntropy;
  float domFreq;
  float accMagStd;
  float hrAccelCorr;
  float arousalIndex;
  float ppgSqi;
};

Features features;

// ============================================================
// STATE MANAGEMENT
// ============================================================

enum SystemState
{
  STATE_INIT,
  STATE_CONNECTING_WIFI,
  STATE_CONNECTED_WIFI,
  STATE_CONNECTING_BACKEND,
  STATE_READY,
  STATE_PREDICTING,
  STATE_FEEDBACK
};

SystemState currentState = STATE_INIT;
unsigned long lastPredictionTime = 0;
int predictionInterval = 2000; // Predict every 2 seconds
unsigned long lastWiFiCheck = 0;
int wifiReconnectAttempts = 0;
const int MAX_WIFI_RECONNECT_ATTEMPTS = 5;

// ============================================================
// FUNCTION DECLARATIONS
// ============================================================

void initSensors();
void initWiFi();
void initLEDs();
void collectSensorData();
void computeFeatures();
bool sendToBackend();
void processPrediction(const String &response);
void setLEDColor(uint8_t r, uint8_t g, uint8_t b);
void vibrate(int duration_ms);
void feedbackForState(const String &state);

// ============================================================
// SETUP
// ============================================================

void setup()
{
  Serial.begin(115200);
  Serial.println("\n========================================");
  Serial.println("   ESP32 Firmware v1.0");
  Serial.println("========================================\n");

  // Initialize LEDs
  initLEDs();
  setLEDColor(0, 0, 50); // Blue for init

  // Initialize sensors
  initSensors();

  // Initialize WiFi
  initWiFi();

  sensorData.windowStart = millis();
  currentState = STATE_READY;

  Serial.println("\n[SYSTEM] Ready - Collecting data...");
  setLEDColor(0, 50, 0); // Green for ready
}

// ============================================================
// MAIN LOOP
// ============================================================

void loop()
{
  // WiFi reconnection check (every 5 seconds)
  if (millis() - lastWiFiCheck > 5000)
  {
    lastWiFiCheck = millis();
    if (WiFi.status() != WL_CONNECTED)
    {
      wifiReconnectAttempts++;
      Serial.printf("[WIFI] Reconnecting... (attempt %d/%d)\n", wifiReconnectAttempts, MAX_WIFI_RECONNECT_ATTEMPTS);
      setLEDColor(50, 50, 0); // Yellow for reconnecting

      if (wifiReconnectAttempts >= MAX_WIFI_RECONNECT_ATTEMPTS)
      {
        Serial.println("[WIFI] Max reconnect attempts reached, restarting WiFi...");
        WiFi.disconnect();
        WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
        wifiReconnectAttempts = 0;
      }
    }
    else
    {
      wifiReconnectAttempts = 0; // Reset on success
      if (currentState != STATE_READY && currentState != STATE_PREDICTING)
      {
        currentState = STATE_READY;
        setLEDColor(0, 50, 0); // Green for connected
      }
    }
  }

  // Collect sensor data
  collectSensorData();

  // Check if window is complete
  if (sensorData.sampleCount >= SAMPLES_PER_WINDOW)
  {
    // Compute features
    computeFeatures();

    // Send to backend only if WiFi is connected
    if (WiFi.status() == WL_CONNECTED)
    {
      currentState = STATE_PREDICTING;
      if (sendToBackend())
      {
        Serial.println("[SUCCESS] Prediction received");
      }
      else
      {
        Serial.println("[ERROR] Failed to get prediction");
      }
      currentState = STATE_READY;
    }
    else
    {
      Serial.println("[ERROR] WiFi not connected, skipping prediction");
      setLEDColor(50, 0, 0); // Red for error
    }

    // Reset window
    sensorData.sampleCount = 0;
    sensorData.windowStart = millis();
  }

  // Small delay for stability
  delay(1000 / SAMPLE_RATE_HZ);
}

// ============================================================
// INITIALIZATION FUNCTIONS
// ============================================================

void initLEDs()
{
  // Arduino 2.0 LEDC API
  ledcAttach(LED_RED, 5000, 8);
  ledcAttach(LED_GREEN, 5000, 8);
  ledcAttach(LED_BLUE, 5000, 8);

  pinMode(VIBRATION_PIN, OUTPUT);
  digitalWrite(VIBRATION_PIN, LOW);
  Serial.println("[INIT] LEDs initialized");
}

void initSensors()
{
  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(400000);

  // Initialize MPU6050
  while (!mpu.begin())
  {
    Serial.println("[ERROR] MPU6050 not found, retrying...");
    setLEDColor(50, 0, 0);
    delay(500);
    setLEDColor(0, 0, 0);
    delay(500);
  }
  Serial.println("[INIT] MPU6050 initialized");

  // Initialize MAX30105 (Heart Rate)
  while (!particleSensor.begin(Wire, I2C_SPEED_FAST))
  {
    Serial.println("[ERROR] MAX30105 not found, retrying...");
    setLEDColor(50, 0, 0);
    delay(500);
    setLEDColor(0, 0, 0);
    delay(500);
  }

  particleSensor.setup();
  particleSensor.setPulseAmplitudeRed(0x0A);
  particleSensor.setPulseAmplitudeGreen(0);
  Serial.println("[INIT] MAX30105 initialized");

  setLEDColor(0, 50, 0);
  delay(200);
  setLEDColor(0, 0, 0);
}

void initWiFi()
{
  currentState = STATE_CONNECTING_WIFI;
  Serial.print("[WIFI] Connecting to ");
  Serial.println(WIFI_SSID);

  setLEDColor(50, 50, 0); // Yellow for connecting

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30)
  {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED)
  {
    Serial.println("\n[WIFI] Connected!");
    Serial.print("[WIFI] IP: ");
    Serial.println(WiFi.localIP());
    currentState = STATE_CONNECTED_WIFI;
    setLEDColor(0, 50, 0);
  }
  else
  {
    Serial.println("\n[WIFI] Connection failed");
    currentState = STATE_INIT;
    setLEDColor(50, 0, 0);
  }
}

// ============================================================
// DATA COLLECTION
// ============================================================

void collectSensorData()
{
  // Read MPU6050 with error handling
  sensors_event_t accelEvent, gyroEvent, tempEvent;
  mpu.getEvent(&accelEvent, &gyroEvent, &tempEvent);

  // Calculate acceleration magnitude (convert to g)
  float accMagnitude = sqrt(
    accelEvent.acceleration.x * accelEvent.acceleration.x +
    accelEvent.acceleration.y * accelEvent.acceleration.y +
    accelEvent.acceleration.z * accelEvent.acceleration.z
  ) / 9.80665;

  // Calculate gyro magnitude
  float gyroMagnitude = sqrt(
    gyroEvent.gyro.x * gyroEvent.gyro.x +
    gyroEvent.gyro.y * gyroEvent.gyro.y +
    gyroEvent.gyro.z * gyroEvent.gyro.z
  );

  // Validate sensor readings - check for NaN or zero
  if (isnan(accMagnitude) || accMagnitude == 0)
  {
    Serial.println("[WARN] Invalid accelerometer reading");
    accMagnitude = 1.0; // Default to 1g
  }

  if (isnan(gyroMagnitude))
  {
    gyroMagnitude = 0;
  }

  // Read Heart Rate Sensor
  uint32_t irValue = particleSensor.getIR();
  float bpm = 0;

  // Simple BPM detection (peaks in IR signal)
  static uint32_t lastPeak = 0;
  static uint32_t peakCount = 0;
  static unsigned long lastBeatTime = 0;

  if (irValue > lastPeak + 100)
  { // Peak detected
    unsigned long currentTime = millis();
    if (currentTime - lastBeatTime > 300)
    { // Minimum 200 BPM limit
      unsigned long rrInterval = currentTime - lastBeatTime;
      bpm = 60000.0 / rrInterval;
      lastBeatTime = currentTime;
      peakCount++;
    }
    lastPeak = irValue;
  }

  // Detect idle time (low acceleration)
  static unsigned long idleStart = 0;
  if (accMagnitude < 1.1 && accMagnitude > 0.9)
  { // Near 1g = stationary
    if (idleStart == 0)
      idleStart = millis();
  }
  else
  {
    idleStart = 0;
  }
  float idleSec = (idleStart > 0) ? (millis() - idleStart) / 1000.0 : 0;

  // Store in buffers
  int idx = sensorData.sampleCount;
  if (idx < SAMPLES_PER_WINDOW)
  {
    sensorData.bpm[idx] = bpm;
    sensorData.heartRaw[idx] = irValue;
    sensorData.accMag[idx] = accMagnitude;
    sensorData.gyroMag[idx] = gyroMagnitude;
    sensorData.idleSec[idx] = idleSec;
    sensorData.sampleCount++;
  }
}

// ============================================================
// FEATURE EXTRACTION
// ============================================================

void computeFeatures()
{
  // 1. BPM - Average
  float bpmSum = 0;
  int bpmCount = 0;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    if (sensorData.bpm[i] > 0)
    {
      bpmSum += sensorData.bpm[i];
      bpmCount++;
    }
  }
  features.bpm = (bpmCount > 0) ? bpmSum / bpmCount : 75.0;

  // 2. Heart Raw - Average
  float heartSum = 0;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    heartSum += sensorData.heartRaw[i];
  }
  features.heartRaw = heartSum / sensorData.sampleCount;

  // 3. Acc Mag - Average
  float accSum = 0;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    accSum += sensorData.accMag[i];
  }
  features.accMag = accSum / sensorData.sampleCount;

  // 4. Idle Sec - Max
  float maxIdle = 0;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    if (sensorData.idleSec[i] > maxIdle)
      maxIdle = sensorData.idleSec[i];
  }
  features.idleSec = maxIdle;

  // 5. SDNN - Standard deviation of NN intervals (simplified)
  float mean = features.bpm;
  float variance = 0;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    if (sensorData.bpm[i] > 0)
    {
      variance += (sensorData.bpm[i] - mean) * (sensorData.bpm[i] - mean);
    }
  }
  features.sdnn = sqrt(variance / sensorData.sampleCount) * 1000; // Convert to ms

  // 6. RMSSD - Root mean square of successive differences
  float rmssdSum = 0;
  int rmssdCount = 0;
  float lastBpm = -1;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    if (sensorData.bpm[i] > 0)
    {
      if (lastBpm > 0)
      {
        float diff = sensorData.bpm[i] - lastBpm;
        rmssdSum += diff * diff;
        rmssdCount++;
      }
      lastBpm = sensorData.bpm[i];
    }
  }
  features.rmssd = (rmssdCount > 0) ? sqrt(rmssdSum / rmssdCount) * 100 : 25.0;

  // 7. pNN50 - Percentage of successive RR intervals > 50ms
  int nn50 = 0;
  int totalNN = 0;
  lastBpm = -1;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    if (sensorData.bpm[i] > 0)
    {
      if (lastBpm > 0)
      {
        float rrDiff = abs(60000.0 / sensorData.bpm[i] - 60000.0 / lastBpm);
        if (rrDiff > 50)
          nn50++;
        totalNN++;
      }
      lastBpm = sensorData.bpm[i];
    }
  }
  features.pnn50 = (totalNN > 0) ? (nn50 * 100.0 / totalNN) : 10.0;

  // 8. LF/HF Ratio (simplified spectral analysis)
  features.lfHfRatio = 1.5 + (features.rmssd / 100.0); // Approximation

  // 9. Gyro Mag - Average
  float gyroSum = 0;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    gyroSum += sensorData.gyroMag[i];
  }
  features.gyroMag = gyroSum / sensorData.sampleCount;

  // 10. Jerk - Rate of change of acceleration
  float jerkSum = 0;
  for (int i = 1; i < sensorData.sampleCount; i++)
  {
    jerkSum += abs(sensorData.accMag[i] - sensorData.accMag[i - 1]) * SAMPLE_RATE_HZ;
  }
  features.jerk = jerkSum / (sensorData.sampleCount - 1);

  // 11. Spectral Entropy (simplified)
  features.spectralEntropy = 0.5 + (features.jerk / 10.0);
  if (features.spectralEntropy > 1.0)
    features.spectralEntropy = 1.0;

  // 12. Dominant Frequency (simplified)
  features.domFreq = 0.5 + (features.bpm / 120.0);

  // 13. AccMag Std - Standard deviation
  mean = features.accMag;
  variance = 0;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    variance += (sensorData.accMag[i] - mean) * (sensorData.accMag[i] - mean);
  }
  features.accMagStd = sqrt(variance / sensorData.sampleCount);

  // 14. HR-Accel Correlation (simplified)
  features.hrAccelCorr = 0.2 + (features.jerk / 20.0);
  if (features.hrAccelCorr > 1.0)
    features.hrAccelCorr = 1.0;

  // 15. Arousal Index
  features.arousalIndex = (features.bpm / 200.0) + (features.gyroMag / 100.0);
  if (features.arousalIndex > 1.0)
    features.arousalIndex = 1.0;

  // 16. PPG SQI - Signal Quality Index
  float ppgVariance = 0;
  mean = features.heartRaw;
  for (int i = 0; i < sensorData.sampleCount; i++)
  {
    ppgVariance += (sensorData.heartRaw[i] - mean) * (sensorData.heartRaw[i] - mean);
  }
  ppgVariance /= sensorData.sampleCount;
  features.ppgSqi = 1.0 / (1.0 + ppgVariance / 10000.0);

  // Debug output
  Serial.println("\n[FEATURES] Computed:");
  Serial.printf("  BPM: %.1f\n", features.bpm);
  Serial.printf("  HR Raw: %.0f\n", features.heartRaw);
  Serial.printf("  Acc Mag: %.3f\n", features.accMag);
  Serial.printf("  SDNN: %.1f ms\n", features.sdnn);
  Serial.printf("  RMSSD: %.1f ms\n", features.rmssd);
}

// ============================================================
// BACKEND COMMUNICATION
// ============================================================

bool sendToBackend()
{
  if (WiFi.status() != WL_CONNECTED)
  {
    Serial.println("[ERROR] WiFi not connected");
    return false;
  }

  // Build JSON payload
  StaticJsonDocument<512> doc;
  doc["BPM"] = features.bpm;
  doc["Heart_Raw"] = features.heartRaw;
  doc["Acc_Mag_g"] = features.accMag;
  doc["Idle_Sec"] = features.idleSec;
  doc["SDNN_ms"] = features.sdnn;
  doc["RMSSD_ms"] = features.rmssd;
  doc["pNN50"] = features.pnn50;
  doc["LF_HF_Ratio"] = features.lfHfRatio;
  doc["Gyro_Mag_deg_s"] = features.gyroMag;
  doc["Jerk_g_s"] = features.jerk;
  doc["Spectral_Entropy"] = features.spectralEntropy;
  doc["Dom_Freq_Hz"] = features.domFreq;
  doc["AccMag_Std"] = features.accMagStd;
  doc["HR_Accel_Corr"] = features.hrAccelCorr;
  doc["Arousal_Index"] = features.arousalIndex;
  doc["PPG_SQI"] = features.ppgSqi;

  String jsonPayload;
  serializeJson(doc, jsonPayload);

  // Send HTTP POST
  HTTPClient http;
  http.begin(getBackendUrl());
  http.addHeader("Content-Type", "application/json");

  int httpCode = http.POST(jsonPayload);

  if (httpCode > 0)
  {
    String response = http.getString();
    http.end();

    // Parse response
    StaticJsonDocument<1024> responseDoc;
    DeserializationError error = deserializeJson(responseDoc, response);

    if (!error)
    {
      const char *prediction = responseDoc["prediction"];
      float confidence = responseDoc["confidence"];
      const char *recommendation = responseDoc["recommendation"];

      Serial.printf("\n[PREDICTION] %s (%.1f%%)\n", prediction, confidence * 100);
      Serial.printf("[RECOMMENDATION] %s\n", recommendation);

      // Trigger feedback
      feedbackForState(prediction);

      return true;
    }
    else
    {
      Serial.printf("[ERROR] JSON parse: %s\n", error.c_str());
      return false;
    }
  }
  else
  {
    Serial.printf("[ERROR] HTTP: %d\n", httpCode);
    http.end();
    return false;
  }
}

// ============================================================
// FEEDBACK SYSTEM
// ============================================================

void setLEDColor(uint8_t r, uint8_t g, uint8_t b)
{
  ledcWrite(LED_RED, r);
  ledcWrite(LED_GREEN, g);
  ledcWrite(LED_BLUE, b);
}

void vibrate(int duration_ms)
{
  digitalWrite(VIBRATION_PIN, HIGH);
  delay(duration_ms);
  digitalWrite(VIBRATION_PIN, LOW);
}

void feedbackForState(const String &state)
{
  if (state == "RELAXED")
  {
    // Green pulsing
    for (int i = 0; i < 3; i++)
    {
      setLEDColor(0, 100, 0);
      delay(200);
      setLEDColor(0, 30, 0);
      delay(200);
    }
    vibrate(100);
  }
  else if (state == "STRESSED")
  {
    // Red fast blink + vibration
    for (int i = 0; i < 5; i++)
    {
      setLEDColor(100, 0, 0);
      delay(150);
      setLEDColor(0, 0, 0);
      delay(150);
    }
    vibrate(300);
    delay(200);
    vibrate(300);
  }
  else if (state == "PROCRASTINATED")
  {
    // Orange slow pulse
    for (int i = 0; i < 3; i++)
    {
      setLEDColor(100, 50, 0);
      delay(400);
      setLEDColor(30, 15, 0);
      delay(400);
    }
    vibrate(200);
  }
  else
  {
    // Unknown state - blue
    setLEDColor(0, 0, 100);
  }
}
