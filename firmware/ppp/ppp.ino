#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

// ================= CONFIG =================
#define WIFI_SSID "Shivani"
#define WIFI_PASSWORD "Shivani123"
 
#define SAMPLE_RATE_HZ 100

// Pins (UNCHANGED)
#define VIBRATION_PIN 13
#define LED_RED 14
#define LED_GREEN 27
#define LED_BLUE 26

#define I2C_SDA 15
#define I2C_SCL 2

#define HR_SENSOR_PIN 4

// ================= OBJECTS =================
Adafruit_MPU6050 mpu;
bool mpuReady = false;

// ================= FUNCTIONS =================
void initLEDs();
void initSensors();
void initWiFi();
void setLEDColor(uint8_t r, uint8_t g, uint8_t b);
void collectSensorData();

// ================= SETUP =================
void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("STARTING CODE...");

  initLEDs();
  setLEDColor(0, 0, 50);

  initSensors();
  initWiFi();

  setLEDColor(0, 50, 0);
  Serial.println("[SYSTEM] Ready");
}

// ================= LOOP =================
void loop() {
  collectSensorData();
  delay(1000 / SAMPLE_RATE_HZ);
}

// ================= LED =================
void initLEDs() {
  ledcAttach(LED_RED, 5000, 8);
  ledcAttach(LED_GREEN, 5000, 8);
  ledcAttach(LED_BLUE, 5000, 8);

  pinMode(VIBRATION_PIN, OUTPUT);
  digitalWrite(VIBRATION_PIN, LOW);

  Serial.println("[INIT] LEDs initialized");
}

void setLEDColor(uint8_t r, uint8_t g, uint8_t b) {
  ledcWrite(LED_RED, r);
  ledcWrite(LED_GREEN, g);
  ledcWrite(LED_BLUE, b);
}

// ================= SENSORS =================
void initSensors() {
  Wire.begin();
  delay(100);
  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(100000);

  pinMode(I2C_SDA, INPUT_PULLUP);
  pinMode(I2C_SCL, INPUT_PULLUP);

  Serial.println("[INIT] Initializing MPU6050...");

  for (int i = 0; i < 5; i++) {
    if (mpu.begin()) {
      mpuReady = true;
      break;
    }
    Serial.println("[RETRY] MPU6050...");
    delay(500);
  }

  if (mpuReady) {
    Serial.println("[INIT] MPU6050 OK");
  } else {
    Serial.println("[ERROR] MPU6050 NOT FOUND");
  }

  pinMode(HR_SENSOR_PIN, INPUT);
  Serial.println("[INIT] HW-827 Pulse Sensor Ready");
}

// ================= WIFI =================
void initWiFi() {
  Serial.print("[WIFI] Connecting...");

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 20) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[WIFI] Connected");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\n[WIFI] FAILED");
  }
}

// ================= DATA =================
void collectSensorData() {
  sensors_event_t a, g, t;

  if (mpuReady) {
    mpu.getEvent(&a, &g, &t);

    float accMag = sqrt(
      a.acceleration.x * a.acceleration.x +
      a.acceleration.y * a.acceleration.y +
      a.acceleration.z * a.acceleration.z
    ) / 9.8;

    float gyroMag = sqrt(
      g.gyro.x * g.gyro.x +
      g.gyro.y * g.gyro.y +
      g.gyro.z * g.gyro.z
    );

    Serial.print("ACC: ");
    Serial.print(accMag, 2);
    Serial.print(" | GYRO: ");
    Serial.print(gyroMag, 2);
  } else {
    Serial.print("ACC: N/A | GYRO: N/A");
  }

  // HW-827 analog read
  int pulse = analogRead(HR_SENSOR_PIN);

  Serial.print(" | PULSE: ");
  Serial.println(pulse);
}