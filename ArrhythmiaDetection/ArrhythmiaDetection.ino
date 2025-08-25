#include <Wire.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "MAX30105.h"
#include "heartRate.h"
#include <WiFi.h>

// ----------------- WiFi Setup ---------------------
const char* ssid = "5050";
const char* password = "1234554321";

// ----------------- MAX30102 (Pulse Sensor) --------
#define NUM_SAMPLES 100
uint32_t irBuffer[NUM_SAMPLES];
uint32_t redBuffer[NUM_SAMPLES];
int spo2 = 0;
int heartRate = 0;
bool validSPO2 = false;
bool validHeartRate = false;
MAX30105 particleSensor;

// ----------------- DS18B20 Temp Sensor -------------
#define ONE_WIRE_BUS 18
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);

// ----------------- ECG Setup -----------------------
#define ECG_PIN 34
int ecgValue = 0;

// ----------------- Setup ---------------------------
void setup() {
  Serial.begin(115200);
  Wire.begin();

  // WiFi Connection
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.println("Connecting to WiFi...");
  }
  Serial.println("WiFi connected.");

  // Initialize MAX30102
  if (!particleSensor.begin(Wire, I2C_SPEED_STANDARD)) {
    Serial.println("MAX30102 not found. Please check wiring.");
    while (1);
  }
  particleSensor.setup(); // Default settings
  particleSensor.setPulseAmplitudeRed(0x0A);
  particleSensor.setPulseAmplitudeGreen(0); // Turn off green LED

  // Initialize temperature sensor
  sensors.begin();
}

// ----------------- Main Loop -----------------------
void loop() {
  // Read ECG
  ecgValue = analogRead(ECG_PIN);
  Serial.print("ECG: ");
  Serial.println(ecgValue);

  // Read Temperature
  sensors.requestTemperatures();
  float tempC = sensors.getTempCByIndex(0);
  float tempF = tempC * 9.0 / 5.0 + 32.0;

  // Read SpO2 & Heart Rate
  for (byte i = 0; i < NUM_SAMPLES; i++) {
    while (!particleSensor.available());
    redBuffer[i] = particleSensor.getRed();
    irBuffer[i] = particleSensor.getIR();
    particleSensor.nextSample();
  }

  maxim_heart_rate_and_oxygen_saturation(irBuffer, NUM_SAMPLES, redBuffer, &spo2, &validSPO2, &heartRate, &validHeartRate);

  // Print SpO2 and Heart Rate
  if (validHeartRate) {
    Serial.print("Heart Rate: ");
    Serial.print(heartRate);
    Serial.println(" bpm");
  } else {
    Serial.println("Heart rate not valid");
  }

  if (validSPO2) {
    Serial.print("SpO2: ");
    Serial.print(spo2);
    Serial.println(" %");
  } else {
    Serial.println("SpO2 not valid");
  }

  Serial.print("Temperature: ");
  Serial.print(tempF);
  Serial.println(" F");

  delay(1000);
}
