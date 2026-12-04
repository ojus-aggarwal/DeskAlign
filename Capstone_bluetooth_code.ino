#include "BluetoothSerial.h"

BluetoothSerial SerialBT;

const int fsr1 = 34;
const int fsr2 = 35;
const int fsr3 = 32;
const int fsr4 = 33;

void setup() {
  Serial.begin(115200);

  SerialBT.begin("ESP32_FSR");

  Serial.println("Bluetooth Started!");
  SerialBT.println("FSR1,FSR2,FSR3,FSR4");
}

void loop() {
  int v1 = analogRead(fsr1);
  int v2 = analogRead(fsr2);
  int v3 = analogRead(fsr3);
  int v4 = analogRead(fsr4);

  // Send data through Bluetooth
  SerialBT.print(v1);
  SerialBT.print(",");
  SerialBT.print(v2);
  SerialBT.print(",");
  SerialBT.print(v3);
  SerialBT.print(",");
  SerialBT.println(v4);

  // Also send data through USB
  Serial.print(v1);
  Serial.print(",");
  Serial.print(v2);
  Serial.print(",");
  Serial.print(v3);
  Serial.print(",");
  Serial.println(v4);

  delay(100);
}