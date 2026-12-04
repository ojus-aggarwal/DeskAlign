
import serial
import numpy as np
import pandas as pd
import joblib
import time

# =====================================
# 1. LOAD TRAINED MODEL
# =====================================

saved = joblib.load("deskalign_fsr_model.pkl")

model = saved["model"]
features = saved["features"]

labels = {
    0: "GOOD POSTURE",
    1: "SLOUCHING",
    2: "EMPTY CHAIR"
}

# =====================================
# 2. BLUETOOTH SETTINGS
# =====================================

PORT = "COM7"
BAUD_RATE = 115200

print("Connecting to ESP32...")

try:
    esp32 = serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=2
    )

    time.sleep(2)

    print("ESP32 connected!")
    print("Starting live posture detection...\n")

    # =================================
    # 3. LIVE PREDICTION
    # =================================

    while True:

        line = esp32.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        values = line.split(",")

        if len(values) != 4:
            continue

        try:
            fsr = np.array(
                [float(x) for x in values]
            )

            if not np.all(np.isfinite(fsr)):
                continue

            # Calculate total pressure
            total = np.sum(fsr)

            # Calculate ratios
            if total > 0:
                ratios = fsr / total
            else:
                ratios = np.zeros(4)

            # Prepare model input
            input_data = pd.DataFrame(
                [ratios],
                columns=features
            )

            # Predict posture
            prediction = int(
                model.predict(input_data)[0]
            )

            confidence = np.max(
                model.predict_proba(input_data)
            ) * 100

            print("--------------------------------")

            print(
                f"FSR readings: {fsr.tolist()}"
            )

            print(
                f"Ratios: {np.round(ratios, 3)}"
            )

            print(
                "POSTURE:",
                labels[prediction]
            )

            print(
                f"Confidence: {confidence:.2f}%"
            )

        except (ValueError, TypeError):
            continue

except KeyboardInterrupt:
    print("\nPosture detection stopped.")

except serial.SerialException as e:
    print("Bluetooth error:", e)

finally:
    if "esp32" in locals() and esp32.is_open:
        esp32.close()

    print("Bluetooth disconnected.")
