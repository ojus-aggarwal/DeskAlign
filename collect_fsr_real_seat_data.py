"""
DeskAlign: collect real FSR readings from the four-corner chair setup.

Sensor order:
S1 = right-back
S2 = left-back
S3 = right-front
S4 = left-front

Close the DeskAlign dashboard before running this script because it uses COM7.
Run one posture at a time. The script saves every valid serial reading with
the label you enter. Do not move the sensors between collection sessions.
"""
import csv
import os
import time
from datetime import datetime
import serial

PORT = os.getenv("DESKALIGN_FSR_PORT", "COM7")
BAUD = int(os.getenv("DESKALIGN_FSR_BAUD", "115200"))
OUTPUT = "fsr_real_seat_dataset.csv"

LABELS = {
    "1": "CORRECT",
    "2": "FORWARD_SLOUCH",
    "3": "BACKWARD_SLOUCH",
    "4": "LEAN_LEFT",
    "5": "LEAN_RIGHT",
    "6": "EMPTY",
}

def parse_line(raw):
    try:
        parts = raw.decode("utf-8", errors="ignore").strip().split(",")
        if len(parts) != 4:
            return None
        vals = [int(float(x.strip())) for x in parts]
        if any(v < 0 or v > 4095 for v in vals):
            return None
        return vals
    except (ValueError, TypeError):
        return None

def main():
    print("\nDeskAlign real-seat FSR data collector")
    print(f"Port: {PORT} | Baud: {BAUD}")
    print("Sensor order: S1 right-back, S2 left-back, S3 right-front, S4 left-front")
    print(f"Output file: {OUTPUT}")
    print("\nIMPORTANT:")
    print("- Close dashboard_app.py and Arduino Serial Monitor first.")
    print("- Keep the sensor board and sensor positions fixed.")
    print("- Collect only when the person is settled in the labelled posture.")
    print("- Do not collect while changing posture.")
    print("- Use the same chair, cardboard/base and sensor placement throughout.\n")

    new_file = not os.path.exists(OUTPUT)
    try:
        with serial.Serial(PORT, BAUD, timeout=1) as ser, open(
            OUTPUT, "a", newline="", encoding="utf-8"
        ) as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow([
                    "timestamp", "session_id", "label",
                    "sensor1_right_back", "sensor2_left_back",
                    "sensor3_right_front", "sensor4_left_front",
                    "total", "ratio1", "ratio2", "ratio3", "ratio4"
                ])
            time.sleep(2)
            ser.reset_input_buffer()
            session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            print("Bluetooth connected.")

            while True:
                print("\nChoose posture:")
                for key, label in LABELS.items():
                    print(f"  {key}. {label}")
                print("  Q. Finish and close")
                choice = input("Selection: ").strip().upper()

                if choice == "Q":
                    break
                if choice not in LABELS:
                    print("Invalid selection.")
                    continue

                label = LABELS[choice]
                seconds_text = input(
                    "Collection duration in seconds [30]: "
                ).strip()
                seconds = int(seconds_text) if seconds_text else 30
                if seconds < 5:
                    print("Please use at least 5 seconds.")
                    continue

                input(
                    f"\nAssume {label} posture, settle comfortably, "
                    "then press ENTER to start..."
                )
                ser.reset_input_buffer()
                start = time.time()
                count = 0
                print(f"Recording {label} for {seconds} seconds...")
                while time.time() - start < seconds:
                    values = parse_line(ser.readline())
                    if values is None:
                        continue
                    total = sum(values)
                    ratios = [v / total for v in values] if total else [0.0] * 4
                    writer.writerow([
                        datetime.now().isoformat(timespec="milliseconds"),
                        session_id, label, *values, total, *[round(x, 6) for x in ratios]
                    ])
                    count += 1
                f.flush()
                print(f"Saved {count} samples for {label}.")

            print(f"\nFinished. Data saved to: {os.path.abspath(OUTPUT)}")
    except serial.SerialException as exc:
        print(f"\nBluetooth/serial error: {exc}")
        print("Check COM7 and ensure the dashboard and Serial Monitor are closed.")
    except KeyboardInterrupt:
        print("\nStopped by user. Any previously written rows have been saved.")

if __name__ == "__main__":
    main()
