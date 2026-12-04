"""
Example showing how the webcam module exposes a result to your FSR Python code.

Replace read_fsr_status() with your existing ESP32/Bluetooth sensor-reading function.
This file deliberately does not invent your serial/Bluetooth protocol.
"""

import time
from deskalign_webcam import WebcamPostureDetector


def read_fsr_status():
    """
    Replace with your current sensor pipeline.
    Return e.g. "CORRECT", "INCORRECT", or "UNKNOWN".
    """
    return "UNKNOWN"


def fuse_status(webcam_status, fsr_status):
    """Simple baseline fusion policy. Tune this with your project requirements."""
    valid = {"CORRECT", "INCORRECT"}
    available = [s for s in (webcam_status, fsr_status) if s in valid]

    if not available:
        return "UNKNOWN"
    # Conservative initial policy: either reliable modality flags incorrect posture.
    if "INCORRECT" in available:
        return "INCORRECT"
    return "CORRECT"


def main():
    webcam = WebcamPostureDetector(show_window=True)
    webcam.start()
    try:
        while True:
            webcam_status = webcam.get_status()
            fsr_status = read_fsr_status()
            combined = fuse_status(webcam_status, fsr_status)
            print({
                "webcam": webcam_status,
                "fsr": fsr_status,
                "combined": combined,
            })
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        webcam.stop()


if __name__ == "__main__":
    main()
