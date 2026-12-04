from flask import Flask, jsonify, render_template
import threading
import time

from deskalign_webcam import WebcamPostureDetector
from fsr_adapter import read_fsr_status, start_fsr_reader, stop_fsr_reader
from fusion import fuse_status

app = Flask(__name__)
_detector_lock = threading.Lock()
detector = None
alerts = []
last_status = None


def get_detector():
    """Create the webcam worker once, initially OFF; browser controls activation."""
    global detector
    with _detector_lock:
        if detector is None:
            detector = WebcamPostureDetector(
                camera_index=0,
                show_window=False,
                calibration_seconds=3.0,
                persistence_seconds=2.0,
            )
            detector.set_enabled(False)
            detector.start()
        return detector


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/status")
def status():
    global last_status

    webcam_enabled = bool(detector is not None and detector._enabled)
    webcam = detector.get_result() if detector else {
        "status": "DISABLED",
        "reason": "Webcam is OFF",
        "confidence": 0.0,
        "timestamp": None,
    }
    if not webcam_enabled:
        webcam = dict(webcam)
        webcam["timestamp"] = None

    fsr = read_fsr_status()
    combined = fuse_status(webcam, fsr)

    if combined["status"] == "INCORRECT" and last_status != "INCORRECT":
        alerts.insert(0, {
            "time": time.strftime("%H:%M:%S"),
            "reason": combined["reason"],
        })
        del alerts[10:]
    last_status = combined["status"]

    return jsonify({
        "webcam": webcam,
        "fsr": fsr,
        "combined": combined,
        "alerts": alerts,
        "controls": {
            "webcam_enabled": webcam_enabled,
            "fsr_enabled": bool(fsr.get("enabled", False)),
        },
    })


@app.post("/api/webcam/start")
def webcam_start():
    get_detector().set_enabled(True)
    return jsonify(ok=True, message="Webcam enabled. Sit upright for calibration.")


@app.post("/api/webcam/stop")
def webcam_stop():
    if detector is not None:
        detector.set_enabled(False)
    return jsonify(ok=True, message="Webcam detection disabled.")


@app.post("/api/webcam/calibrate")
def webcam_calibrate():
    get_detector().recalibrate()
    return jsonify(ok=True, message="Webcam calibration restarted.")


@app.post("/api/fsr/start")
def fsr_start():
    start_fsr_reader()
    return jsonify(ok=True, message="FSR sensor enabled; connecting to ESP32.")


@app.post("/api/fsr/stop")
def fsr_stop():
    stop_fsr_reader()
    return jsonify(ok=True, message="FSR sensor disabled.")


if __name__ == "__main__":
    print("DeskAlign multimodal dashboard: http://127.0.0.1:5000")
    try:
        app.run(
            host="127.0.0.1",
            port=5000,
            debug=False,
            threaded=True,
            use_reloader=False,
        )
    finally:
        stop_fsr_reader()
        if detector is not None:
            detector.stop()
