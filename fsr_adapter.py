"""DeskAlign Bluetooth FSR reader with standardized labels and temporal confirmation."""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path

try:
    import serial
except ImportError:
    serial = None

try:
    import joblib
    import pandas as pd
except ImportError:
    joblib = None
    pd = None

PORT = os.getenv("DESKALIGN_FSR_PORT", "COM7")
BAUD = int(os.getenv("DESKALIGN_FSR_BAUD", "115200"))
MODEL_PATH = Path(os.getenv(
    "DESKALIGN_FSR_MODEL",
    str(Path(__file__).resolve().parent / "deskalign_fsr_model_real_seat.pkl")
))
EMPTY_THRESHOLD = int(os.getenv("DESKALIGN_FSR_EMPTY_THRESHOLD", "20"))
RECONNECT_DELAY = 2.0
DATA_TIMEOUT = 5.0

# Shared posture vocabulary used by both modalities.
LABELS = {0: "CORRECT", 1: "INCORRECT", 2: "EMPTY"}
DISPLAY_LABELS = {0: "CORRECT", 1: "INCORRECT", 2: "EMPTY"}

INCORRECT_CONFIRM_SECONDS = 2.0
SMOOTHING_WINDOW = 5
SMOOTHING_MAJORITY = 3

_model = None
_features = None
_model_error = None


def _load_model():
    global _model, _features, _model_error
    if joblib is None or pd is None:
        _model_error = "Missing dependencies. Install joblib and pandas."
        return
    try:
        saved = joblib.load(MODEL_PATH)
        if isinstance(saved, dict):
            _model = saved["model"]
            _features = saved.get("features", ["R1", "R2", "R3", "R4"])
        else:
            _model, _features = saved, ["R1", "R2", "R3", "R4"]
        if len(_features) != 11:
            raise ValueError(f"Expected 11 engineered model features, got {len(_features)}")
        _model_error = None
        print(f"[FSR] Model loaded: {MODEL_PATH}")
        print(f"[FSR] Model features: {_features}")
    except Exception as exc:
        _model = _features = None
        _model_error = f"Could not load model '{MODEL_PATH}': {exc}"
        print(f"[FSR] {_model_error}")


_load_model()

_lock = threading.Lock()
_state = {
    "status": "DISABLED",              # Connection state
    "connection_status": "DISABLED",
    "reason": "FSR sensor is OFF",
    "prediction_reason": "FSR sensor is OFF",
    "enabled": False,
    "connected": False,
    "readings": [0, 0, 0, 0],
    "ratios": [0.0, 0.0, 0.0, 0.0],
    "total": 0,
    "posture": "DISABLED",             # Standardized individual prediction
    "posture_label": "DISABLED",
    "raw_posture": "UNKNOWN",
    "confidence": None,
    "prediction_status": "DISABLED",
    "posture_status": "DISABLED",
    "timestamp": None,                 # Timestamp of a confirmed prediction/state
    "received_at": None,               # Timestamp of most recent serial reading
    "confirming_since": None,
}
_thread = None
_stop = threading.Event()
_lifecycle_lock = threading.Lock()
_recent_predictions = deque(maxlen=SMOOTHING_WINDOW)
_incorrect_since = None


def _reset_temporal_state():
    global _incorrect_since
    _recent_predictions.clear()
    _incorrect_since = None


def _publish(**updates):
    with _lock:
        _state.update(updates)


def read_fsr_status():
    with _lock:
        result = dict(_state)
        result["readings"] = list(_state["readings"])
        result["ratios"] = list(_state["ratios"])
        return result


def _parse_fsr_data(line):
    try:
        parts = line.strip().split(",")
        if len(parts) != 4:
            return None
        values = [int(float(part.strip())) for part in parts]
        if any(value < 0 for value in values):
            return None
        return values
    except (ValueError, TypeError, OverflowError):
        return None


def _run_model(values):
    """Predict using raw corner readings plus scale-resistant engineered features."""
    if _model is None or _features is None:
        return "UNKNOWN", None
    try:
        s1, s2, s3, s4 = [float(v) for v in values]
        total = s1 + s2 + s3 + s4
        if total <= EMPTY_THRESHOLD:
            return "EMPTY", None
        denom = total if total > 0 else 1.0
        feature_values = {
            "sensor1_right_back": s1, "sensor2_left_back": s2,
            "sensor3_right_front": s3, "sensor4_left_front": s4,
            "ratio_s1": s1 / denom, "ratio_s2": s2 / denom,
            "ratio_s3": s3 / denom, "ratio_s4": s4 / denom,
            "left_right_diff": ((s1 + s3) - (s2 + s4)) / denom,
            "back_front_diff": ((s1 + s2) - (s3 + s4)) / denom,
            "total_pressure": total,
        }
        row = pd.DataFrame([[feature_values[name] for name in _features]], columns=_features)
        predicted_class = str(_model.predict(row)[0])
        posture = {
            "CORRECT": "CORRECT",
            "FORWARD_SLOUCH": "INCORRECT",
            "BACKWARD_SLOUCH": "INCORRECT",
            "LEAN_LEFT": "INCORRECT",
            "LEAN_RIGHT": "INCORRECT",
            "EMPTY": "EMPTY",
        }.get(predicted_class, "UNKNOWN")
        confidence = None
        if hasattr(_model, "predict_proba"):
            confidence = round(float(max(_model.predict_proba(row)[0])) * 100, 1)
        return posture, confidence
    except Exception as exc:
        print(f"[FSR] Prediction error: {exc}")
        return "UNKNOWN", None


def _temporal_confirm(raw_status, now_mono):
    """Smooth FSR labels and require a 2-second sustained INCORRECT candidate.

    CORRECT is published after a 3-of-5 majority. EMPTY is an explicit chair
    occupancy state and is published immediately. INCORRECT requires a
    3-of-5 majority followed by the shared 2-second confirmation interval.
    """
    global _incorrect_since

    if raw_status == "EMPTY":
        _reset_temporal_state()
        return "EMPTY", "No pressure detected; chair may be empty", None

    if raw_status not in {"CORRECT", "INCORRECT"}:
        _reset_temporal_state()
        return "UNKNOWN", _model_error or "FSR prediction unavailable", None

    _recent_predictions.append(raw_status)
    incorrect_votes = sum(x == "INCORRECT" for x in _recent_predictions)
    correct_votes = sum(x == "CORRECT" for x in _recent_predictions)

    if incorrect_votes >= SMOOTHING_MAJORITY:
        if _incorrect_since is None:
            _incorrect_since = now_mono
        elapsed = now_mono - _incorrect_since
        if elapsed >= INCORRECT_CONFIRM_SECONDS:
            return "INCORRECT", "FSR confirms incorrect posture after 2 seconds", None
        return (
            "UNKNOWN",
            f"Possible incorrect posture; confirming ({elapsed:.1f}/{INCORRECT_CONFIRM_SECONDS:.0f}s)",
            _incorrect_since,
        )

    if correct_votes >= SMOOTHING_MAJORITY:
        _incorrect_since = None
        return "CORRECT", "FSR model predicts correct posture", None

    # Do not keep a candidate timer alive if the recent window no longer
    # supports either class.
    _incorrect_since = None
    return "UNKNOWN", "Stabilizing FSR prediction", None


def _process_readings(values):
    total = sum(values)
    ratios = [round(value / total, 4) for value in values] if total > 0 else [0.0] * 4

    if total <= EMPTY_THRESHOLD:
        raw_posture, confidence = "EMPTY", None
    else:
        raw_posture, confidence = _run_model(values)

    received_at = time.time()
    posture_status, prediction_reason, confirming_since = _temporal_confirm(
        raw_posture, time.monotonic()
    )

    # The fusion timestamp exists only for a valid, confirmed posture class.
    prediction_timestamp = received_at if posture_status in {"CORRECT", "INCORRECT"} else None
    display_posture = posture_status

    _publish(
        status="CONNECTED",
        connection_status="CONNECTED",
        reason="Bluetooth connected",
        prediction_reason=prediction_reason,
        enabled=True,
        connected=True,
        readings=values,
        ratios=ratios,
        total=total,
        posture=display_posture,
        posture_label=display_posture,
        raw_posture=raw_posture,
        confidence=confidence,
        prediction_status=posture_status,
        posture_status=posture_status,
        timestamp=prediction_timestamp,
        received_at=received_at,
        confirming_since=confirming_since,
    )


def _reader():
    if serial is None:
        _publish(
            status="ERROR", connection_status="ERROR",
            reason="pyserial missing; install pyserial",
            prediction_reason="FSR reader unavailable",
            enabled=True, connected=False,
            posture="UNKNOWN", posture_label="UNKNOWN",
            prediction_status="UNKNOWN", posture_status="UNKNOWN",
        )
        return

    while not _stop.is_set():
        connection = None
        try:
            _publish(
                status="CONNECTING", connection_status="CONNECTING",
                reason=f"Connecting to ESP32 on {PORT}",
                prediction_reason="Waiting for FSR readings",
                enabled=True, connected=False,
                posture="UNKNOWN", posture_label="UNKNOWN",
                prediction_status="UNKNOWN", posture_status="UNKNOWN",
                timestamp=None, received_at=None,
            )
            print(f"[FSR] Connecting to ESP32 on {PORT}...")
            connection = serial.Serial(port=PORT, baudrate=BAUD, timeout=1)
            connection.reset_input_buffer()
            _reset_temporal_state()
            print(f"[FSR] Connected on {PORT}")
            last_valid_data = time.time()

            while not _stop.is_set():
                raw_data = connection.readline()
                if not raw_data:
                    if time.time() - last_valid_data > DATA_TIMEOUT:
                        raise TimeoutError("No valid FSR readings received")
                    continue
                line = raw_data.decode("utf-8", errors="ignore").strip()
                values = _parse_fsr_data(line)
                if values is None:
                    continue
                last_valid_data = time.time()
                _process_readings(values)

        except Exception as exc:
            if not _stop.is_set():
                print(f"[FSR] Bluetooth error: {exc}")
                _publish(
                    status="DISCONNECTED", connection_status="DISCONNECTED",
                    reason=f"{PORT}: {exc}",
                    prediction_reason="FSR connection unavailable",
                    enabled=True, connected=False,
                    posture="UNKNOWN", posture_label="UNKNOWN",
                    prediction_status="UNKNOWN", posture_status="UNKNOWN",
                    timestamp=None, received_at=None,
                )
                _reset_temporal_state()
                _stop.wait(RECONNECT_DELAY)
        finally:
            if connection is not None:
                try:
                    connection.close()
                except Exception:
                    pass

    _reset_temporal_state()
    _publish(
        status="DISABLED", connection_status="DISABLED",
        reason="FSR sensor is OFF", prediction_reason="FSR sensor is OFF",
        enabled=False, connected=False,
        posture="DISABLED", posture_label="DISABLED",
        raw_posture="UNKNOWN", confidence=None,
        prediction_status="DISABLED", posture_status="DISABLED",
        timestamp=None, received_at=None, confirming_since=None,
    )


def start_fsr_reader():
    """Turn the FSR reader ON; safe to call repeatedly."""
    global _thread
    with _lifecycle_lock:
        if _thread is not None and _thread.is_alive():
            if _stop.is_set():
                return False
            _publish(enabled=True)
            return True
        _stop.clear()
        _reset_temporal_state()
        _publish(
            status="CONNECTING", connection_status="CONNECTING",
            reason=f"Connecting to ESP32 on {PORT}",
            prediction_reason="Waiting for FSR readings",
            enabled=True, connected=False,
            posture="UNKNOWN", posture_label="UNKNOWN",
            prediction_status="UNKNOWN", posture_status="UNKNOWN",
            timestamp=None, received_at=None,
        )
        _thread = threading.Thread(target=_reader, name="DeskAlign-FSR", daemon=True)
        _thread.start()
    return True


def stop_fsr_reader():
    """Turn FSR OFF and wait for the serial reader to release its COM port."""
    global _thread
    _stop.set()
    thread = _thread
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.5)
    _reset_temporal_state()
    _publish(
        status="DISABLED", connection_status="DISABLED",
        reason="FSR sensor is OFF", prediction_reason="FSR sensor is OFF",
        enabled=False, connected=False,
        posture="DISABLED", posture_label="DISABLED",
        raw_posture="UNKNOWN", confidence=None,
        prediction_status="DISABLED", posture_status="DISABLED",
        timestamp=None, received_at=None, confirming_since=None,
    )
    if thread is not None and not thread.is_alive():
        _thread = None
    return True
