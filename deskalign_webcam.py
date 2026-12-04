"""
DeskAlign frontal-webcam posture module.

Dataset-free baseline:
- MediaPipe Pose estimates shoulders.
- MediaPipe Face Mesh estimates eye line and nose position.
- A short calibration establishes the user's neutral frontal posture.
- Rules detect changes relative to that baseline; this is not a trained classifier.

Public interface:
    detector = WebcamPostureDetector()
    detector.start()
    detector.get_status()   # "CORRECT", "INCORRECT", "UNKNOWN", "DISABLED"
    detector.stop()
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class PostureResult:
    status: str = "UNKNOWN"
    reason: str = "Waiting for camera"
    confidence: float = 0.0
    timestamp: float = 0.0


def _angle_of_line(p1, p2) -> float:
    """Angle in radians, normalized to [-pi/2, pi/2]."""
    angle = math.atan2(float(p2[1] - p1[1]), float(p2[0] - p1[0]))
    while angle > math.pi / 2:
        angle -= math.pi
    while angle < -math.pi / 2:
        angle += math.pi
    return angle


class WebcamPostureDetector:
    """
    Runs webcam posture checks in a background thread.

    Controls in the OpenCV window:
      T = toggle webcam detection
      C = recalibrate (sit in your normal upright position)
      Q = stop the webcam worker

    For integration, call get_status() from your FSR program.
    """

    def __init__(
        self,
        camera_index: int = 0,
        show_window: bool = True,
        calibration_seconds: float = 3.0,
        persistence_seconds: float = 2.0,
        min_visibility: float = 0.55,
    ):
        self.camera_index = camera_index
        self.show_window = show_window
        self.calibration_seconds = calibration_seconds
        self.persistence_seconds = persistence_seconds
        self.min_visibility = min_visibility

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._enabled = True
        self._result = PostureResult()
        self._baseline = None
        self._bad_since = None
        self._last_reason = "Calibrating"
        self._calibration_samples = []
        self._calibration_started = None
        self._recent_flags = deque(maxlen=7)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4)
        with self._lock:
            self._result = PostureResult("DISABLED", "Webcam stopped", 0.0, time.time())

    def get_status(self) -> str:
        with self._lock:
            return self._result.status

    def get_result(self) -> dict:
        with self._lock:
            r = self._result
            return {
                "status": r.status,
                "reason": r.reason,
                "confidence": r.confidence,
                "timestamp": r.timestamp,
            }

    def set_enabled(self, enabled: bool):
        self._enabled = bool(enabled)
        if enabled:
            self._baseline = None
            self._calibration_samples = []
            self._calibration_started = None
            self._bad_since = None
            self._recent_flags.clear()
            self._publish("UNKNOWN", "Recalibrating after webcam enabled", 0.0)
        else:
            self._bad_since = None
            self._publish("DISABLED", "Webcam detection disabled", 0.0)

    def recalibrate(self):
        self._baseline = None
        self._calibration_samples = []
        self._calibration_started = None
        self._bad_since = None
        self._recent_flags.clear()
        self._publish("UNKNOWN", "Recalibration requested", 0.0)

    def _publish(self, status, reason, confidence=0.0):
        with self._lock:
            self._result = PostureResult(status, reason, float(confidence), time.time())

    def _extract_features(self, pose_landmarks, face_landmarks, width, height):
        pose_lms = pose_landmarks.landmark
        left_shoulder = pose_lms[11]
        right_shoulder = pose_lms[12]
        if min(left_shoulder.visibility, right_shoulder.visibility) < self.min_visibility:
            return None

        # Coordinates are normalized to image width/height. Use pixel coordinates
        # so the eye/shoulder geometry is not distorted by the image aspect ratio.
        def px_pose(lm):
            return (lm.x * width, lm.y * height)

        ls = px_pose(left_shoulder)
        rs = px_pose(right_shoulder)
        shoulder_center = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
        shoulder_angle = _angle_of_line(ls, rs)
        shoulder_width = math.dist(ls, rs)
        if shoulder_width < 10:
            return None

        face = face_landmarks.landmark
        # MediaPipe Face Mesh: outer eye corners and nose tip.
        # These indices are standard Face Mesh landmarks.
        left_eye = (face[33].x * width, face[33].y * height)
        right_eye = (face[263].x * width, face[263].y * height)
        nose = (face[1].x * width, face[1].y * height)
        eye_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
        eye_width = math.dist(left_eye, right_eye)
        if eye_width < 8:
            return None

        eye_angle = _angle_of_line(left_eye, right_eye)
        # Head position relative to shoulder center, scaled to body/face size.
        head_x = (eye_center[0] - shoulder_center[0]) / shoulder_width
        # Positive means nose is lower than the eye line. Relative delta to baseline
        # is more useful than a universal threshold because camera placement varies.
        nose_drop = (nose[1] - eye_center[1]) / eye_width
        # Head center vs shoulder center vertically, normalized by shoulder width.
        head_y = (eye_center[1] - shoulder_center[1]) / shoulder_width

        return np.array([shoulder_angle, eye_angle, head_x, nose_drop, head_y], dtype=np.float32)

    def _evaluate(self, features):
        if self._baseline is None:
            now = time.monotonic()
            if self._calibration_started is None:
                self._calibration_started = now
                self._calibration_samples = []
            self._calibration_samples.append(features)
            elapsed = now - self._calibration_started
            if elapsed >= self.calibration_seconds and len(self._calibration_samples) >= 10:
                self._baseline = np.median(np.stack(self._calibration_samples), axis=0)
                self._publish("CORRECT", "Calibration complete", 1.0)
            else:
                self._publish("UNKNOWN", f"Calibrating: sit naturally upright ({elapsed:.1f}/{self.calibration_seconds:.0f}s)", 0.0)
            return

        delta = features - self._baseline
        # Thresholds are starting defaults and should be tuned after real webcam tests.
        shoulder_tilt_deg = abs(math.degrees(float(delta[0])))
        head_tilt_deg = abs(math.degrees(float(delta[1])))
        horizontal_head_shift = abs(float(delta[2]))
        head_drop_change = float(delta[3] - 0.0)  # diagnostic only; see baseline below
        vertical_head_shift = abs(float(delta[4]))

        # Compare all measurements to baseline. Use absolute changes so either direction
        # is detected. Nose-drop and head/shoulder vertical geometry can change with tilt.
        bad_reasons = []
        if shoulder_tilt_deg > 9:
            bad_reasons.append("shoulders tilted")
        if head_tilt_deg > 12:
            bad_reasons.append("head tilted")
        if horizontal_head_shift > 0.16:
            bad_reasons.append("head shifted sideways")
        if vertical_head_shift > 0.16:
            bad_reasons.append("head position changed")
        # Eye-to-nose proportion is mostly anatomical and should not be treated as
        # a primary slouch detector; retain for diagnostics, not classification.

        is_bad = bool(bad_reasons)
        self._recent_flags.append(is_bad)
        # Majority vote over recent frames reduces flicker.
        stable_bad = len(self._recent_flags) >= 5 and sum(self._recent_flags) >= 4

        if stable_bad:
            if self._bad_since is None:
                self._bad_since = time.monotonic()
            duration = time.monotonic() - self._bad_since
            reason = ", ".join(bad_reasons) or "posture deviation"
            if duration >= self.persistence_seconds:
                self._publish("INCORRECT", reason, min(1.0, 0.6 + duration / 10))
            else:
                self._publish("UNKNOWN", f"Possible {reason}; confirming...", 0.4)
        else:
            self._bad_since = None
            self._publish("CORRECT", "No configured deviation detected", 0.8)

    def _run(self):
        mp_pose = mp.solutions.pose
        mp_face = mp.solutions.face_mesh
        cap = None
        try:
            cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                self._publish("UNKNOWN", "Could not open webcam", 0.0)
                return

            with mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ) as pose, mp_face.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ) as face_mesh:
                while not self._stop_event.is_set():
                    if not self._enabled:
                        # Release the physical camera while webcam detection is disabled.
                        if cap is not None:
                            cap.release()
                            cap = None
                        if self.show_window:
                            canvas = np.zeros((360, 640, 3), dtype=np.uint8)
                            cv2.putText(canvas, "WEBCAM DETECTION OFF", (30, 150),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
                            cv2.putText(canvas, "T=on/off  Q=quit", (30, 200),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
                            cv2.imshow("DeskAlign Webcam", canvas)
                            key = cv2.waitKey(100) & 0xFF
                            if key == ord("q"):
                                self._stop_event.set()
                            elif key == ord("t"):
                                self.set_enabled(True)
                        else:
                            time.sleep(0.1)
                        continue

                    # Reopen the camera only when the user enables detection.
                    if cap is None:
                        cap = cv2.VideoCapture(self.camera_index)
                        if not cap.isOpened():
                            cap.release()
                            cap = None
                            self._publish("UNKNOWN", "Could not reopen webcam", 0.0)
                            time.sleep(0.5)
                            continue

                    ok, frame = cap.read()
                    if not ok:
                        self._publish("UNKNOWN", "Webcam frame unavailable", 0.0)
                        time.sleep(0.1)
                        continue

                    frame = cv2.flip(frame, 1)
                    height, width = frame.shape[:2]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pose_result = pose.process(rgb)
                    face_result = face_mesh.process(rgb)

                    features = None
                    if pose_result.pose_landmarks and face_result.multi_face_landmarks:
                        features = self._extract_features(
                            pose_result.pose_landmarks,
                            face_result.multi_face_landmarks[0],
                            width, height,
                        )

                    if features is None:
                        self._recent_flags.clear()
                        self._bad_since = None
                        self._publish("UNKNOWN", "Face or shoulders not reliably visible", 0.0)
                    else:
                        self._evaluate(features)

                    if self.show_window:
                        if pose_result.pose_landmarks:
                            mp.solutions.drawing_utils.draw_landmarks(
                                frame, pose_result.pose_landmarks, mp_pose.POSE_CONNECTIONS
                            )
                        result = self.get_result()
                        color = {
                            "CORRECT": (0, 190, 0),
                            "INCORRECT": (0, 0, 255),
                            "UNKNOWN": (0, 190, 255),
                            "DISABLED": (130, 130, 130),
                        }.get(result["status"], (255, 255, 255))
                        cv2.putText(frame, f'{result["status"]}: {result["reason"][:48]}',
                                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                        cv2.putText(frame, "T=on/off | C=calibrate | Q=quit",
                                    (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                        cv2.imshow("DeskAlign Webcam", frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            self._stop_event.set()
                        elif key == ord("t"):
                            self.set_enabled(not self._enabled)
                        elif key == ord("c"):
                            self.recalibrate()
        except Exception as exc:
            self._publish("UNKNOWN", f"Webcam error: {exc}", 0.0)
        finally:
            if cap is not None:
                cap.release()
            if self.show_window:
                cv2.destroyAllWindows()
