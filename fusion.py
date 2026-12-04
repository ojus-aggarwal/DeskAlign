"""Timestamp-aware, conservative late fusion for DeskAlign."""
from __future__ import annotations

import time

VALID_POSTURES = {"CORRECT", "INCORRECT"}

# Preferred timing target and hard maximum initial fusion window.
PREFERRED_SYNC_SECONDS = 0.150
MAX_SYNC_SECONDS = 0.300

# Reject old predictions even if both happen to be old by a similar amount.
WEBCAM_MAX_AGE_SECONDS = 1.0
FSR_MAX_AGE_SECONDS = 1.0


def _timestamp(source: dict, key: str = "timestamp"):
    value = source.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _age_seconds(timestamp, now):
    if timestamp is None:
        return None
    return max(0.0, now - timestamp)


def fuse_status(webcam: dict, fsr: dict, now: float | None = None) -> dict:
    """Fuse fresh confirmed posture labels only.

    If both valid posture predictions are within 150 ms, fusion is GOOD.
    If they are 150-300 ms apart, fusion is still allowed but marked DEGRADED.
    Beyond 300 ms, use only the newer fresh prediction. EMPTY is an occupancy
    state, not incorrect posture, and is never treated as a posture class.
    """
    now = time.time() if now is None else now

    w_status = str(webcam.get("status", "UNKNOWN")).upper()
    f_status = str(fsr.get("posture_status", fsr.get("prediction_status", "UNKNOWN"))).upper()

    w_ts = _timestamp(webcam)
    f_ts = _timestamp(fsr)
    f_read_ts = _timestamp(fsr, "received_at") or f_ts

    w_age = _age_seconds(w_ts, now)
    f_age = _age_seconds(f_read_ts, now)

    w_fresh = (
        w_status in VALID_POSTURES
        and w_ts is not None
        and w_age is not None
        and w_age <= WEBCAM_MAX_AGE_SECONDS
    )
    f_fresh = (
        f_status in VALID_POSTURES
        and f_ts is not None
        and f_age is not None
        and f_age <= FSR_MAX_AGE_SECONDS
    )

    delta_ms = (
        round(abs(w_ts - f_ts) * 1000, 1)
        if w_ts is not None and f_ts is not None and f_status in VALID_POSTURES
        else None
    )
    diagnostics = {
        "webcam_age_ms": round(w_age * 1000, 1) if w_age is not None else None,
        "fsr_age_ms": round(f_age * 1000, 1) if f_age is not None else None,
        "timestamp_delta_ms": delta_ms,
        "preferred_sync_ms": PREFERRED_SYNC_SECONDS * 1000,
        "sync_window_ms": MAX_SYNC_SECONDS * 1000,
    }

    # Both modalities have confirmed, fresh posture classifications.
    if w_fresh and f_fresh:
        delta = abs(w_ts - f_ts)
        if delta <= MAX_SYNC_SECONDS:
            disagreements = w_status != f_status
            bad_sources = []
            if w_status == "INCORRECT":
                bad_sources.append("webcam")
            if f_status == "INCORRECT":
                bad_sources.append("FSR")

            if bad_sources:
                final_status = "INCORRECT"
                if disagreements:
                    reason = (
                        f"Models disagree: webcam {w_status}, FSR {f_status}. "
                        f"Conservative fusion flags INCORRECT based on {', '.join(bad_sources)}"
                    )
                else:
                    reason = "Both models confirm incorrect posture"
            else:
                final_status = "CORRECT"
                reason = "Both synchronized models report correct posture"

            quality = "GOOD" if delta <= PREFERRED_SYNC_SECONDS else "DEGRADED"
            if quality == "DEGRADED":
                reason += f" (timestamp difference {delta_ms} ms; above preferred 150 ms)"

            return {
                "status": final_status,
                "mode": "FUSED",
                "reason": reason,
                "sources": ["webcam", "fsr"],
                "synchronized": True,
                "sync_quality": quality,
                "models_disagree": disagreements,
                **diagnostics,
            }

        # Predictions are fresh individually but refer to different moments.
        if w_ts >= f_ts:
            status, source = w_status, "webcam"
        else:
            status, source = f_status, "FSR"
        return {
            "status": status,
            "mode": "SINGLE_SOURCE_TIMING",
            "reason": (
                f"Predictions were {delta_ms} ms apart (maximum {MAX_SYNC_SECONDS * 1000:.0f} ms); "
                f"using newer {source} prediction"
            ),
            "sources": [source],
            "synchronized": False,
            "sync_quality": "OUT_OF_WINDOW",
            "models_disagree": w_status != f_status,
            **diagnostics,
        }

    # Only one confirmed posture prediction is available.
    if w_fresh:
        if f_status == "EMPTY":
            reason = "Using webcam prediction; FSR reports EMPTY CHAIR, not a posture class"
        elif f_status == "UNKNOWN":
            reason = "Using fresh webcam prediction; FSR posture is not yet confirmed"
        else:
            reason = "Using fresh webcam prediction; FSR has no fresh posture prediction"
        return {
            "status": w_status, "mode": "WEBCAM_ONLY", "reason": reason,
            "sources": ["webcam"], "synchronized": False,
            "sync_quality": "SINGLE_SOURCE", "models_disagree": False,
            **diagnostics,
        }

    if f_fresh:
        if w_status == "UNKNOWN":
            reason = "Using fresh FSR prediction; webcam posture is not yet confirmed"
        else:
            reason = "Using fresh FSR prediction; webcam has no fresh posture prediction"
        return {
            "status": f_status, "mode": "FSR_ONLY", "reason": reason,
            "sources": ["fsr"], "synchronized": False,
            "sync_quality": "SINGLE_SOURCE", "models_disagree": False,
            **diagnostics,
        }

    # Explicitly expose an empty-chair state when FSR is the only active source.
    fsr_enabled = bool(fsr.get("enabled", False))
    webcam_disabled = w_status == "DISABLED"
    if fsr_enabled and f_status == "EMPTY" and (webcam_disabled or w_status in {"UNKNOWN", "DISABLED"}):
        return {
            "status": "EMPTY", "mode": "FSR_EMPTY",
            "reason": "FSR detects an empty chair; no posture classification is applicable",
            "sources": ["fsr"], "synchronized": False,
            "sync_quality": "NOT_APPLICABLE", "models_disagree": False,
            **diagnostics,
        }

    return {
        "status": "UNKNOWN",
        "mode": "NO_VALID_INPUT",
        "reason": "Waiting for fresh, confirmed posture predictions from enabled models",
        "sources": [],
        "synchronized": False,
        "sync_quality": "WAITING",
        "models_disagree": False,
        **diagnostics,
    }
