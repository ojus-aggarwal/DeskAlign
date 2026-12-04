from deskalign_webcam import WebcamPostureDetector
import time

if __name__ == "__main__":
    detector = WebcamPostureDetector(
        camera_index=0,
        show_window=True,
        calibration_seconds=3.0,
        persistence_seconds=2.0,
    )
    detector.start()
    print("DeskAlign webcam started. Use T=toggle, C=recalibrate, Q=quit in the webcam window.")
    try:
        while True:
            print(detector.get_result())
            time.sleep(2)
            if detector._stop_event.is_set():
                break
    except KeyboardInterrupt:
        pass
    finally:
        detector.stop()
