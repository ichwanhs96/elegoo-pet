"""Find people in the robot's live video. Press q in the window to quit."""

import argparse
import threading
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from robot import STOP_CM, Robot

STREAM = "http://192.168.4.1:81/stream"
MODEL = Path(__file__).with_name("yolo26n.pt")
PERSON = 0  # COCO class id


def detections(source=STREAM, confidence=0.5):
    """Yield one YOLO result per frame, people only. Live streams skip to the newest frame."""
    yield from YOLO(MODEL).predict(
        source, stream=True, classes=[PERSON], conf=confidence, verbose=False
    )


def nearest(result):
    """(offset, height) of the biggest person, or None. offset: -1 left edge, 0 center, 1 right edge."""
    if not len(result.boxes):
        return None
    x, _, _, height = max(result.boxes.xywhn.tolist(), key=lambda box: box[2] * box[3])
    return x * 2 - 1, height


def watch_distance(reading, connect=Robot):
    """Keep reading["cm"] current; None means no valid reading. Runs forever, so use a thread."""
    while True:
        try:
            with connect() as robot:
                while True:
                    reading["cm"] = robot.distance() or None
                    time.sleep(0.1)
        except OSError:  # includes timeouts and disconnects
            reading["cm"] = None
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default=STREAM, help="stream URL, video file, or 0 for a webcam")
    parser.add_argument("--distance", action="store_true", help="show the distance sensor (uses the control connection)")
    args = parser.parse_args()

    reading = {"cm": None}
    if args.distance:
        threading.Thread(target=watch_distance, args=(reading,), daemon=True).start()

    for result in detections(args.source):
        person = nearest(result)
        label = f"person: offset {person[0]:+.2f}, height {person[1]:.0%}" if person else "nobody"
        frame = result.plot()
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if args.distance:
            cm = reading["cm"]
            text = f"distance: {cm} cm" if cm else "distance: no reading"
            color = (0, 255, 0) if cm and cm > STOP_CM else (0, 0, 255)
            cv2.putText(frame, text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.imshow("robot", frame)
        if cv2.waitKey(1) == ord("q"):
            break


if __name__ == "__main__":
    main()
