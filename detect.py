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
GREEN, RED = (0, 255, 0), (0, 0, 255)


def detections(source=STREAM, confidence=0.5):
    """Yield one YOLO result per frame, people only. Live streams skip to the newest frame."""
    yield from YOLO(MODEL).predict(
        source, stream=True, classes=[PERSON], conf=confidence, verbose=False
    )


def nearest(result):
    """(offset, height, width) of the biggest person, or None. offset: -1 left edge, 0 center, 1 right edge."""
    if not len(result.boxes):
        return None
    x, _, width, height = max(result.boxes.xywhn.tolist(), key=lambda box: box[2] * box[3])
    return x * 2 - 1, height, width


def person_line(person):
    text = f"person: offset {person[0]:+.2f}, height {person[1]:.0%}" if person else "nobody"
    return text, GREEN


def distance_line(cm):
    return (f"distance: {cm} cm" if cm else "distance: no reading"), GREEN if cm and cm > STOP_CM else RED


def show(result, *lines):
    """Draw the frame with (text, color) lines on it. Returns True when q is pressed."""
    frame = result.plot()
    for row, (text, color) in enumerate(lines, 1):
        cv2.putText(frame, text, (10, 35 * row), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("robot", frame)
    return cv2.waitKey(1) == ord("q")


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
        lines = [person_line(nearest(result))]
        if args.distance:
            lines.append(distance_line(reading["cm"]))
        if show(result, *lines):
            break


if __name__ == "__main__":
    main()
