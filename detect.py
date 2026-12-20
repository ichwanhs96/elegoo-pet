"""Find people in the robot's live video. Press q in the window to quit."""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default=STREAM, help="stream URL, video file, or 0 for a webcam")
    source = parser.parse_args().source

    for result in detections(source):
        person = nearest(result)
        label = f"person: offset {person[0]:+.2f}, height {person[1]:.0%}" if person else "nobody"
        frame = result.plot()
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("robot", frame)
        if cv2.waitKey(1) == ord("q"):
            break


if __name__ == "__main__":
    main()
