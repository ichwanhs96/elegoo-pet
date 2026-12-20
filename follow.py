"""Follow one person. Click them in the video to choose, click empty space to let go, press q to quit."""

import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from detect import GREEN, MODEL, PERSON, STREAM, WINDOW, distance_line, place, show
from robot import CENTER, STOP_CM, Robot

TRACKER = Path(__file__).with_name("tracker.yaml")
RESUME_CM = 25  # gap above STOP_CM, or the robot would rock back and forth
CENTERED = 0.25  # offset that counts as facing the person; must exceed the turn made during video lag
CLOSE_WIDTH = 0.45  # a person this wide in the frame is close, even if the sensor misses soft clothes
SAME_CLOTHES = 0.7  # in testing the same person scored above 0.9, others below 0.6
CLEAR_LEAD = 0.15  # how much better than the runner-up a clothes match must be
MOVE_MS = 400  # the robot stops by itself this long after the last command
REFRESH_S = 0.1  # the 9600 baud link inside the robot cannot take unlimited commands


def clothes(frame, box):
    """Color histogram of the torso."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    torso = frame[int(y1 + h / 6) : int(y1 + h * 2 / 3), int(x1 + w / 5) : int(x1 + w * 4 / 5)]
    if not torso.size:
        return None
    hist = cv2.calcHist([cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist)


class Target:
    """The chosen person: a tracking number, plus their clothes to find them again when it changes."""

    def __init__(self):
        self.id = self.look = None

    def choose(self, frame, people, x, y):
        self.id = self.look = None
        hits = [(box[2] - box[0], i) for i, box in people.items() if box[0] <= x <= box[2] and box[1] <= y <= box[3]]
        if hits:
            self.id = min(hits)[1]  # overlapping boxes: the narrowest is the one aimed at
            self.look = clothes(frame, people[self.id])

    def find(self, frame, people):
        """The target's box, or None if not in view."""
        if self.id not in people and self.look is not None:
            scores = []
            for i, box in people.items():
                look = clothes(frame, box)
                if look is not None:
                    scores.append((cv2.compareHist(self.look, look, cv2.HISTCMP_CORREL), i))
            scores.sort(reverse=True)
            if scores and scores[0][0] >= SAME_CLOTHES:
                if len(scores) == 1 or scores[0][0] - scores[1][0] >= CLEAR_LEAD:
                    self.id = scores[0][1]
        return people.get(self.id)


def next_move(cm, person):
    """(direction, speed), or None to stay put. person is (offset, height, width) or None."""
    if not cm:
        return None
    if cm < STOP_CM:
        return "backward", 80
    if not person:
        return None
    offset, _, width = person
    if abs(offset) > CENTERED:
        return "right" if offset > 0 else "left", 70 if abs(offset) > 0.6 else 50
    if cm > RESUME_CM and width < CLOSE_WIDTH:
        return "forward", 100 if cm > 60 else 70
    return None


def main():
    target, clicks = Target(), []
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(
        WINDOW, lambda event, x, y, *_: clicks.append((x, y)) if event == cv2.EVENT_LBUTTONDOWN else None
    )
    with Robot() as robot:
        robot.pan(CENTER)
        moving, sent_at = None, 0
        frames = YOLO(MODEL).track(
            STREAM, stream=True, classes=[PERSON], conf=0.15, tracker=str(TRACKER), verbose=False
        )
        for result in frames:
            frame, boxes = result.orig_img, result.boxes
            people = dict(zip(boxes.id.int().tolist(), boxes.xyxy.tolist())) if boxes.is_track else {}
            if clicks:
                target.choose(frame, people, *clicks[-1])
                clicks.clear()
            box = target.find(frame, people)
            person = place(box, frame) if box else None

            cm = robot.distance()
            move = next_move(cm, person)
            if move:
                if move != moving or time.monotonic() - sent_at > REFRESH_S:
                    robot.go(*move, ms=MOVE_MS)
                    moving, sent_at = move, time.monotonic()
            elif moving and (person or cm <= RESUME_CM):
                robot.stop()
                moving = None
            # otherwise the person flickered out of view: MOVE_MS bridges short gaps, then the robot stops

            if box:
                status = f"following person {target.id}"
                cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), GREEN, 8)
            else:
                status = "click a person to follow" if target.id is None else f"looking for person {target.id}"
            action = f"action: {move[0] if move else 'stay'}"
            if show(result, (status, GREEN), distance_line(cm), (action, GREEN)):
                break


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        raise SystemExit(f"Lost the robot, stopping: {error}")
