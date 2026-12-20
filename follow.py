"""Follow one person, by mouse or voice.

Click a person to follow them, click empty space to stop, press q to quit.
Or say "dudu follow", "dudu find me", "dudu stop", "dudu dance" or "dudu shake".
"""

import queue
import threading
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from detect import GREEN, MODEL, PERSON, STREAM, WINDOW, distance_line, place, show
from robot import CENTER, STOP_CM, Robot
from voice import listen

TRACKER = Path(__file__).with_name("tracker.yaml")
RESUME_CM = 25  # gap above STOP_CM, or the robot would rock back and forth
CENTERED = 0.25  # offset that counts as facing the person; must exceed the turn made during video lag
CLOSE_WIDTH = 0.45  # a person this wide in the frame is close, even if the sensor misses soft clothes
SAME_CLOTHES = 0.7  # in testing the same person scored above 0.9, others below 0.6
CLEAR_LEAD = 0.15  # how much better than the runner-up a clothes match must be
MOVE_MS = 400  # the robot stops by itself this long after the last command
REFRESH_S = 0.1  # the 9600 baud link inside the robot cannot take unlimited commands
WALK_S = 0.5  # compare positions this far apart to see which way the person is walking
WALKING = 0.15  # offset change over WALK_S that counts as walking
SETTLE_S = 0.3  # video lag: frames this soon after a turn still show it
LOST_S = 1  # unseen this long before looking around
SCAN_S = 18  # a full turn at the scan speed measured 15.5 s on carpet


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


class Pet:
    """What the robot is doing. It only moves by itself while following is True or a trick is running."""

    def __init__(self, robot):
        self.robot = robot
        self.target = Target()
        self.following = False
        self.trick = []  # steps left to run, one per video frame so the video and "stop" keep working
        self.seen_at = 0
        self.side = "right"  # which way to start scanning
        self.trail = []  # recent (time, offset) of the target, only while the camera is not turning
        self.turned_at = 0
        self.moving, self.sent_at = None, 0

    def command(self, word):
        robot = self.robot
        if word == "follow":
            self.target, self.following, self.trick = Target(), True, []
            self.seen_at = 0  # nobody yet, so start scanning right away
        elif word == "stop":
            self.following, self.trick = False, []
            self.halt()
        elif word == "dance":
            self.trick = [self.rock] * 3
        elif word == "shake":
            self.trick = [lambda: robot.pan(130), lambda: robot.pan(50)] * 3

    def click(self, frame, people, x, y):
        self.target.choose(frame, people, x, y)
        self.following, self.trick = self.target.id is not None, []
        if not self.following:
            self.halt()

    def heading(self, offset, now):
        """The side the target is leaving towards: where they walk, else where they are."""
        if self.moving and self.moving[0] in ("left", "right"):
            self.turned_at = now
        if now - self.turned_at < SETTLE_S:  # turning makes people seem to move the other way
            self.trail.clear()
        else:
            self.trail = [(t, x) for t, x in self.trail if now - t <= WALK_S] + [(now, offset)]
            walked = offset - self.trail[0][1]
            if abs(walked) > WALKING:
                return "right" if walked > 0 else "left"
        return "right" if offset > 0 else "left"

    def rock(self):
        if self.robot.drive("forward", ms=200):  # blocked: skip the way back too, or it creeps backward
            self.robot.drive("backward", ms=200)

    def halt(self):
        self.robot.stop()
        self.moving = None

    def tick(self, frame, people, now):
        """Do the next thing. Returns (status, target's box or None, distance, move or None)."""
        if self.trick:
            self.moving = None  # tricks drive the robot themselves
            self.trick.pop(0)()
            self.seen_at = time.monotonic()  # do not count the trick as time without the target
            return "doing a trick", None, self.robot.distance(), None
        if self.robot.angle != CENTER:  # a trick ended or was cut short
            self.robot.pan(CENTER)

        cm = self.robot.distance()
        if not self.following:
            return "click a person, or say dudu follow", None, cm, None

        if self.target.id is None and people:
            x1, y1, x2, y2 = max(people.values(), key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
            self.target.choose(frame, people, (x1 + x2) / 2, (y1 + y2) / 2)
        box = self.target.find(frame, people)
        person = place(box, frame) if box else None
        move = next_move(cm, person)
        unseen = now - self.seen_at
        if person:
            self.seen_at = now
            self.side = self.heading(person[0], now)
            status = f"following person {self.target.id}"
        elif self.seen_at == 0:
            self.seen_at = now - LOST_S
            unseen = LOST_S
            status = "looking around"
        elif unseen < LOST_S:
            status = "lost sight, waiting"
        elif unseen < LOST_S + SCAN_S:
            status = "looking around"
        else:
            status = "nobody found, waiting"
        if status == "looking around" and cm and not move:
            move = self.side, 50

        if move:
            if move != self.moving or now - self.sent_at > REFRESH_S:
                self.robot.go(*move, ms=MOVE_MS)
                self.moving, self.sent_at = move, now
        elif self.moving and (person or cm <= RESUME_CM or unseen >= LOST_S):
            self.halt()
        # otherwise the person flickered out of view: MOVE_MS bridges short gaps, then the robot stops
        return status, box, cm, move


def main():
    clicks, words = [], queue.SimpleQueue()
    threading.Thread(target=listen, args=(words.put,), daemon=True).start()
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(
        WINDOW, lambda event, x, y, *_: clicks.append((x, y)) if event == cv2.EVENT_LBUTTONDOWN else None
    )
    with Robot() as robot:
        pet = Pet(robot)
        frames = YOLO(MODEL).track(
            STREAM, stream=True, classes=[PERSON], conf=0.15, tracker=str(TRACKER), verbose=False
        )
        for result in frames:
            frame, boxes = result.orig_img, result.boxes
            people = dict(zip(boxes.id.int().tolist(), boxes.xyxy.tolist())) if boxes.is_track else {}
            while not words.empty():
                pet.command(words.get())
            if clicks:
                pet.click(frame, people, *clicks[-1])
                clicks.clear()
            status, box, cm, move = pet.tick(frame, people, time.monotonic())
            if box:
                cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), GREEN, 8)
            action = f"action: {move[0] if move else 'stay'}"
            if show(result, (status, GREEN), distance_line(cm), (action, GREEN)):
                break


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        raise SystemExit(f"Lost the robot, stopping: {error}")
