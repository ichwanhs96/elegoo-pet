"""Follow one person, by mouse or voice.

Click a person to follow them, click empty space to stop, press q to quit.
Or say "<name> follow", "find me", "stop", "dance" or "shake", where <name> is voice.NAME (dudu unless changed).
"""

import queue
import threading
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from detect import GREEN, MODEL, PERSON, STREAM, WINDOW, distance_line, place, show
from robot import CENTER, STOP_CM, Robot
from voice import NAME, listen

TRACKER = Path(__file__).with_name("tracker.yaml")
RESUME_CM = 25  # gap above STOP_CM, or the robot would rock back and forth
CENTERED = 0.25  # offset that counts as facing the person; must exceed the turn made during video lag
CLOSE_WIDTH = 0.45  # a person this wide in the frame is close, even if the sensor misses soft clothes
SAME_CLOTHES = 0.7  # in testing the same person scored above 0.9, others below 0.6
MAYBE_CLOTHES = 0.4  # least match to follow a lone person we are unsure about; below is clearly someone else
KNOWN_LOOK = 0.9  # more alike than this is not worth remembering again
MAX_LOOKS = 30
CLEAR_LEAD = 0.15  # how much better than the runner-up a clothes match must be
MOVE_MS = 400  # the robot stops by itself this long after the last command
REFRESH_S = 0.1  # the 9600 baud link inside the robot cannot take unlimited commands
WALK_S = 0.5  # compare positions this far apart to see which way the person is walking
WALKING = 0.15  # offset change over WALK_S that counts as walking
SETTLE_S = 0.3  # video lag: frames this soon after a turn still show it
LOST_S = 1  # unseen this long before looking around
LOOK_S = 1  # pause this long when the scan passes someone
LOOK_AGAIN_S = 2  # then turn at least this long before the next pause
IN_VIEW = 0.6  # offset within which enough of a person shows to judge
FAINT = 0.25  # detection confidence worth pausing for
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
    """The chosen person: a tracking number, plus how their clothes look to find them again when it changes."""

    def __init__(self):
        self.id, self.looks = None, []

    def choose(self, frame, people, x, y):
        self.id, self.looks = None, []
        hits = [(box[2] - box[0], i) for i, box in people.items() if box[0] <= x <= box[2] and box[1] <= y <= box[3]]
        if hits:
            self.id = min(hits)[1]  # overlapping boxes: the narrowest is the one aimed at
            look = clothes(frame, people[self.id])
            if look is not None:
                self.looks.append(look)

    def match(self, look):
        """How well clothes match the closest remembered look; 1 is identical."""
        if look is None:
            return 0
        return max((cv2.compareHist(known, look, cv2.HISTCMP_CORREL) for known in self.looks), default=0)

    def find(self, frame, people):
        """The target's box, or None if nobody in view is surely them."""
        if self.id in people:
            self.remember(clothes(frame, people[self.id]))
        else:
            scores = sorted(((self.match(clothes(frame, box)), i) for i, box in people.items()), reverse=True)
            if scores and scores[0][0] >= SAME_CLOTHES:
                if len(scores) == 1 or scores[0][0] - scores[1][0] >= CLEAR_LEAD:
                    print(f"Found you: person {scores[0][1]}, clothes match {scores[0][0]:.2f}")
                    self.id = scores[0][1]
        return people.get(self.id)

    def remember(self, look):
        """Keep this look if it is new: their back, other light. A sudden big change may be someone else, so skip it."""
        if MAYBE_CLOTHES <= self.match(look) < KNOWN_LOOK:
            self.looks.append(look)
            if len(self.looks) > MAX_LOOKS:
                del self.looks[1]  # never the first: that one was chosen on purpose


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
        self.look_started, self.look_again, self.matches = None, 0, []
        self.moving, self.sent_at = None, 0

    def command(self, word):
        robot = self.robot
        self.look_started, self.look_again = None, 0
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
        self.look_started, self.look_again = None, 0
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

    def look(self, frame, people, faint, now):
        """While searching, pause for anyone in view and compare several frames. Returns their box if accepted."""
        if not self.look_started:
            anyone = any(abs(place(box, frame)[0]) < IN_VIEW for box in (*people.values(), *faint))
            if anyone and self.seen_at and now - self.seen_at >= LOST_S and now >= self.look_again:
                self.look_started, self.matches = now, []
            return None
        if len(people) == 1:  # with several people in view, only a sure match counts
            self.matches.append(self.target.match(clothes(frame, *people.values())))
        if now - self.look_started < LOOK_S:
            return None
        self.seen_at += now - self.look_started
        self.look_started, self.look_again = None, now + LOOK_AGAIN_S
        score = sum(self.matches) / len(self.matches) if self.matches else 0
        accepted = len(people) == 1 and score >= MAYBE_CLOTHES
        print(f"Looked at {len(people)} people, clothes match {score:.2f}: {'following' if accepted else 'not you'}")
        if not accepted:
            return None
        self.target.id = next(iter(people))
        self.target.remember(clothes(frame, people[self.target.id]))
        return people[self.target.id]

    def rock(self):
        if self.robot.drive("forward", ms=200):  # blocked: skip the way back too, or it creeps backward
            self.robot.drive("backward", ms=200)

    def halt(self):
        self.robot.stop()
        self.moving = None

    def tick(self, frame, people, now, faint=()):
        """Do the next thing. Returns (status, target's box or None, distance, move or None).

        faint: boxes that may be people but are too weak for the tracker to number.
        """
        if self.trick:
            self.moving = None  # tricks drive the robot themselves
            self.trick.pop(0)()
            self.seen_at = time.monotonic()  # do not count the trick as time without the target
            return "doing a trick", None, self.robot.distance(), None
        if self.robot.angle != CENTER:  # a trick ended or was cut short
            self.robot.pan(CENTER)

        cm = self.robot.distance()
        if not self.following:
            return f"click a person, or say {NAME} follow", None, cm, None

        if self.target.id is None and people:
            x1, y1, x2, y2 = max(people.values(), key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
            self.target.choose(frame, people, (x1 + x2) / 2, (y1 + y2) / 2)
        box = self.target.find(frame, people) or self.look(frame, people, faint, now)
        person = place(box, frame) if box else None
        move = next_move(cm, person)
        unseen = (self.look_started or now) - self.seen_at  # pausing does not use up scan time
        if person:
            self.look_started = None
            self.seen_at = now
            self.side = self.heading(person[0], now)
            status = f"following person {self.target.id}"
        elif self.seen_at == 0:
            self.seen_at = now - LOST_S
            unseen = LOST_S
            status = "looking around"
        elif self.look_started:
            status = "is that you?"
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
            faint = [] if boxes.is_track else boxes.xyxy[boxes.conf >= FAINT].tolist()
            while not words.empty():
                pet.command(words.get())
            if clicks:
                pet.click(frame, people, *clicks[-1])
                clicks.clear()
            status, box, cm, move = pet.tick(frame, people, time.monotonic(), faint)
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
