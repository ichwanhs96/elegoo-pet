"""Follow the nearest person in short steps. Press q in the video window to stop."""

import time

from detect import detections, distance_line, nearest, person_line, show
from robot import CENTER, STOP_CM, Robot

RESUME_CM = 25  # above STOP_CM plus one backward step, or the robot would rock back and forth
CENTERED = 0.25  # offset that counts as facing the person
CLOSE_WIDTH = 0.45  # a person this wide in the frame is close, even if the sensor misses soft clothes
SETTLE_S = 0.4  # video lags, so frames right after a step still show the old view


def next_move(cm, person):
    """(direction, ms) for the next step, or None to stay put. person is nearest()'s result."""
    if not cm:
        return None
    if cm < STOP_CM:
        return "backward", 150
    if not person:
        return None
    offset, _, width = person
    if abs(offset) > CENTERED:
        return "right" if offset > 0 else "left", int(min(300, 500 * abs(offset)))
    if cm > RESUME_CM and width < CLOSE_WIDTH:
        return "forward", 300
    return None


def main():
    with Robot() as robot:
        robot.pan(CENTER)
        settled_at = 0
        for result in detections():
            person = nearest(result)
            cm = robot.distance()
            move = next_move(cm, person if time.monotonic() > settled_at else None)
            action = (f"action: {move[0] if move else 'stay'}", (0, 255, 0))
            if show(result, person_line(person), distance_line(cm), action):
                break
            if move:
                direction, ms = move
                robot.drive(direction, ms=ms)
                settled_at = time.monotonic() + SETTLE_S


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        raise SystemExit(f"Lost the robot, stopping: {error}")
