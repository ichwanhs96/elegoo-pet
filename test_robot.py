"""Tests against a fake robot that answers like the stock firmware."""

import json
import re
import socket
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from detect import watch_distance
from follow import LOST_S, SCAN_S, Pet, Target, next_move
from robot import Robot
from voice import MODEL_NAME, parse, recognizer


class FakeRobot:
    def __init__(self, distances=(100,)):
        self.distances = list(distances)  # the last value repeats
        self.commands, self.heartbeats = [], 0
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        conn, _ = self.server.accept()
        conn.sendall(b"error:deserializeJson\r\n{Heart")  # boot noise and a split frame
        time.sleep(0.02)
        conn.sendall(b"beat}")
        buffer = ""
        while data := conn.recv(1024):
            buffer += data.decode()
            while match := re.search(r"\{[^{}]*\}", buffer):
                buffer = buffer[match.end() :]
                if match[0] == "{Heartbeat}":
                    self.heartbeats += 1
                    continue
                command = json.loads(match[0])
                self.commands.append(command)
                if command["N"] == 21:
                    cm = self.distances.pop(0) if len(self.distances) > 1 else self.distances[0]
                    conn.sendall(f"{{{command['H']}_{cm}}}".encode())
                elif command["N"] == 5:
                    conn.sendall(f"{{{command['H']}_ok}}".encode())
                elif command["N"] == 100:
                    conn.sendall(b"{ok}")
        conn.close()

    def sent(self, skip=(21,)):
        return [c["N"] for c in self.commands if c["N"] not in skip]


class RobotTest(unittest.TestCase):
    def connect(self, *distances):
        fake = FakeRobot(distances or (100,))
        robot = Robot("127.0.0.1", fake.port)
        self.addCleanup(fake.server.close)
        self.addCleanup(robot.close)
        return fake, robot

    def test_distance_and_heartbeat(self):
        fake, robot = self.connect(42)
        time.sleep(0.1)
        self.assertEqual(robot.distance(), 42)
        self.assertEqual(fake.heartbeats, 1)

    def test_pan_stops_the_car_first(self):
        fake, robot = self.connect()
        robot.pan(60)
        self.assertEqual(fake.sent(), [100, 5])
        self.assertEqual(fake.commands[-1]["D2"], 60)

    def test_forward_centers_head_and_is_time_limited(self):
        fake, robot = self.connect()
        self.assertTrue(robot.drive("forward", speed=90, ms=200))
        self.assertEqual(fake.sent(), [100, 5, 2])
        move = next(c for c in fake.commands if c["N"] == 2)
        self.assertEqual((move["D1"], move["D2"], move["T"]), (3, 90, 200))

    def test_forward_refuses_when_blocked_or_sensor_fails(self):
        for cm in (15, 0):
            fake, robot = self.connect(cm)
            self.assertFalse(robot.drive("forward"))
            self.assertNotIn(2, fake.sent())

    def test_forward_stops_when_something_appears(self):
        fake, robot = self.connect(100, 100, 10)
        start = time.monotonic()
        self.assertFalse(robot.drive("forward", ms=2000))
        self.assertLess(time.monotonic() - start, 1.5)
        time.sleep(0.1)
        self.assertEqual(fake.sent()[-2:], [2, 100])

    def test_watch_distance_clears_stale_reading_on_disconnect(self):
        fake = FakeRobot((42,))
        self.addCleanup(fake.server.close)
        robots = []

        def connect():
            if robots:
                raise ConnectionRefusedError
            robots.append(Robot("127.0.0.1", fake.port))
            return robots[0]

        reading = {"cm": None}
        threading.Thread(target=watch_distance, args=(reading, connect), daemon=True).start()
        time.sleep(0.3)
        self.assertEqual(reading["cm"], 42)
        robots[0]._sock.shutdown(socket.SHUT_RDWR)
        time.sleep(0.5)
        self.assertIsNone(reading["cm"])

    def test_rejects_unsafe_values(self):
        fake, robot = self.connect()
        for bad in ({"ms": 0}, {"ms": 9999}, {"speed": 0}, {"speed": 255}):
            with self.assertRaises(ValueError):
                robot.drive("backward", **bad)
        with self.assertRaises(ValueError):
            robot.pan(180)
        self.assertEqual(fake.commands, [])


class FollowTest(unittest.TestCase):
    def test_next_move(self):
        centered, right, far_left = (0.0, 0.8, 0.2), (0.4, 0.8, 0.2), (-0.9, 0.8, 0.2)
        filling_view = (0.0, 1.0, 0.6)
        cases = [
            (0, centered, None),  # sensor failed
            (14, None, ("backward", 80)),  # too close, even with nobody chosen
            (14, right, ("backward", 80)),
            (15, centered, None),
            (25, centered, None),
            (26, centered, ("forward", 70)),
            (150, centered, ("forward", 100)),
            (150, None, None),
            (150, right, ("right", 50)),
            (150, far_left, ("left", 70)),
            (150, filling_view, None),  # sensor missed them, camera did not
        ]
        for cm, person, expected in cases:
            with self.subTest(cm=cm, person=person):
                self.assertEqual(next_move(cm, person), expected)

    def test_target_sticks_to_the_chosen_person(self):
        frame = np.zeros((600, 800, 3), np.uint8)
        red, blue, red_twin = [0, 0, 200, 600], [300, 0, 500, 600], [600, 0, 800, 600]
        for box, color in ((red, (0, 0, 200)), (blue, (200, 0, 0)), (red_twin, (0, 0, 200))):
            frame[:, box[0] : box[2]] = color
        target = Target()
        self.assertIsNone(target.find(frame, {1: red, 2: blue}))  # nobody chosen yet
        target.choose(frame, {1: red, 2: blue}, 100, 300)
        self.assertEqual(target.find(frame, {1: red, 2: blue}), red)
        self.assertIsNone(target.find(frame, {2: blue}))  # gone: do not switch to someone else
        self.assertIsNone(target.find(frame, {7: red, 8: red_twin}))  # ambiguous: do not guess
        self.assertEqual(target.find(frame, {2: blue, 9: red}), red)  # back with a new number
        self.assertEqual(target.id, 9)
        target.choose(frame, {2: blue, 9: red}, 250, 300)  # clicked empty space
        self.assertIsNone(target.find(frame, {2: blue, 9: red}))


class StubRobot:
    def __init__(self):
        self.angle, self.cm, self.calls = 90, 100, []

    def distance(self):
        return self.cm

    def pan(self, angle):
        self.angle = angle
        self.calls.append(f"pan {angle}")

    def go(self, direction, speed, ms):
        self.calls.append(f"go {direction}")

    def drive(self, direction, ms):
        if direction == "forward" and self.cm <= 15:
            return False
        self.calls.append(f"drive {direction}")
        return True

    def stop(self):
        self.calls.append("stop")


class PetTest(unittest.TestCase):
    def setUp(self):
        self.robot = StubRobot()
        self.pet = Pet(self.robot)
        self.frame = np.zeros((600, 800, 3), np.uint8)
        self.frame[:, :200], self.frame[:, 300:500] = (0, 0, 200), (200, 0, 0)
        self.red, self.blue = [0, 0, 200, 600], [300, 0, 500, 600]
        self.now = time.monotonic()

    def tick(self, people=(), after=0.2):
        self.now += after
        self.robot.calls.clear()
        return self.pet.tick(self.frame, dict(people), self.now)

    def test_idle_never_moves(self):
        self.robot.cm = 5
        self.tick({1: self.red})
        self.assertEqual(self.robot.calls, [])

    def test_follow_scans_then_marks_the_first_person_and_keeps_them(self):
        self.pet.command("follow")
        self.assertEqual(self.tick()[0], "looking around")
        self.assertEqual(self.robot.calls, ["go right"])
        self.assertEqual(self.tick({1: self.red})[0], "following person 1")
        self.assertEqual(self.robot.calls, ["go left"])
        self.assertEqual(self.tick({2: self.blue})[0], "lost sight, waiting")
        self.assertEqual(self.robot.calls, [])
        self.tick(after=LOST_S)
        self.assertEqual(self.robot.calls, ["go left"])  # towards where they were last seen
        self.assertEqual(self.tick({2: self.blue, 5: self.red})[0], "following person 5")

    def look_at(self, color, faint=False):
        """Follow red, lose them, scan onto someone wearing color, and return every status and move."""
        self.pet.click(self.frame, {1: self.red}, 100, 300)
        self.tick({1: self.red})
        self.tick(after=LOST_S + 0.1)
        self.frame[:, 300:500] = color
        seen = []
        for n in range(8):
            if faint and n < 2:
                status = self.pet.tick(self.frame, {}, self.now, [self.blue])[0]
            else:
                status = self.tick({7: self.blue})[0]
            seen.append((status, list(self.robot.calls)))
        return seen

    def test_scan_pauses_then_follows_a_lone_person_who_might_be_them(self):
        mixed = np.zeros((1, 200, 3), np.uint8)
        mixed[:, :88], mixed[:, 88:] = (0, 0, 200), (0, 200, 0)  # less than half still looks red
        seen = self.look_at(mixed)
        self.assertEqual(seen[0], ("is that you?", ["stop"]))
        self.assertEqual(seen[-1][0], "following person 7")
        self.assertEqual(self.pet.target.id, 7)

    def test_scan_moves_on_from_someone_in_clearly_different_clothes(self):
        seen = self.look_at((200, 0, 0))
        self.assertEqual(seen[0][0], "is that you?")
        self.assertEqual(seen[-1], ("looking around", ["go left"]))

    def test_scan_pauses_for_a_faint_detection(self):
        self.assertEqual(self.look_at((200, 0, 0), faint=True)[0][0], "is that you?")

    def test_remembers_new_looks_but_not_a_sudden_stranger(self):
        target = Target()
        target.choose(self.frame, {1: self.red}, 100, 300)
        self.frame[:, 100:200] = (0, 200, 0)  # they turn: half the torso changes
        target.find(self.frame, {1: self.red})
        self.assertEqual(len(target.looks), 2)
        target.find(self.frame, {1: self.red})
        self.assertEqual(len(target.looks), 2)  # already known
        target.find(self.frame, {1: self.blue})  # the number jumped to someone else
        self.assertEqual(len(target.looks), 2)

    def test_scan_gives_up_after_one_turn_and_resumes_on_sight(self):
        self.pet.command("follow")
        self.tick()
        self.assertEqual(self.tick(after=SCAN_S + LOST_S)[0], "nobody found, waiting")
        self.assertEqual(self.robot.calls, ["stop"])
        self.tick()
        self.assertEqual(self.robot.calls, [])
        self.assertEqual(self.tick({1: self.red})[0], "following person 1")

    def test_scan_stops_the_moment_the_person_is_found(self):
        self.pet.command("follow")
        self.tick()
        self.assertEqual(self.robot.calls, ["go right"])
        self.robot.cm = 20  # close enough to stay put
        self.assertEqual(self.tick({1: [300, 0, 500, 600]})[0], "following person 1")
        self.assertEqual(self.robot.calls, ["stop"])

    def walk(self, *centers):
        """Follow someone through these positions, lose them, and return the scan's first move."""
        self.pet = Pet(self.robot)
        self.robot.cm = 20  # no forward movement
        self.frame[:] = (0, 0, 200)
        boxes = [[x - 100, 0, x + 100, 600] for x in centers]
        self.pet.click(self.frame, {1: boxes[0]}, centers[0], 300)
        for box in boxes:
            self.tick({1: box})
        self.tick()
        self.tick(after=LOST_S)
        return self.robot.calls

    def test_scan_starts_the_way_the_person_walked(self):
        self.assertEqual(self.walk(480, 440, 410), ["go left"])  # right of center, walking left
        self.assertEqual(self.walk(320, 360, 390), ["go right"])  # left of center, walking right

    def test_scan_starts_where_a_still_person_was(self):
        self.assertEqual(self.walk(450, 450, 450), ["go right"])
        self.assertEqual(self.walk(350, 350, 350), ["go left"])

    def test_turning_is_not_mistaken_for_walking(self):
        # far right, robot turns right, so they slide left in view while standing still
        self.assertEqual(self.walk(650, 560, 480), ["go right"])

    def test_scan_backs_away_from_close_things(self):
        self.pet.command("follow")
        self.robot.cm = 10
        self.tick()
        self.assertEqual(self.robot.calls, ["go backward"])

    def test_stop_cuts_a_trick_short_and_recenters_the_head(self):
        self.pet.command("shake")
        self.tick()
        self.assertEqual(self.robot.calls, ["pan 130"])
        self.pet.command("stop")
        self.tick()
        self.assertEqual(self.robot.calls, ["pan 90"])
        self.tick({1: self.red})
        self.assertEqual(self.robot.calls, [])

    def test_dance_then_back_to_following(self):
        self.pet.click(self.frame, {1: self.red}, 100, 300)
        self.pet.command("dance")
        steps = []
        for _ in range(3):
            self.tick({1: self.red})
            steps += self.robot.calls
        self.assertEqual(steps, ["drive forward", "drive backward"] * 3)
        self.assertEqual(self.tick({1: self.red})[0], "following person 1")

    def test_dance_does_not_creep_backward_when_blocked(self):
        self.robot.cm = 10
        self.pet.command("dance")
        self.tick()
        self.assertEqual(self.robot.calls, [])

    def test_voice_phrases(self):
        self.assertEqual(parse("dudu follow"), "follow")
        self.assertEqual(parse("due due shake"), "shake")
        self.assertEqual(parse("dudu find me"), "follow")
        self.assertEqual(parse("dudu dance"), "dance")
        self.assertEqual(parse("[unk] dudu stop [unk]"), "stop")
        for chatter in ("", "[unk]", "follow", "stop", "[unk] dance", "dudu look", "dudu", "[unk] dudu shake [unk]"):
            self.assertIsNone(parse(chatter))

    def test_other_pet_name(self):
        self.assertEqual(parse("robert follow", names=("robert",)), "follow")
        self.assertEqual(parse("[unk] robert stop", names=("robert",)), "stop")
        self.assertIsNone(parse("dudu follow", names=("robert",)))

    @unittest.skipUnless((Path.home() / ".cache/vosk" / MODEL_NAME).exists(), "speech model not downloaded")
    def test_unknown_pet_name_is_refused(self):
        recognizer(16000, names=("robert",))
        with self.assertRaisesRegex(ValueError, "zorblax"):
            recognizer(16000, names=("zorblax",))


if __name__ == "__main__":
    unittest.main()
