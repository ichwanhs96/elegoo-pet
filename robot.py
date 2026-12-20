"""Control an Elegoo Smart Robot Car V4.0 (stock firmware) over its own Wi-Fi."""

import argparse
import itertools
import json
import queue
import re
import socket
import threading
import time

HOST, PORT = "192.168.4.1", 100
STOP_CM = 15
CENTER = 90
DIRECTIONS = {"left": 1, "right": 2, "forward": 3, "backward": 4}


class Robot:
    """Not thread-safe: call it from one thread."""

    def __init__(self, host=HOST, port=PORT):
        self._sock = socket.create_connection((host, port), timeout=5)
        self._sock.settimeout(None)
        self._send_lock = threading.Lock()
        self._frames = queue.Queue()
        self._ids = itertools.count(1)
        self._angle = None  # unknown until the first pan
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        try:
            self.stop()
            self._sock.shutdown(socket.SHUT_WR)  # closing outright could discard the stop command
            self._reader.join(timeout=1)
        except OSError:
            pass  # already disconnected; the robot stops itself
        self._sock.close()

    def distance(self):
        """Centimeters to the nearest thing the head faces, capped at 150. 0 means no valid reading."""
        return int(self._ask(r"\d+", N=21, D1=2))

    def pan(self, angle):
        """Turn the camera: 10 is far right, 90 center, 170 far left, in steps of 10."""
        if not 10 <= angle <= 170:
            raise ValueError("angle must be 10 to 170")
        # A servo command cancels the firmware's move timer, so a moving car would never stop.
        self.stop()
        self._ask("ok", N=5, D1=1, D2=angle)
        time.sleep(0.6)  # the firmware replies before the servo arrives
        self._angle = angle

    def go(self, direction, speed=100, ms=300):
        """Start moving and return at once. The robot stops after ms unless sent another go. No obstacle check."""
        if not 1 <= speed <= 180:
            raise ValueError("speed must be 1 to 180")
        if not 1 <= ms <= 2000:  # the firmware treats 0 as "forever"
            raise ValueError("ms must be 1 to 2000")
        self._send(N=2, D1=DIRECTIONS[direction], D2=speed, T=ms)

    def drive(self, direction, speed=100, ms=300):
        """Move for ms milliseconds. Returns False if something in front prevented or cut it short."""
        forward = direction == "forward"
        if forward:
            if self._angle != CENTER:  # the distance sensor turns with the head
                self.pan(CENTER)
            if self._blocked():
                return False
        self.go(direction, speed, ms)
        end = time.monotonic() + ms / 1000
        while (left := end - time.monotonic()) > 0:
            if forward and self._blocked():
                self.stop()
                return False
            time.sleep(min(left, 0.05))
        return True

    def stop(self):
        self._send(N=100)

    def _blocked(self):
        return self.distance() <= STOP_CM  # an invalid reading (0) also counts as blocked

    def _send(self, **command):
        command_id = str(next(self._ids))
        self._write(json.dumps({"H": command_id, **command}, separators=(",", ":")))
        return command_id

    def _write(self, text):
        with self._send_lock:
            self._sock.sendall(text.encode())

    def _ask(self, reply, timeout=2, **command):
        pattern = re.compile(rf"\{{{self._send(**command)}_({reply})\}}")
        deadline = time.monotonic() + timeout
        while True:
            try:
                frame = self._frames.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError(f"robot did not answer {command}") from None
            if frame is None:
                raise ConnectionError("robot disconnected")
            if match := pattern.fullmatch(frame):
                return match[1]

    def _read(self):
        buffer = ""
        try:
            while data := self._sock.recv(1024):
                buffer += data.decode(errors="replace")
                while match := re.search(r"\{[^{}]*\}", buffer):
                    buffer = buffer[match.end() :]
                    if match[0] == "{Heartbeat}":
                        self._write("{Heartbeat}")  # without this the robot hangs up after about 4 s
                    else:
                        self._frames.put(match[0])
        except OSError:
            pass
        self._frames.put(None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stop")
    commands.add_parser("distance")
    commands.add_parser("pan").add_argument("angle", type=int, help="10 right, 90 center, 170 left")
    for name in DIRECTIONS:
        move = commands.add_parser(name)
        move.add_argument("--speed", type=int, default=100, help="1 to 180")
        move.add_argument("--ms", type=int, default=300, help="1 to 2000")
    args = parser.parse_args()

    with Robot() as robot:
        if args.command == "distance":
            print(f"{robot.distance()} cm")
        elif args.command == "pan":
            robot.pan(args.angle)
        elif args.command in DIRECTIONS:
            done = robot.drive(args.command, args.speed, args.ms)
            print("done" if done else f"stopped: something within {STOP_CM} cm, or no distance reading")


if __name__ == "__main__":
    main()
