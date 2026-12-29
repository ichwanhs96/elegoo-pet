# elegoo-pet

Drives an Elegoo Smart Robot Car V4.0 (stock firmware) from a Mac and finds people in its camera video.

How it fits together, with diagrams: [ARCHITECTURE.md](ARCHITECTURE.md).

## Setup

Do this while online. The robot's own Wi-Fi has no internet.

```bash
uv sync
uv run python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')"   # person model
uv run python -c "import voice; voice.recognizer(16000)"                # speech model
```

## Use

Join the robot's `ELEGOO-...` Wi-Fi and close ElegooKit: the robot accepts one controller at a time.

```bash
uv run robot.py distance          # cm, up to 150
uv run robot.py pan 60            # 10 right, 90 center, 170 left
uv run robot.py left --ms 200     # also right, forward, backward
uv run robot.py stop
uv run follow.py                  # follow one person, by mouse or voice
uv run detect.py                  # live video with people marked, q quits
uv run detect.py --distance       # also shows the distance sensor; robot.py can't connect meanwhile
uv run detect.py 0                # same, using a webcam
```

In `follow.py`:

| Control | Effect |
|---|---|
| Click a person | Follow them |
| Click empty space, or "dudu stop" | Stop |
| "dudu follow" or "dudu find me" | Mark and follow the first person it sees |
| "dudu dance" | Rock forward and back |
| "dudu shake" | Turn the camera left and right |

"dudu" is the robot's name. To give yours another one, change `NAME` at the top of `voice.py`,
or set it for one run:

```bash
PET_NAME=robert uv run follow.py     # then say "robert follow"
```

The name must be a word the offline speech model knows; if it isn't, voice control says so and
turns off while mouse control keeps working. Common names and English words are fine.
| q | Quit |

If it loses the person, it turns once around on the spot to look for them,
starting the way they were walking, or else the side they were last on. It pauses when it
sees someone and compares their clothes with every look it remembers from following:
0.7 or better is them, 0.4 or better is accepted if they are alone, less is someone else.
Voice works offline and uses the Mac's default input when the program starts; it prints that
microphone's name. Pick a different one under System Settings > Sound > Input, then restart.

From Python:

```python
from robot import Robot

with Robot() as robot:
    robot.pan(90)
    if robot.distance() > 50:
        robot.drive("forward", speed=100, ms=500)
```

## Safety

- Every move is timed by the robot itself, 2 seconds at most.
- `forward` centers the head, then refuses or stops if something is within 15 cm.
- `follow.py` backs up when something is closer than 15 cm, without seeing what is behind it.
- Other directions have no sensor. Nothing detects table edges or stairs, so test on the floor.

## Test

```bash
uv run python -m unittest
```

If the connection fails with "No route to host", allow your terminal under
System Settings > Privacy & Security > Local Network.
