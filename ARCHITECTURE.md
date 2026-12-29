# Architecture

Dudu is an Elegoo Smart Robot Car V4.0 running its stock firmware. (The name is a setting:
`NAME` in `voice.py`, or `PET_NAME` when running.) All the thinking
happens on a Mac: the robot only streams video and obeys simple timed commands.

## Hardware and network

The robot makes its own Wi-Fi. The Mac joins it over Wi-Fi and stays online through
Ethernet, so models can still be downloaded.

```mermaid
flowchart LR
    subgraph Mac["Mac mini"]
        direction TB
        Mic["Microphone"]
        App["follow.py"]
        Screen["Video window<br/>(mouse clicks)"]
    end

    subgraph Car["Robot car"]
        direction TB
        ESP["ESP32 camera board<br/>Wi-Fi access point 192.168.4.1"]
        Uno["Arduino Uno<br/>stock firmware"]
        Motors["4 wheel motors"]
        Servo["Head servo"]
        Sonar["Ultrasonic sensor"]
        ESP -- "JSON over serial, 9600 baud" --> Uno
        Uno --> Motors
        Uno --> Servo
        Sonar --> Uno
    end

    Internet(("Internet")) -- Ethernet --> Mac
    ESP -- "port 81: MJPEG video, 800x600" --> App
    App <-- "port 100: TCP JSON commands<br/>and heartbeat" --> ESP
    Mic --> App
    App <--> Screen
```

| Port | Use |
|---|---|
| 81 | Live video, about 17-21 frames a second, about 0.25 s behind |
| 100 | Commands, one client at a time. The robot sends `{Heartbeat}` and stops if it is not echoed within about 4 s |

## Code

```mermaid
flowchart TD
    follow["follow.py<br/>main program: Pet, Target, clothes match"]
    detect["detect.py<br/>stream address, model, drawing helpers"]
    robot["robot.py<br/>Robot client: drive, pan, distance, stop"]
    voice["voice.py<br/>offline speech commands"]
    tracker["tracker.yaml<br/>BoT-SORT settings"]
    yolo[["Ultralytics YOLO26n"]]
    vosk[["Vosk small English model"]]
    cv[["OpenCV window"]]

    follow --> detect
    follow --> robot
    follow --> voice
    follow --> tracker
    detect --> yolo
    detect --> cv
    detect --> robot
    voice --> vosk
```

| File | What it does |
|---|---|
| `robot.py` | Talks to the robot over TCP. Answers heartbeats in a background thread. Every move is timed by the robot itself, and `forward` refuses to drive within 15 cm of something. Also a command line tool. |
| `detect.py` | Finds people in the video and draws the overlay. Runs alone as a viewer, optionally with the distance sensor. |
| `voice.py` | Listens on the default microphone with a fixed list of phrases, so random speech rarely matches. Holds the pet's name, and refuses a name the speech model cannot hear. |
| `follow.py` | The pet. Each video frame it reads commands, picks the target, decides a move and draws the result. |
| `test_robot.py` | Unit tests with a fake robot server and fake people, no hardware needed. |

## One video frame

`follow.py` runs one loop, once per frame. Voice runs in its own thread and hands
commands over through a queue, so speech never holds up the video.

```mermaid
sequenceDiagram
    participant Cam as Robot camera
    participant YOLO as YOLO + BoT-SORT
    participant Pet as Pet.tick
    participant Voice as Voice thread
    participant Bot as Robot (TCP)
    participant Win as Video window

    Cam->>YOLO: newest frame
    YOLO->>Pet: numbered people + faint boxes
    Voice-->>Pet: queued commands (follow, stop, dance, shake)
    Win-->>Pet: last mouse click
    Pet->>Bot: distance?
    Bot-->>Pet: cm
    Pet->>Pet: find target by number, else by clothes
    Pet->>Bot: timed move (400 ms) or stop
    Pet->>Win: frame with boxes, status, distance, action
```

Moves are sent with a 400 ms timer and refreshed every frame. If the program
freezes or the link drops, the robot stops by itself.

## Following

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Following: click a person
    Idle --> Scanning: "dudu follow" and nobody in view
    Idle --> Trick: "dudu dance" / "dudu shake"
    Trick --> Idle: done
    Following --> Waiting: target out of sight
    Waiting --> Following: seen again within 1 s
    Waiting --> Scanning: unseen for 1 s
    Scanning --> Looking: someone in view
    Looking --> Following: same clothes
    Looking --> Scanning: not them
    Scanning --> GaveUp: full turn, nobody (18 s)
    GaveUp --> Following: target walks back into view
    Following --> Idle: "dudu stop" or click empty space
    Scanning --> Idle: "dudu stop"
```

While following, `next_move` turns towards the person until they are near the middle
of the frame, then drives forward until the sensor reads 15 cm. It backs away if
something comes closer than 15 cm, and starts again once the gap grows past 25 cm.

### Who is the target?

The tracker gives each person a number, but numbers change when someone is hidden for
a moment. So Dudu also remembers what the person wears: a colour histogram of the
torso, up to 30 different looks.

```mermaid
flowchart TD
    A["Person boxes from the tracker"] --> B{"Target's number<br/>still in view?"}
    B -- yes --> F["Follow that box"]
    B -- no --> C["Compare each person's clothes<br/>with all remembered looks"]
    C --> D{"Best match"}
    D -- "0.7 or more, and clearly ahead<br/>of the runner-up" --> E["Take over the new number"]
    E --> F
    D -- "0.4 to 0.7, and alone in view<br/>(after a 1 s look)" --> E
    D -- less --> G["Someone else: keep searching"]
    F --> H["Remember this look<br/>if it is new"]
```

In testing, the same person scored above 0.9 and other people below 0.6.

### Searching

When the person has been gone for a second, Dudu turns on the spot for up to one full
turn. It starts the way the person was walking, or else towards the side they were last
seen on. If it passes anyone, it stops for a second to compare clothes before moving on.

## Limits

- No wheel encoders and no gyro in the stock firmware, so the robot cannot tell how
  far it moved. Distance comes from timing (0.3 s at speed 100 is about 10 cm).
- Only the forward direction has a sensor. Nothing detects table edges or stairs.
- The camera board takes one controller at a time, so ElegooKit must be closed.
- Voice uses whichever microphone is the Mac's default when the program starts.
