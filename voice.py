"""Listen for "dudu follow / find me / stop / dance / shake" on the Mac's default microphone, offline."""

import json
import queue
import re

import sounddevice
import vosk

MODEL_NAME = "vosk-model-small-en-us-0.15"
# "follow" already marks the first person it sees and scans if there is nobody, so "find me" is the same.
COMMANDS = {"follow": "follow", "find me": "follow", "stop": "stop", "dance": "dance", "shake": "shake"}
NAMES = ("dudu", "due due", "doo doo", "do do")  # how the recognizer spells the robot's name
SILENT_S = 5


def parse(text):
    """The command in a recognized phrase, or None."""
    name = f"(?:{'|'.join(NAMES)})"
    if re.search(rf"\b{name} stop\b", text):  # stop counts even in the middle of other speech
        return "stop"
    match = re.fullmatch(rf"{name} ({'|'.join(COMMANDS)})", text)
    return match and COMMANDS[match[1]]


def recognizer(rate):
    vosk.SetLogLevel(-1)
    phrases = [f"{name} {command}" for name in NAMES for command in COMMANDS]
    return vosk.KaldiRecognizer(vosk.Model(model_name=MODEL_NAME), rate, json.dumps([*phrases, "[unk]"]))


def listen(on_command):
    """Call on_command(word) for every command heard. Runs forever, so use a thread."""
    try:
        microphone = sounddevice.query_devices(kind="input")
        rate = int(microphone["default_samplerate"])
        recognize = recognizer(rate)
        audio = queue.Queue()
        with sounddevice.RawInputStream(
            samplerate=rate, blocksize=rate // 10, dtype="int16", channels=1,
            callback=lambda data, *_: audio.put(bytes(data)),
        ):
            print(f"Voice control is on with {microphone['name']}: say dudu follow, find me, stop, dance or shake.")
            blocks, heard_sound = 0, False
            while True:
                data = audio.get()
                blocks += 1
                heard_sound = heard_sound or any(data)
                if blocks == SILENT_S * 10 and not heard_sound:
                    print("The microphone is silent. Allow your terminal under Privacy & Security > Microphone.")
                if recognize.AcceptWaveform(data):
                    text = json.loads(recognize.Result())["text"]
                    command = parse(text)
                    if command:
                        print(f"Heard: {text}")
                        on_command(command)
    except Exception as error:  # the robot must stay controllable by mouse without a microphone
        print(f"Voice control is off: {error}")


if __name__ == "__main__":
    listen(lambda command: None)
