"""Listen for "<name> follow / find me / stop / dance / shake" on the Mac's default microphone, offline."""

import json
import os
import queue
import re
import tempfile

import sounddevice
import vosk

MODEL_NAME = "vosk-model-small-en-us-0.15"
# "follow" already marks the first person it sees and scans if there is nobody, so "find me" is the same.
COMMANDS = {"follow": "follow", "find me": "follow", "stop": "stop", "dance": "dance", "shake": "shake"}
# The robot's name, said before every command. Change it here, or run with PET_NAME=robert.
NAME = os.environ.get("PET_NAME", "dudu").strip().lower()
# Other ways the recognizer writes a name it hears. Add yours if it mishears your robot's name.
SOUNDS_LIKE = {"dudu": ("due due", "doo doo", "do do")}
NAMES = (NAME, *SOUNDS_LIKE.get(NAME, ()))
SILENT_S = 5


def parse(text, names=NAMES):
    """The command in a recognized phrase, or None."""
    name = f"(?:{'|'.join(map(re.escape, names))})"
    if re.search(rf"\b{name} stop\b", text):  # stop counts even in the middle of other speech
        return "stop"
    match = re.fullmatch(rf"{name} ({'|'.join(COMMANDS)})", text)
    return match and COMMANDS[match[1]]


def missing_words(model, grammar):
    """Words of the grammar the model cannot hear. Vosk drops them silently, reporting them only in its log."""
    with tempfile.TemporaryFile() as log:
        saved = os.dup(2)  # the log goes straight to the C stderr, so capture that
        os.dup2(log.fileno(), 2)
        vosk.SetLogLevel(0)
        try:
            vosk.KaldiRecognizer(model, 16000, grammar)
        finally:
            vosk.SetLogLevel(-1)
            os.dup2(saved, 2)
            os.close(saved)
        log.seek(0)
        return re.findall(r"missing in vocabulary: '([^']+)'", log.read().decode(errors="replace"))


def recognizer(rate, names=NAMES):
    vosk.SetLogLevel(-1)
    model = vosk.Model(model_name=MODEL_NAME)
    grammar = json.dumps([*(f"{name} {command}" for name in names for command in COMMANDS), "[unk]"])
    if missing := missing_words(model, grammar):
        raise ValueError(f"the speech model doesn't know {', '.join(dict.fromkeys(missing))}; choose another name")
    return vosk.KaldiRecognizer(model, rate, grammar)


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
            print(f"Voice control is on with {microphone['name']}: say {NAME} follow, find me, stop, dance or shake.")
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
