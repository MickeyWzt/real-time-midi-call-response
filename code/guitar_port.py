"""Names used by the guitar bridge and the studio's MIDI router."""

import re


GUITAR_PORT = "MFP Guitar"
# WinMM adds a device index, ALSA adds client:port, and CoreMIDI can name the IAC driver.
_PORT = re.compile(r"(?:[^:]+:\s*)?(?:IAC Driver\s+)?MFP Guitar(?:\s+\d+(?::\d+)?)?", re.I)


def is_guitar_port(name):
    return bool(name and _PORT.fullmatch(name.strip()))


def response_outputs(names):
    return [name for name in names if not is_guitar_port(name)]
