"""Names used by the guitar bridge and the studio's MIDI router."""

import re


GUITAR_PORT = "MFP Guitar"
GUITAR_REPLY = "MFP Guitar Reply"
# WinMM adds a device index, ALSA adds client:port, and CoreMIDI can name the IAC driver.
def _port_pattern(label):
    return re.compile(r"(?:[^:]+:\s*)?(?:IAC Driver\s+)?" + re.escape(label) + r"(?:\s+\d+(?::\d+)?)?", re.I)


_PORT = _port_pattern(GUITAR_PORT)
_REPLY = _port_pattern(GUITAR_REPLY)


def is_guitar_port(name):
    return bool(name and _PORT.fullmatch(name.strip()))


def is_guitar_reply(name):
    return bool(name and _REPLY.fullmatch(name.strip()))


def guitar_reply_port(names):
    matches = [name for name in names if is_guitar_reply(name)]
    return matches[0] if len(matches) == 1 else None


def response_outputs(names, *, include_reply=False):
    return [name for name in names if not is_guitar_port(name) and (include_reply or not is_guitar_reply(name))]
