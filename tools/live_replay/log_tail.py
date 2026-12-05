"""Read complete UTF-8 lines and detect a replaced or rewritten client log."""

from datetime import datetime, timedelta
import os
import re


LOG_CLOCK = re.compile(r"^[DIWE] (\d\d):(\d\d):(\d\d)\.(\d+) ")


def event_time(line, anchor):
    match = LOG_CLOCK.match(line)
    if match is None:
        return None
    h, m, s = (int(value) for value in match.groups()[:3])
    if h > 23 or m > 59 or s > 59:
        return None
    us = int(match[4][:6].ljust(6, "0"))
    base = datetime.fromtimestamp(anchor).replace(hour=h, minute=m, second=s, microsecond=us)
    candidates = ((base + timedelta(days=day)).timestamp() for day in (-1, 0, 1))
    return min(candidates, key=lambda timestamp: abs(timestamp - anchor))


class Tail:
    def __init__(self, path):
        self.path = path
        self.identity = None
        self.offset = 0
        self.pending = b""
        self.anchor = b""
        self.prefix = b""
        self.mtime_ns = None

    def poll(self, read_bytes):
        with self.path.open("rb") as stream:
            start = os.fstat(stream.fileno())
            identity = (start.st_dev, start.st_ino)
            reset = (self.identity != identity or start.st_size < self.offset
                     or (start.st_size == self.offset and start.st_mtime_ns != self.mtime_ns))
            if not reset and self.prefix:
                reset = stream.read(len(self.prefix)) != self.prefix
            if not reset and self.anchor:
                stream.seek(self.offset - len(self.anchor))
                reset = stream.read(len(self.anchor)) != self.anchor
            offset = 0 if reset else self.offset
            pending = b"" if reset else self.pending
            stream.seek(offset)
            chunk = stream.read(read_bytes)
            stop = os.fstat(stream.fileno())
        latest = self.path.stat()
        rows = (pending + chunk).split(b"\n")
        pending = rows.pop()
        lines = [raw.decode("utf-8-sig").rstrip("\r") for raw in rows]
        self.identity = identity
        self.offset = offset + len(chunk)
        self.pending = pending
        prefix = b"" if reset else self.prefix
        self.prefix = prefix + chunk[:1024 - len(prefix)]
        self.anchor = ((b"" if reset else self.anchor) + chunk)[-64:]
        self.mtime_ns = stop.st_mtime_ns
        same_file = ((latest.st_dev, latest.st_ino) == identity and latest.st_size == stop.st_size
                     and latest.st_mtime_ns == stop.st_mtime_ns)
        return reset, lines, same_file and self.offset == latest.st_size and not pending, latest.st_mtime
