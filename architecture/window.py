"""Extract a bounded Lackey window. Only the traced subprocess is stopped."""

import gzip
import re
import subprocess
import sys
from pathlib import Path

binary, panel, out = sys.argv[1:]
symbols = subprocess.check_output(["nm", binary], text=True)
start = int(re.search(r"^([0-9a-f]+) [tT] .*3obs11append_view$", symbols, re.MULTILINE)[1], 16)
entry = int(
    re.search(
        r"Entry point address:\s+(0x\w+)",
        subprocess.check_output(["readelf", "-h", binary], text=True),
    )[1],
    16,
)
# Verify the Valgrind PIE mapping against the binary entry instruction.
bias = 0x108000
marker = f"I  {start + bias:08x},".encode()
check = f"I  {entry + bias:08x},".encode()
print(panel, hex(entry), marker, flush=True)
proc = subprocess.Popen(
    [
        "valgrind",
        "--tool=lackey",
        "--trace-mem=yes",
        "--log-fd=1",
        binary,
        panel,
        "0",
        "1",
        "1",
        "time",
    ],
    stdout=subprocess.PIPE,
)
try:
    tail = b""
    entered = False
    while data := proc.stdout.read(1024 * 1024):
        chunk = tail + data
        entered |= check in chunk
        if marker in chunk:
            if not entered:
                raise ValueError("PIE mapping mismatch")
            data = chunk[chunk.index(marker) :] + proc.stdout.read(96 * 1024 * 1024)
            if data.count(marker) < 2:
                raise ValueError("incomplete observation stream")
            proc.kill()
            with gzip.open(Path(out), "xb", compresslevel=1) as f:
                f.write(data[: data.rindex(b"\n") + 1])
            print(len(data), data.count(marker), flush=True)
            break
        tail = chunk[-32:]
    else:
        raise RuntimeError("no observation marker")
finally:
    if proc.poll() is None:
        proc.kill()
    proc.wait()
