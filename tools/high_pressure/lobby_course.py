"""Frozen HSRL lobby draw. Mask 16 is Mech. 'seven' in the arena names replay seats."""
from collections import Counter
import hashlib
from itertools import combinations
from pathlib import Path
from random import Random

ALLOWED = {9: 0x3ff & ~16, 10: 0x3ff}
OPTIONS = {size: tuple(sum(c) for c in combinations(
    [1 << i for i in range(10) if bits & (1 << i)], 5)) for size, bits in ALLOWED.items()}
DEFAULT = 9
SALT = 0x37_02_51


def contract(size=DEFAULT):
    if size not in ALLOWED:
        raise ValueError("Only 9 (without Mech) and 10 (all tribes) are supported")
    return dict(scheme="fixed-pool-v4", size=size, allowed=ALLOWED[size], draw=5, salt=SALT)


CONTRACT = contract()


def mask(seed, size=DEFAULT):
    if size not in OPTIONS:
        raise ValueError("Unsupported lobby pool")
    return Random(int(seed) ^ SALT).choice(OPTIONS[size])


def selected(seed, logical_seeds=None, size=DEFAULT):
    # Spare games draw from exactly the same pool as all other games.
    return size, mask(seed, size)


def verify_rows(rows, logical_seeds=None, size=DEFAULT):
    counts = Counter()
    for row in rows:
        expected = mask(row["seed"], size)
        if row["lobby"] != expected or expected.bit_count() != 5 or expected & ~ALLOWED[size]:
            raise ValueError("Lobby disagrees with registered draw")
        counts[str(expected)] += 1
    return {str(size): sum(counts.values())}, dict(counts)


def registered_size(release):
    """Check both sides before creating an arena. Historical releases stay replayable."""
    panel = release["evaluation"]
    training = release.get("training", {})
    spec = training.get("lobby_course")
    if spec is None and "course_size" not in panel and "reference_power" not in release["arena"]:
        return None
    size = panel.get("course_size")
    if (type(size) is not int or spec != contract(size) or "fixed_lobby" in panel
            or panel.get("lobbies") != len(OPTIONS[size])):
        raise ValueError("Conflicting training and evaluation lobby contracts")
    source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != training["course_sha256"]:
        raise ValueError("Lobby sampler differs from the registered source")
    return size

