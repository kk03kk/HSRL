import concurrent.futures
import gzip
import json
import os
import urllib.request
import uuid
from pathlib import Path

F = Path(os.environ["F"])


def download(r):
    rid = str(uuid.UUID(r["reviewId"]))
    dest = Path("fresh") / (rid + ".stats")
    if (F / "raw_stats" / dest.name).exists() or dest.exists():
        return 0
    try:
        with urllib.request.urlopen(
            urllib.request.Request(
                "https://bgs-post-match-stats.firestoneapp.com/" + rid + ".gz.json",
                headers={"User-Agent": "hsrl-refresh/1"},
            ),
            timeout=25,
        ) as response:
            data = response.read()
        assert json.loads(gzip.decompress(data) if data[0] == 31 else data)["faceOffs"]
        dest.write_bytes(data)
        return 1
    except (OSError, ValueError, KeyError, EOFError) as e:
        print(type(e).__name__, getattr(e, "code", 0))
        return 0


with concurrent.futures.ThreadPoolExecutor(4) as pool:
    print("new", sum(pool.map(download, json.loads(Path("feed.json").read_bytes()))))
