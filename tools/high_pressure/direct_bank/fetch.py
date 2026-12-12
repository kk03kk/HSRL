from pathlib import Path
import json, os, urllib.request, uuid, concurrent.futures, gzip

F = Path(os.environ["F"])
Path("fresh").mkdir(exist_ok=True)


def download(r):
    rid = str(uuid.UUID(r["reviewId"]))
    dest = Path("fresh") / (rid + ".stats")
    if (F / "raw_stats" / dest.name).exists() or dest.exists():
        return 0
    try:
        data = urllib.request.urlopen(
            urllib.request.Request(
                "https://bgs-post-match-stats.firestoneapp.com/" + rid + ".gz.json",
                headers={"User-Agent": "hsrl-refresh/1"},
            ),
            timeout=25,
        ).read()
        assert json.loads(gzip.decompress(data) if data[0] == 31 else data)["faceOffs"]
        dest.write_bytes(data)
        return 1
    except Exception as e:
        print(type(e).__name__, getattr(e, "code", 0))
        return 0


print(
    "new", sum(concurrent.futures.ThreadPoolExecutor(4).map(download, json.load(open("feed.json"))))
)
