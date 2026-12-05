"""Build the 258741 simulator and desktop catalog from the audited release identity export."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE = "https://us.forums.blizzard.com/en/hearthstone/t/bans-what-and-where/151289"
INPUT_SHA = "82444cab09a8e8eb8be134afa3f3f65ce44e6f7e43c59492a8983fa90fd439fd"


def build(source, dest):
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != INPUT_SHA:
        raise ValueError("Expected the audited 258741 catalog with the verified U'cha aliases")
    release = json.loads(payload)
    cards = release["cards"]
    index = {card["id"]:card for card in cards}
    assert len(cards) == len(index) == 4288
    # Unbanned at launch. This is a Tier 7 reward, outside normal Tier 1-6 rolls.
    index["BG34_320"]["pools"] = ["tier7"]
    # No ordinary solo pool tag in either pinned launch XML. Instructions on
    # the card and identities remain available to explicit generation effects.
    for card in ("BG34_171", "BG34_682"):
        index[card]["pools"].remove("minion")
        index[card]["pool_tag"] = 0
    for card in ("BG34_HeroPowerSpell_017","PRE15_136304"):
        index[card]["pools"].remove("timewarp")
    meta = dict(release["meta"], client_version="37.2.0.258741", server_patch="37.2-hsrl",
                release_identity_sha256=INPUT_SHA, server_update="2026-12-01", server_source=SOURCE)
    rows = [json.dumps(card, ensure_ascii=False, separators=(",",":")) for card in cards]
    text = '{"meta":' + json.dumps(meta,ensure_ascii=False) + ',"cards":[\n' + ",\n".join(rows)
    text += '\n],"aliases":' + json.dumps(release["aliases"],ensure_ascii=False,sort_keys=True) + '}\n'
    dest.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("audited_catalog", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    build(args.audited_catalog, args.output)
