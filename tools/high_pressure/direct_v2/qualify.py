"""Run a previously trained endpoint on the same Direct v2 selection panel as the new chain."""

import subprocess
import sys
from pathlib import Path

from panel import analyze, check, d, mask, n, out, plan, read, reference, save, sha, v


def verify(folder, *files):
    subprocess.run(["sha256sum", "--quiet", "-c", *files], cwd=folder, check=True)


def prepare(target):
    template = v / "runnersC/bridge"
    verify(template, "inputs.sha256", "static.sha256")
    assert target in (n / "s2", n / "sRelay14")
    for path in (reference, target):
        verify(path, "static.sha256", "inputs.sha256", "continuation.sha256")
    seeds = v / "package/selection.json"
    selected = read(seeds)
    assert len(set(selected)) == len(selected) == 3000
    assert len({mask(seed, 10) for seed in selected}) == 252
    assert not set(selected).intersection(
        read(v / "package/final.json") + read(v / "package/control.json")
    )
    origin, parent = check(reference)
    assert origin["iteration"] == 45063
    assert parent["sha256"] == "d29160ac0f2f78455c15383997f4ca38a5fd50186ecdba316c4aec78107e7789"
    endpoint, policy = check(target)
    if target == n / "s2":
        assert endpoint["iteration"] == 44082
        assert (
            endpoint["checkpoint_sha256"] == read(reference / "continuation.json")["parent_sha256"]
        )
    else:
        audit = n / "relayAudit14"
        verify(audit, "frozen.sha256", "receipts.sha256")
        health = read(audit / "checked.json")["end"]
        assert health["checkpoint_sha256"] == endpoint["checkpoint_sha256"]
        assert health["policy_sha256"] == policy["sha256"]
        assert read(target / "continuation.json")["parent_sha256"] == origin["checkpoint_sha256"]
    out.mkdir()
    for side, weights, model in (("a", origin, parent), ("b", endpoint, policy)):
        release = read(template / "release.json")
        a = release["arena"]
        assert a == read(v / "package/bridge/arena.json") and a["replay_seats"] == 7
        assert a["engine"] == "6f6f0c7fbe9ea8aa"
        assert (
            release["evaluation"]["course_size"]
            == release["training"]["lobby_course"]["size"]
            == 10
        )
        assert read(v / "package/bridge/pools/manifest.json")["origin_overlap"] == 0
        assert release["evaluation"]["seeds"] == str(seeds)
        assert release["evaluation"]["seeds_sha256"] == sha(seeds)
        loader = n.parent / "tier" / release["policy"]["loader_dir"] / "train.py"
        assert "def same_state(" in loader.read_text()
        release.update(weights, purpose="Direct v2 selection against 45063")
        release["policy"].update(model)
        save(out / (side + ".json"), release)

    # Reuse the fixed reference only for identical, validated, unreplaced seeds.
    other = v / "qualOld"
    if target == n / "sRelay14" and (other / "receipts.sha256").is_file():
        verify(other, "frozen.sha256", "receipts.sha256")
        prior = other / "scores"
        if read(prior / "paired.json") == selected and read(prior / "a.json") == read(
            out / "a.json"
        ):
            (out / "cachea").symlink_to(prior / "a", target_is_directory=True)
    print("READY", endpoint["iteration"], policy["sha256"], (out / "cachea").exists(), flush=True)


if __name__ == "__main__":
    target = Path(plan["target"])
    if sys.argv[1] == "setup":
        prepare(target)
    elif sys.argv[1] == "audit":
        result = analyze(
            out, d / "guides", read(reference / "endpoint.json"), read(target / "endpoint.json")
        )
        result["target"] = str(target)
        save(d / "results.json", result)
        print(
            "QUALIFIED_PANEL", result["candidate"], result["ranks"], result["all"]["gain"]["delta"]
        )
    else:
        raise ValueError(sys.argv[1])
