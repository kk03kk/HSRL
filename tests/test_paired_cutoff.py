import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from tools.high_pressure.direct_v2.paired_run import main, replacement


def failure(seed, count=2):
    return RuntimeError(
        f"seed {seed} seat {seed % 8} turn 16: invalid terminal game; turn_limit=false "
        f"combat_truncations={count} recruit_truncations=0 placements=[1, 2, 3, 4, 5, 6, 7, 8]"
    )


def mask(seed, size):
    assert size == 10
    return seed % 13


@pytest.mark.parametrize("count", [1, 2, 12])
def test_repeated_cutoff_keeps_seat_and_lobby(count):
    seeds = list(range(3000))
    for attempt in range(2):
        index, new = replacement(failure(seeds[2379], count), seeds, 0, 47, attempt, mask)
        assert index == 2379 and new not in seeds
        assert new % 8 == 3 and mask(new, 10) == mask(2379, 10)
        seeds[index] = new


def test_reject_unrelated_errors():
    seeds = list(range(3000))
    for old, new in [("combat_truncations=2", "combat_truncations=0"),
                     ("recruit_truncations=0", "recruit_truncations=1"),
                     ("limit=false", "limit=true"), ("7, 8]", "7, 7]")]:
        with pytest.raises(RuntimeError):
            replacement(RuntimeError(str(failure(3)).replace(old, new)), seeds, 0, 0, 0, mask)
    with pytest.raises(ValueError):
        replacement(failure(51), seeds, 0, 0, 0, mask)


def test_reference_failure_replays_both_arms(tmp_path, monkeypatch):
    reads = lambda f: json.loads(f.read_bytes())
    digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps(list(range(3000))))
    for k in "ab":
        (tmp_path / f"{k}.json").write_text(json.dumps(dict(
            artifacts="", evaluation=dict(seeds=str(seeds), seeds_sha256=digest(seeds)),
            arena={}, policy=dict(path=str(seeds), sha256=digest(seeds)))))
    calls = []

    def evaluate(args):
        start = json.loads((args.release.parent / "seeds.json").read_text())[3]
        calls.append((args.output.name, start))
        if calls[-1] == ("a", 3):
            raise failure(3)

    monkeypatch.setitem(sys.modules, "evaluate_v3", SimpleNamespace(
        digest=digest, evaluate=evaluate, read=reads, finish_panel=None))
    monkeypatch.setitem(sys.modules, "lobby_course", SimpleNamespace(mask=mask))
    monkeypatch.setitem(sys.modules, "paired_lobby", SimpleNamespace(compare=None, load_panel=None))
    for k, v in dict(X=str(tmp_path), N=str(tmp_path), SLURM_PROCID="0", LANES="60").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    main(tmp_path, False)
    result = reads(tmp_path / "0.ok")
    new = result["seeds"][3]
    assert calls == [("b", 3), ("a", 3), ("b", new), ("a", new)]
    assert result["log"] == [["a", 3, new]]
    assert all("raw-0-1" in path for path in result["paths"].values())
