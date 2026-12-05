"""Regression for the v6 T100 failure during PPO round 1884."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hsrl_score"))
from rollout_retry import sample_with_turn_limit_replacement, spare_seed_range


TRAINING_START = 3722587411501000000
BATCH_START = 3722587411501482048
FAILED_SEED = 3722587411501482179
GAMES = 256
SPARE_START, SPARE_END = spare_seed_range(TRAINING_START, BATCH_START + 10_000)


def failure(seed=FAILED_SEED, *, truncations=0):
    return RuntimeError(
        f"seed {seed} seat 3 turn 100: invalid terminal game; turn_limit=true "
        f"combat_truncations={truncations} recruit_truncations=0 placements=[1, 2, 3, 4, 5, 6, 7, 8]"
    )


def replay(collect, capture_rng=lambda: None, restore_rng=lambda _: None):
    return sample_with_turn_limit_replacement(
        collect, BATCH_START, GAMES, TRAINING_START, SPARE_START, capture_rng, restore_rng,
    )


def test_t100_replaced_and_repeated_failure_does_not_reuse_seed():
    initial_rng = (123, 456)
    rng = initial_rng
    tried = []
    index = FAILED_SEED - BATCH_START

    def restore(saved):
        nonlocal rng
        rng = saved

    def collect(groups, attempt):
        nonlocal rng
        assert rng == initial_rng
        rng = (321, 654)
        assert attempt == len(tried)
        assert (groups is None) == (attempt == 0)
        seeds = tuple(groups[0]) if groups else tuple(range(BATCH_START, BATCH_START + GAMES))
        tried.append(seeds)
        if attempt < 2:
            raise failure(seeds[index])
        return seeds, {"terminal_events": len(seeds), "seed_range": [BATCH_START, BATCH_START + GAMES]}

    batch, stats = replay(collect, lambda: rng, restore)
    assert rng == (321, 654)
    assert batch == tried[-1]
    assert stats["terminal_events"] == GAMES
    assert stats["seed_range"] == [BATCH_START, BATCH_START + GAMES]
    replacement_seeds = [seeds[index] for seeds in tried[1:]]
    assert len(set(replacement_seeds)) == 2
    for seeds in tried[1:]:
        assert seeds[:index] == tried[0][:index] and seeds[index + 1:] == tried[0][index + 1:]
        assert SPARE_START <= seeds[index] < SPARE_END and seeds[index] % 8 == FAILED_SEED % 8
    assert stats["turn_limit_replacements"] == [
        dict(logical_seed=FAILED_SEED, rejected_seed=FAILED_SEED, replacement_seed=replacement_seeds[0]),
        dict(logical_seed=FAILED_SEED, rejected_seed=replacement_seeds[0], replacement_seed=replacement_seeds[1]),
    ]


def test_clean_batch_preserves_default_seed_path():
    def collect(groups, attempt):
        assert groups is None and attempt == 0
        return "batch", {}

    assert replay(collect) == ("batch", {"turn_limit_replacements": []})


@pytest.mark.parametrize("error", [failure(truncations=1), failure(BATCH_START - 1), RuntimeError("bad action")])
def test_other_failures_are_not_retried(error):
    def collect(groups, attempt):
        assert groups is None and attempt == 0
        raise error

    with pytest.raises(RuntimeError) as caught:
        replay(collect)
    assert caught.value is error


def test_persistent_t100_is_bounded():
    attempts = []

    def collect(groups, attempt):
        attempts.append(attempt)
        seed = groups[0][FAILED_SEED - BATCH_START] if groups else FAILED_SEED
        raise failure(seed)

    with pytest.raises(RuntimeError, match="turn_limit=true"):
        replay(collect)
    assert attempts == [0, 1, 2, 3, 4]
