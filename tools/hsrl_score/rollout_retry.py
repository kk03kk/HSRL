"""Replace safety-capped games in training while preserving natural terminal rewards."""

import re


_TURN_LIMIT = re.compile(
    r"seed (\d+) seat [0-7] turn 100: invalid terminal game; "
    r"turn_limit=true combat_truncations=0 recruit_truncations=0 "
    r"placements=\[1, 2, 3, 4, 5, 6, 7, 8\]"
)
_MAX_REPLACEMENTS = 4
_SPARE_OFFSET = 1_000_000_000_000


def spare_seed_range(training_start, training_end):
    """Reserve disjoint blocks for each scheduled training seed and its spares."""
    first = (training_start + _SPARE_OFFSET + 7) // 8 * 8
    end = first + (training_end - training_start) * _MAX_REPLACEMENTS * 8
    if not 0 <= training_start < training_end <= first < end <= 2**64:
        raise ValueError("Invalid PPO replacement seed range")
    return first, end


def sample_with_turn_limit_replacement(
    collect, first_seed, n_games, training_start, spare_start, capture_rng, restore_rng,
):
    """Replay the rejected batch with one changed seed and the original RNG state."""
    original_rng = capture_rng()
    actual_seeds = list(range(first_seed, first_seed + n_games))
    replacements = []
    while True:
        try:
            batch, metrics = collect([actual_seeds] if replacements else None, len(replacements))
        except RuntimeError as exc:
            match = _TURN_LIMIT.fullmatch(str(exc))
            if match is None or len(replacements) == _MAX_REPLACEMENTS:
                raise
            rejected = int(match[1])
            if rejected not in actual_seeds:
                raise
            index = actual_seeds.index(rejected)
            logical = first_seed + index
            attempt = sum(row["logical_seed"] == logical for row in replacements)
            offset = (logical - training_start) * _MAX_REPLACEMENTS + attempt
            replacement = spare_start + offset * 8 + logical % 8
            actual_seeds[index] = replacement
            replacements.append(dict(logical_seed=logical, rejected_seed=rejected, replacement_seed=replacement))
            restore_rng(original_rng)
        else:
            metrics["turn_limit_replacements"] = replacements
            return batch, metrics
