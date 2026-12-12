"""Replace safety-capped games in training while preserving natural terminal rewards."""

import re


_TURN_LIMIT = re.compile(
    r"seed (\d+) seat [0-7] turn 100: invalid terminal game; "
    r"turn_limit=true combat_truncations=0 recruit_truncations=0 "
    r"placements=\[1, 2, 3, 4, 5, 6, 7, 8\]"
)
_COMBAT_CUTOFF = re.compile(
    r"seed (\d+) seat ([0-7]) turn ([1-9]\d{0,2}): invalid terminal game; "
    r"turn_limit=false combat_truncations=1 recruit_truncations=0 "
    r"placements=\[([0-8](?:, [0-8]){7})\]"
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
    *, allow_combat_cutoff=False,
):
    """Replay the rejected batch with one changed seed and the original RNG state."""
    original_rng = capture_rng()
    actual_seeds = list(range(first_seed, first_seed + n_games))
    replacements = []
    combat_replacements = []
    while True:
        try:
            batch, metrics = collect([actual_seeds] if replacements else None, len(replacements))
        except RuntimeError as exc:
            error = str(exc)
            match = _TURN_LIMIT.fullmatch(error)
            combat = _COMBAT_CUTOFF.fullmatch(error) if match is None and allow_combat_cutoff else None
            if combat is not None:
                placements = [int(value) for value in combat[4].split(", ")]
                alive = placements.count(0)
                expected = [0] * alive + list(range(alive + 1, 9))
                if (int(combat[1]) % 8 != int(combat[2]) or not 1 <= int(combat[3]) <= 100
                        or alive not in (0, 2, 3, 4, 5, 6, 7) or placements != expected):
                    raise
            if (match is None and combat is None) or len(replacements) == _MAX_REPLACEMENTS:
                raise
            rejected = int((match or combat)[1])
            if rejected not in actual_seeds:
                raise
            index = actual_seeds.index(rejected)
            logical = first_seed + index
            attempt = sum(row["logical_seed"] == logical for row in replacements)
            offset = (logical - training_start) * _MAX_REPLACEMENTS + attempt
            replacement = spare_start + offset * 8 + logical % 8
            actual_seeds[index] = replacement
            replacements.append(dict(logical_seed=logical, rejected_seed=rejected, replacement_seed=replacement))
            if combat is not None:
                combat_replacements.append(dict(**replacements[-1], turn=int(combat[3]), seat=int(combat[2])))
            restore_rng(original_rng)
        else:
            rejected_in_combat = {row["rejected_seed"] for row in combat_replacements}
            metrics["turn_limit_replacements"] = [
                row for row in replacements if row["rejected_seed"] not in rejected_in_combat
            ]
            if allow_combat_cutoff:
                metrics["combat_cutoff_replacements"] = combat_replacements
            return batch, metrics
