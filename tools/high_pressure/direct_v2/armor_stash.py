"""Opt-in greedy action selection for the S15 Armor Stash diagnostic.

Use the card table's numeric index of ordinary BG28_500. Never use for PPO
sampling. The caller supplies post-mask logits and the engine's legal mask.
"""


def choose(logits, legal, hand, armor, stash_id, *, play, positions, end):
    """Keep model ordering except voluntary plays that would reduce armor."""
    if stash_id <= 0 or positions <= 0 or len(logits) != len(legal):
        raise ValueError("invalid action or card contract")
    top = int(logits.argmax())
    if not legal[top]:
        raise ValueError("expected masked policy logits")
    if armor <= 5 or not legal[end]:
        return top

    def reduces(action):
        slot = (action - play) // positions
        return 0 <= slot < len(hand) and hand[slot] == stash_id

    if not reduces(top):
        return top
    # Any alternative is ranked by the original logits. End is known legal.
    return max(
        (q for q, ok in enumerate(legal) if ok and not reduces(q)),
        key=logits.__getitem__,
    )
