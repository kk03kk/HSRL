"""Versioned live action budgets, separate from the server legal mask."""
from dataclasses import dataclass

PEER_R1 = 'peer-r1'
PLAYER150 = 'player150'
V24_NATIVE = 'v24-native'


@dataclass(frozen=True)
class ActionProfile:
    actions: int
    moves: int
    freezes: int | None
    repeat_move: int | None


PROFILES = {
    '37.2-hsrl': ActionProfile(100, 0, None, None),
    None: ActionProfile(80, 5, None, 2),
    PEER_R1: ActionProfile(300, 10, 3, None),
    PLAYER150: ActionProfile(150, 3, 2, None),
    V24_NATIVE: ActionProfile(100, 0, 10, None),
}


def peer_actions(snapshot):
    return snapshot.get('action_profile') in (PEER_R1, PLAYER150, V24_NATIVE, '37.2-hsrl')


def shop_freeze_state(shop):
    return [(card['entity_id'], str(card.get('tags', {}).get('FROZEN', '0')) == '1') for card in shop]


def hsrl_can_freeze(shop, previous):
    current = shop_freeze_state(shop)
    if not current:
        return False
    next_frozen = not all(frozen for _, frozen in current)
    return [(entity, next_frozen) for entity, _ in current] != [tuple(slot) for slot in previous]
