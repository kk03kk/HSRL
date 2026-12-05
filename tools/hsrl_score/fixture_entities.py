"""Allocate an ID in a serialized game using the engine's Game::alloc_eid convention."""


def allocate_entity(state):
    state["next_eid"] += 1
    return state["next_eid"]
