"""Check each pool hero against the installed 37.2 peer engine, without running PPO."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/live_replay"), str(ROOT / "desktop")]
from hero_selection import HeroLobby, make_view
from observation import encode
from legacy_client.live.actions import bind_actions


def check_opening(game, offer, vocabulary):
    view = json.loads(game.view(0))
    me = view["me"]
    assert offer == [card["id"] for card in me["pending"]["options"]]
    deity = me["deity"]
    deity = (deity["card"]["id"], deity["atk"], deity["hp"]) if deity else None
    lobby = HeroLobby(tuple(view["lobby_races"]), deity, 0, "")
    features, cards = encode(make_view(offer, lobby), vocabulary)
    native_features, native_cards = game.observe(0)
    np.testing.assert_array_equal(features, np.frombuffer(native_features, "<f4"))
    np.testing.assert_array_equal(cards, np.frombuffer(native_cards, "<i4"))
    data = dict(turn=0, hand=[], board=[], shop=[], interaction=dict(choice_type="MULLIGAN", request_id=1),
                choices=[dict(entity_id=i+100, card_type="HERO", card_id=cid, tags={}) for i, cid in enumerate(offer)])
    bindings = bind_actions(dict(client=data, view={"pending": 1}, action_profile="37.2-hsrl"))
    np.testing.assert_array_equal([b.action for b in bindings], np.flatnonzero(np.frombuffer(game.legal_mask(0), "u1")))


def exercise(game, slot):
    game.step(0, 30+slot)
    turns, pending, powers = set(), Counter(), Counter()
    while not game.is_over() and game.turn <= 12:
        if game.needs_action(0):
            state = json.loads(game.view(0))["me"]
            turns.add(game.turn)
            pending[(state["pending"] or {}).get("kind", "recruit")] += 1
            legal = np.frombuffer(game.legal_mask(0), "u1")
            action = game.bot_action(0)
            if legal[4] or legal[5]:
                action = 4 if legal[4] else 5
                powers[action] += 1
            assert legal[action]
            game.step(0, action)
        else:
            if not json.loads(game.view(0))["me"]["alive"]:
                break
            for seat in range(1, 8):
                if game.needs_action(seat):
                    game.bot_play(seat)
    return dict(turns=sorted(turns), pending=pending, power=powers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, help="Directory containing the frozen taverngym package")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.engine:
        sys.path.insert(0, str(args.engine.resolve()))
    import taverngym as tg
    definitions = json.loads((ROOT / "crates/taverngym/data/cards-37.2.json").read_bytes())["cards"]
    roster = {c["id"] for c in definitions if c["kind"] == "hero" and "hero" in c["pools"]}
    vocabulary = {tg.card_info(i)[0]: i for i in range(1, tg.N_CARDS)}
    result = {}
    for seed in range(3721208, 3723408):
        game = tg.Game(seed, tg.hsrl_config_json())
        offer = [o["id"] for o in json.loads(game.view(0))["me"]["pending"]["options"]]
        for slot, cid in enumerate(offer):
            if cid in result:
                continue
            check_opening(game, offer, vocabulary)
            result[cid] = dict(seed=seed, slot=slot, **exercise(game.copy(), slot))
        if result.keys() == roster:
            break
    if result.keys() != roster:
        raise RuntimeError(f"Roster mismatch: {roster.symmetric_difference(result)}")
    args.output.write_text(json.dumps(dict(engine=tg.build_info()["source_hash"], heroes=result), indent=2), encoding="utf8")
    print(f"{len(result)} heroes checked")


if __name__ == "__main__":
    main()
