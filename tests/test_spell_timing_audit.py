from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import taverngym as tg
from taverngym.entity_policy import EntityPolicy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hsrl_score"))
from audit_spell_timing import ACTIONS, END, audit
from audit_shield_order import mine
from shield_order_preference import action_features, greedy
from unified_economy_data import obs
from priority_transactions import redundant_freeze
from unified_economy_data import CARDS, game as load_game, naturally_dominated


def recruit_game():
    game = tg.Game(372110, tg.hsrl_config_json())
    for seat in range(8):
        game.step(seat, json.loads(game.view(seat))["actions"]["CHOOSE"])
    for seat in range(8):
        for _ in range(8):
            view = json.loads(game.view(seat))
            if not view["me"]["pending"]:
                break
            game.step(seat, view["actions"]["CHOOSE"])
    for zone in ("board", "shop", "hand"):
        game.debug(json.dumps(dict(cmd="clear_zone", p=0, zone=zone)))
    game.debug(json.dumps(dict(cmd="set_turn", turn=11)))
    game.debug(json.dumps(dict(cmd="set_hero", p=0, hero="BG22_HERO_003")))
    return game


def test_freeze_before_paid_refresh_uses_two_budgets_for_the_same_shop():
    sim = recruit_game()
    sim.debug(json.dumps(dict(cmd="add_minion", p=0, zone="shop", card="BG33_809")))
    sim.debug(json.dumps(dict(cmd="set_player", p=0, gold=1)))
    assert redundant_freeze(json.loads(sim.state_json()), 0)
    sim.debug(json.dumps(dict(cmd="set_player", p=0, gold=0)))
    assert not redundant_freeze(json.loads(sim.state_json()), 0)


def test_banked_roll_witness_requires_a_resource_gain_and_no_kept_shop():
    from audit_banked_resources import classify_suffix

    sim = recruit_game()
    sim.debug(json.dumps(dict(cmd="set_turn", turn=4)))
    sim.debug(json.dumps(dict(cmd="set_player", p=0, gold=0, free_refreshes=1)))
    state = json.loads(sim.state_json())
    refresh, freeze = ACTIONS["Refresh"], ACTIONS["Freeze"]
    assert classify_suffix(state, 0, 4, [refresh, END], -1) == ("refresh", END)
    assert classify_suffix(state, 0, 4, [refresh, freeze, END], -1) is None


def test_apple_changes_direction_with_a_purchase_and_an_expiring_shop():
    from build_resource_timing_pairs import apple_example

    sim = recruit_game()
    for cmd, values in (
        ("add_minion", dict(zone="shop", card="BG33_809")),
        ("add_spell", dict(zone="hand", card="BG28_810")),
        ("set_player", dict(gold=3)),
    ):
        sim.debug(json.dumps(dict(cmd=cmd, p=0, **values)))
    state = json.loads(sim.state_json())
    for slot in (0, 1):
        _, family, good, bad = apple_example(state, 0, ACTIONS["Buy(0)"], slot)
        cast = ACTIONS[f"Play {{ hand: {slot}, pos: 0 }}"]
        assert (family, good, bad) == ("apple_before_purchase", cast, ACTIONS["Buy(0)"])
        zero = json.loads(sim.state_json())
        zero["players"][0]["gold"] = 0
        assert apple_example(zero, 0, END, slot)[1:] == ("apple_unkept_terminal", END, cast)
        zero["players"][0]["shop"][0]["frozen"] = True
        assert apple_example(zero, 0, END, slot) is None


def test_counterfactual_armor_changes_one_observed_feature_and_keeps_legal_actions():
    from build_armor_timing_pairs import matched_pair

    sim = recruit_game()
    sim.debug(json.dumps(dict(cmd="set_player", p=0, gold=0)))
    state = json.loads(sim.state_json())
    low, high, _, mask, _, _, play, feature = matched_pair(state, 0, 10, 7, False)
    assert np.flatnonzero(low != high).tolist() == [feature]
    assert low[feature] < 5 / 20 < high[feature]
    assert mask[play] and mask[END]


def test_resource_comparison_retains_the_benefit_of_avoiding_armor_loss():
    sim = recruit_game()
    sim.debug(json.dumps(dict(cmd="add_spell", p=0, zone="hand", card="BG28_500")))
    state = json.loads(sim.state_json())
    p = state["players"][0]
    p["armor"] = 10
    name = "Play { hand: 0, pos: 0 }"
    trace = [dict(action=name, card="BG28_500"), dict(action="EndTurn")]
    row = dict(turn=state["turn"], seat=0, state=state, act=name)
    assert naturally_dominated(row, trace, load_game(state), p, ACTIONS[name], CARDS["armor"]) == ("armor_play", END)
    p["armor"] = 2
    assert naturally_dominated(row, trace, load_game(state), p, ACTIONS[name], CARDS["armor"]) is None


def record(game, actions, **stats):
    state = json.loads(game.state_json())
    state["players"][0]["stats"].update(stats)
    snapshot = dict(seed=state["seed"], state=state, seat=0, turn=11)
    row, = audit(snapshot, [ACTIONS[a] for a in actions] + [END])
    return row


def test_sanctify_after_magnetization_reaches_hammer_hero():
    game = recruit_game()
    def debug(cmd, **kwargs):
        return game.debug(json.dumps(dict(cmd=cmd, p=0, **kwargs)))
    # Observed turn 11. Remove the earlier spell's measured +9/+4 from its
    # three recipients to compare the two orders at the final magnetization.
    board = [
        ("BG33_809", False, 11, 6, ["TAUNT", "DIVINE_SHIELD"]),
        ("BG33_809", True, 116, 51, ["TAUNT", "DIVINE_SHIELD", "REBORN"]),
        ("BG23_318", False, 18, 10, []), ("BG34_Giant_585", False, 31, 26, []),
        ("BG29_503", False, 5, 6, []), ("BG_TTN_401", False, 193, 117, ["TAUNT", "DIVINE_SHIELD", "REBORN"]),
        ("PRE15_134549", False, 6, 6, []),
    ]
    for slot, (card, golden, atk, hp, keywords) in enumerate(board):
        debug("add_minion", zone="board", card=card, golden=golden, atk=atk, hp=hp)
        debug("edit_minion", zone="board", index=slot, atk=atk, hp=hp, keywords=keywords)
    debug("add_minion", zone="hand", card="BG_BOT_911", atk=4, hp=6)
    debug("add_spell", zone="hand", card="BG33_817")
    debug("set_player", gold=0, tier=4)
    row = record(game, ["Play { hand: 1, pos: 0 }", "Magnetize { hand: 0, board: 6 }"],
                 spell_atk=5, spell_hp=4)
    hammer = json.loads(game.state_json())["players"][0]["board"][-1]["eid"]
    assert row["relation"] == "later_strict_gain" and row["gain"] == {hammer: [9, 4]}
    assert row["preferred_first"] == ACTIONS["Magnetize { hand: 0, board: 6 }"]
    state = json.loads(game.state_json())
    state["players"][0]["stats"].update(spell_atk=5, spell_hp=4)
    cast = ACTIONS["Play { hand: 1, pos: 0 }"]
    magnetize = ACTIONS["Magnetize { hand: 0, board: 6 }"]
    counters = Counter()
    pairs = mine(dict(state=state, seat=0, ranked=[cast, magnetize]), counters)
    assert pairs == [(magnetize, cast, {hammer: [9, 4]})] and counters["later"] == 1
    f, c, m = (v[None, :] for v in obs(game, 0))
    model = EntityPolicy(width=32, layers=1, heads=4, feedforward=64)
    spell = next(r["cid"] + 1 for r in json.loads(tg.catalog_json()) if r["id"] == "BG33_817")
    descriptors, casting = action_features(f, c, m, model.layout,
        *(model.groups[g] for g in ("hand", "board", "shop")), spell)
    assert casting[0, cast] and not casting[0, magnetize]
    assert descriptors[0, magnetize].tolist() == [0, 1, 0]
    already_shielded = ACTIONS["Magnetize { hand: 0, board: 0 }"]
    assert not descriptors[0, already_shielded].any()
    logits = np.full(m.shape, -100.)
    logits[0, [cast, magnetize]] = [2., 1.]
    weights = np.array([0., 2., 0.])
    assert greedy(logits, descriptors, casting, weights)[0] == magnetize
    logits[0, END] = 3.
    assert greedy(logits, descriptors, casting, weights)[0] == END


def test_coin_needed_to_buy_or_still_available_after_purchase():
    game = recruit_game()
    def debug(cmd, **kwargs):
        return game.debug(json.dumps(dict(cmd=cmd, p=0, **kwargs)))
    debug("add_spell", zone="hand", card="BG28_810")
    debug("add_minion", zone="shop", card="BG33_809")
    actions = ["Play { hand: 0, pos: 0 }", "Buy(0)"]
    debug("set_player", gold=2)
    needs_coin = record(game, actions)
    assert needs_coin["crossed"] == 0 and needs_coin["blocker"]["reason"] == "illegal"
    debug("set_player", gold=3)
    can_wait = record(game, actions)
    assert can_wait["could_hold_to_end"] and can_wait["wallet_without_cast"] == 0


@pytest.mark.parametrize("natural", [True, False])
def test_sanctify_order_depends_on_the_target_receiving_divine_shield(natural):
    from build_power_order_pairs import evidence
    from unified_economy_data import NAMES

    sim = recruit_game()
    for cmd in [
        dict(cmd="set_hero", p=0, hero="TB_BaconShop_HERO_15"),
        dict(cmd="set_hero_power", p=0, slot=0, card="TB_BaconShop_HP_010"),
        dict(cmd="set_player", p=0, gold=8),
        dict(cmd="add_minion", p=0, zone="board", card="BG24_715"),
        dict(cmd="add_minion", p=0, zone="shop", card="BG24_715"),
    ]:
        sim.debug(json.dumps(cmd))
    if natural:
        sim.debug(json.dumps(dict(cmd="add_spell", p=0, zone="hand", card="BG33_817")))
    start = json.loads(sim.state_json())
    hp = ACTIONS["HeroPower(0)"]
    assert sim.legal_mask(0)[hp]
    sim.step(0, hp)
    target_state = json.loads(sim.state_json())
    targets = target_state["players"][0]["pending"][-1]["Target"]["options"]
    assert set(targets) == {
        start["players"][0]["board"][0]["eid"],
        start["players"][0]["shop"][0]["sid"],
    }
    for i, target in enumerate(targets):
        choose = ACTIONS[f"Choose({i})"]
        alt = load_game(target_state)
        alt.step(0, choose)
        frames = [start, target_state, json.loads(alt.state_json())]
        found = evidence(0, frames, [hp, choose, END], 0, 2, 0)
        if target == start["players"][0]["board"][0]["eid"]:
            assert found is not None
            _, (good, bad), first, original, gain = found
            assert good == hp and NAMES[bad].startswith("Play {")
            assert first and original == natural and list(gain.values()) == [[4, 0]]
        else:
            assert found is None
