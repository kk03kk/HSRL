import json
from pathlib import Path

import numpy as np
import pytest


def test_live_hand_lock_mechanisms(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    from legacy_client.live.projection import hand_item_evidence

    card = dict(entity_id=42, controller=1, card_id='minion',
                tags={'LITERALLY_UNPLAYABLE': '1', 'UNPLAYABLE_VISUALS': '1'})
    def attached(cid, remaining, owner=1):
        return dict(card_id=cid, zone='PLAY', controller=owner,
                    tags={'ATTACHED': '42', 'TAG_SCRIPT_DATA_NUM_1': str(remaining)})
    assert hand_item_evidence(card, [attached('TB_BaconShop_HP_068e3', 2)], 3) == {'MODEL_LOCKED_TURNS': 2}
    assert hand_item_evidence(card, [attached('BG27_HERO_801p2e', 26)], 4) == {
        'MODEL_HELD_GOLD': 26, 'MODEL_LOCKED_TURNS': 1}
    assert hand_item_evidence(card, [attached('TB_BaconShop_HP_068e3', 2, owner=2)], 3) == {}
    # Tras'tath's reward can be created by the discover helper rather than the hero power.
    card['tags']['CREATOR_DBID'] = '132252'
    for turn in (1, 3):
        enchant = attached('BG36_HERO_101pe', 7 - turn)
        assert hand_item_evidence(card, [enchant], turn) == {'MODEL_LOCKED_TURNS': 7 - turn}
        enchant['tags']['ATTACHED'] = '99'
        assert hand_item_evidence(card, [enchant], turn) == {}
    assert hand_item_evidence(card, [attached('BG36_HERO_101pe', 0)], 7) == {}
    assert hand_item_evidence(card, [attached('BG22_HERO_201pe', 5)], 3) == {'MODEL_LOCKED_TURNS': 1}
    for dbid, expected in [('127288', 1), ('127324', 1), ('132581', 3)]:
        card['tags']['CREATOR_DBID'] = dbid
        assert hand_item_evidence(card, [], 4) == {'MODEL_LOCKED_TURNS': expected}
    card['tags']['LITERALLY_UNPLAYABLE'] = '0'
    assert hand_item_evidence(card, [], 4) == {}
    card.update(card_id='BG36_520t', tags={'LITERALLY_UNPLAYABLE': '1', 'TAG_SCRIPT_DATA_NUM_1': '5'})
    assert hand_item_evidence(card, [], 4) == {'MODEL_SPELL_DATA': 5}


def test_magnetic_lower_bound_excludes_unrelated_enchants(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    from legacy_client.live.projection import magnetic_sources

    def effect(creator, *, magnetic='1', zone='PLAY', owner=1):
        return dict(card_type='ENCHANTMENT', controller=owner, zone=zone,
                    tags=dict(MAGNETIC=magnetic, ATTACHED='42', CREATOR=str(creator)))
    assert magnetic_sources([effect(3), effect(3), effect(4), effect(5, zone='GRAVEYARD'),
                             effect(6, owner=2), effect(7, magnetic='0')], 1) == {42: {3, 4}}


def test_frozen_shop_evidence_requires_previous_turn_and_entity_lineage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    from legacy_client.live.adaptive import AdaptiveProjector
    from legacy_client.live.legacy_protocol.power import Entity

    projector = AdaptiveProjector({}, {})
    retired = Entity(200, 'same', tags=dict(ZONE='REMOVEDFROMGAME', CONTROLLER='15',
                                           FROZEN='1', COPIED_FROM_ENTITY_ID='100'))
    def offer(eid, **tags):
        return dict(entity_id=eid, card_id='same', controller=15, tags=tags)
    def seen(turn, shop, game='g'):
        return projector.kept_offers(dict(game_id=game, turn=turn, shop=shop), {200: retired})
    assert not seen(5, [offer(100, FROZEN='1'), offer(101)])
    shop = [offer(301, COPIED_FROM_ENTITY_ID='200'), offer(302), offer(101)]
    assert seen(6, shop) == {301}
    assert seen(6, shop) == {301}
    assert not seen(7, shop)
    assert not seen(6, shop, game='another')


def test_project_played_body_for_pending_choice(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    from legacy_client.live.contracts import Binding
    from legacy_client.live.interactions import project_pending_minion

    source = dict(card_type='MINION', entity_id=22, card_id='copy')
    other = dict(source, entity_id=21)
    view = dict(hand=[dict(card_id='copy', minion=dict(attack=x)) for x in (1, 9)],
                board=[dict(attack=2)], **{'global': {}})
    snap = dict(client=dict(hand=[other, source], board=[]), view=view)
    project_pending_minion(snap, Binding(0, 'play', source=22, position=0), source)
    assert [row['attack'] for row in view['board']] == [9, 2]
    assert [row['minion']['attack'] for row in view['hand']] == [1]
    assert view['global'] == {'hand_len': 1, 'board_len': 2}
    assert snap['client']['hand'] == [other, source]


def test_hero_public_view_matches_native_b24_inputs(monkeypatch):
    tg = pytest.importorskip("taverngym")
    if not tg.server_rules_version().startswith("37.2"):
        pytest.skip("requires the 37.2 engine")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from geometry import FrameProof, Rectangle
    from hero_selection import RACE_HEADER, RACE_NAMES, hero_inputs, hero_lobby_from_panel
    from legacy_protocol.model import Action, Card, InteractionContext, Kind, Observation, Phase
    from legacy_protocol.power import Entity, PowerState

    layout = dict(tg.layout())
    vocabulary = {tg.card_info(i)[0]: i for i in range(1, tg.N_CARDS)}
    names = {race: name for name, race in RACE_NAMES.items()}
    deities = {130610: ("BGFYM_000", 1, 1), 132532: ("BGFYM_011", 1, 1), 132510: ("PRE15_132510", 1, 1)}
    deity_dbf = {row[0]: dbf for dbf, row in deities.items()}
    deity_states = set()
    for seed in range(372, 388):
        game = tg.Game(seed, tg.hsrl_config_json())
        view = json.loads(game.view(0))
        deity = view["me"]["deity"]
        deity_facts = (deity["card"]["id"], deity["atk"], deity["hp"]) if deity else None
        deity_states.add(bool(deity_facts))
        choices = tuple(Card(i, card_id=option["id"], card_type="HERO")
                        for i, option in enumerate(view["me"]["pending"]["options"], 20))
        available = tuple(Action(Kind.CHOOSE, card.entity_id, choice_id=1) for card in choices)
        live = Observation(game_id="power-0", build="258741", revision=7, mode="GT_BATTLEGROUNDS",
                           phase=Phase.CHOICE, local_player_id=1, choices=choices, actions=available, log_position=191,
                           interaction=InteractionContext("choice", 1, owner=1, choice_type="MULLIGAN"))
        source = PowerState(1)
        source.build = live.build
        source.mode = live.mode
        source.revision = live.revision
        source.power_lines = live.log_position
        source.game_entity = 2
        # The global deity identity can be logged even without this tribe.
        dbf = deity_dbf[deity_facts[0]] if deity_facts else 130610
        source.entities[2] = Entity(2, tags={"BACON_GLOBAL_OLD_GOD_DBID": str(dbf)})
        frame = FrameProof(1, live.build, "fixture", live.game_id, 7, 0, 5., (420, 400),
                           {"panel:available_races": Rectangle(100, 220, 220, 60)}, origin=(10, 20),
                           match_token="fixture-match", log_position=191)
        panel = [(RACE_HEADER + "：", .98, (.21, .25)),
                 ("、".join(names[race] for race in view["lobby_races"]), .96, (.5, .53))]
        lobby = hero_lobby_from_panel(source, live, frame, panel, foreground=1, now=5.1, deities=deities)
        assert lobby.deity == deity_facts
        floats, cards, mask, bindings = hero_inputs(live, lobby, vocabulary, layout)
        native_floats, native_cards = game.observe(0)
        np.testing.assert_array_equal(floats, np.frombuffer(native_floats, dtype="<f4"))
        np.testing.assert_array_equal(cards, np.frombuffer(native_cards, dtype="<i4"))
        np.testing.assert_array_equal(mask, np.frombuffer(game.legal_mask(0), dtype=np.uint8).astype(bool))
        assert list(bindings.values()) == list(available)
    assert deity_states == {False, True}


def test_hero_race_panel_rejects_ambiguous_or_stale_data(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from geometry import FrameProof, Rectangle
    from hero_selection import RACE_HEADER, hero_lobby_from_panel, races_from_panel
    from legacy_protocol.model import InteractionContext, Observation, Phase
    from legacy_protocol.power import Entity, PowerState

    listing = ("野兽、恶魔、机械、海盗和畸变怪", .98, (.5, .65))
    title = (RACE_HEADER + "：", .97, (.5, .4))
    panel = (title, listing)
    assert races_from_panel(panel) == ("BEAST", "DEMON", "MECHANICAL", "PIRATE", "ABERRATION")
    assert races_from_panel(((title[0] + listing[0], .97, (.5, .5)),)) == races_from_panel(panel)
    with pytest.raises(ValueError, match="header"):
        races_from_panel((listing,))
    with pytest.raises(ValueError, match="unverified"):
        races_from_panel((title, (listing[0], .89, listing[2])))
    with pytest.raises(ValueError, match="distinct names"):
        races_from_panel((title, (listing[0].replace("恶魔", "野兽"), listing[1], listing[2])))
    with pytest.raises(ValueError, match="distinct names"):
        races_from_panel((*panel, ("未出现：龙、鱼人", .99, (.5, .7))))

    state = PowerState(1)
    state.revision = 7
    state.power_lines = 191
    state.mode = "GT_BATTLEGROUNDS"
    state.build = "258741"
    state.game_entity = 2
    state.entities[2] = Entity(2)
    obs = Observation(game_id="power-0", build=state.build, revision=7, mode=state.mode, phase=Phase.CHOICE,
                      local_player_id=1, log_position=191,
                      interaction=InteractionContext("choice", 3, owner=1, choice_type="MULLIGAN"))
    frame = FrameProof(1, obs.build, "fixture", obs.game_id, 7, 0, 5., (420, 400),
                       {"panel:available_races": Rectangle(110, 85, 200, 80)}, origin=(10, 20),
                       match_token="fixture-match", log_position=191)
    deities = {130610: ("BGFYM_000", 1, 1)}
    with pytest.raises(ValueError, match="deity DBF"):
        hero_lobby_from_panel(state, obs, frame, panel, foreground=1, now=5.1, deities=deities)
    state.entities[2].tags["BACON_GLOBAL_OLD_GOD_DBID"] = "130610"
    assert hero_lobby_from_panel(state, obs, frame, panel, foreground=1, now=5.1, deities=deities).deity == deities[130610]
    for proof, now in ((frame, 5.36), (replace(frame, match_token=None), 5.1),
                       (replace(frame, log_position=190), 5.1), (replace(frame, regions={}), 5.1)):
        with pytest.raises(ValueError, match="current owned hero offer"):
            hero_lobby_from_panel(state, obs, proof, panel, foreground=1, now=now, deities=deities)


def test_hero_offer_rejects_lobby_from_another_game(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from hero_selection import HeroLobby, hero_inputs
    from legacy_protocol.model import InteractionContext, Observation, Phase

    offer = Observation(game_id="current", revision=10, mode="GT_BATTLEGROUNDS", phase=Phase.CHOICE,
                        local_player_id=1, interaction=InteractionContext("choice", 4, owner=1, choice_type="MULLIGAN"))
    stale = HeroLobby(("BEAST", "DEMON", "DRAGON", "MECHANICAL", "PIRATE"), None, 1, "previous")
    with pytest.raises(ValueError, match="different snapshot"):
        hero_inputs(offer, stale, {}, {})


@pytest.mark.parametrize("targeted", [None, "board", "shop", "repair_shop"])
def test_recruit_encoding_matches_frozen_native_with_large_stats_and_shop_prices(monkeypatch, targeted):
    from dataclasses import replace

    tg = pytest.importorskip("taverngym")
    if not tg.server_rules_version().startswith("37.2"):
        pytest.skip("requires the 37.2 engine")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from controller import Controller
    from hero_selection import HeroLobby, make_view
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Action, Card, InteractionContext, Kind, Observation, Phase, Resolution
    from legacy_protocol.power import Entity, PowerState
    from observation import KEYWORDS, encode
    from recruit_inputs import DiscoverFacts, RecruitFacts, discover_inputs, ordinary_inputs
    from transactions import Result, Transaction

    game = tg.Game(372, tg.hsrl_config_json())
    layout = dict(tg.layout())
    choose = layout["A_CHOOSE"]
    for seat in range(8):
        game.step(seat, choose)
    game.debug(json.dumps(dict(cmd="add_minion", p=0, zone="board", card="BG36_110", atk=16777217, hp=1234)))
    game.debug(json.dumps(dict(cmd="add_minion", p=0, zone="hand", card="BGS_001" if targeted else "BG36_110", atk=8, hp=9)))
    spell_id = "BG36_624" if targeted == "repair_shop" else "BG20_GEM"
    if targeted:
        game.debug(json.dumps(dict(cmd="add_minion", p=0, zone="board", card="BG36_110", atk=2, hp=3)))
        game.debug(json.dumps(dict(cmd="add_spell", p=0, zone="hand", card=spell_id, data=0)))
    game.debug(json.dumps(dict(cmd="set_player", p=0, max_gold_bonus=1, gold_next_turn=2, free_refreshes=1)))
    native_view = json.loads(game.view(0))
    own = native_view["me"]
    deity = own["deity"]
    lobby = HeroLobby(tuple(native_view["lobby_races"]), (deity["card"]["id"], deity["atk"], deity["hp"]), 1, "fixture")
    public = make_view(("unused-1", "unused-2"), lobby)

    def minion(row):
        return dict(card_id=row["id"], attack=row["atk"], health=row["hp"], max_health=row["max_hp"],
                    tier=row["tier"], golden=row["golden"], attached=len(row["attached"]), shield_hits=row["shield_hits"],
                    keywords=row["keywords"], races=row["races"], mission_progress=0, granted_summons=0)

    def item(row, in_shop):
        is_minion = row["type"] == "minion"
        result = dict(card_id=row["id"], is_minion=is_minion, minion=minion(row) if is_minion else None,
                    cost=row["price"] if in_shop else 0, locked=0 if in_shop else row["locked"],
                    temporary=not in_shop and row["temporary"], combined=not in_shop and row["combined"],
                    frozen=in_shop and row["frozen"], kept=in_shop and row["kept"],
                    marked=row["ticket"] if in_shop else bool(row["group"]), spell_data=row.get("data"),
                    tier=row["tier"], held_gold=0 if in_shop else row["held_gold"],
                    spell_bonus=0 if in_shop else row["spell_bonus"])
        if in_shop:
            result["purchase_resource"] = "health" if row["costs_health"] else "gold"
        return result

    power = own["hero_powers"][0]
    # Controlled first recruit, before anyone spends gold or grants a persistent Beast buff.
    public["global"].update(gold_spent_turn=0, beast_bonus=(0, 0))
    public["global"].update(turn=native_view["turn"], hero_select=0, health=own["health"], armor=own["armor"],
                            gold=own["gold"], max_gold_bonus=own["max_gold_bonus"], gold_next_turn=own["gold_next_turn"],
                            upgrade_cost=own["upgrade_price"], refresh_cost=own["refresh_price"],
                            free_refreshes=own["free_refreshes"],
                            power0_usable=power["usable"], power0_price=power["price"] or 0, power0_uses=power["uses_game"],
                            board_size=len(own["board"]), hand_size=len(own["hand"]))
    public.update(hero=own["hero"]["id"], power0=power["id"], pending=0, choices=(),
                  board=[minion(row) for row in own["board"]], hand=[item(row, False) for row in own["hand"]],
                  shop=[item(row, True) for row in own["shop"]])
    public["opponents"] = [dict(hero=row["hero"]["id"], alive=row["alive"], health=row["health"],
                                armor=row["armor"], tier=row["tier"], placement=row["placement"],
                                last=row["was_last_opponent"], next=row["is_next_opponent"], seen_board=())
                           for row in native_view["opponents"]]
    vocabulary = {tg.card_info(i)[0]: i for i in range(1, tg.N_CARDS)}
    floats, cards = encode(public, vocabulary)
    native_floats, native_cards = game.observe(0)
    np.testing.assert_array_equal(cards, np.frombuffer(native_cards, dtype="<i4"))
    np.testing.assert_array_equal(floats, np.frombuffer(native_floats, dtype="<f4"))

    # Feed the producer independently observable card state and shop controls.
    # The auxiliary sources in this controlled test supply only same-frame facts.
    definitions = [None] * len(vocabulary)

    def client_card(row, eid, position, zone):
        is_minion = row.get("is_minion", True)
        body = row.get("minion", row) if is_minion else row
        tags = {"FROZEN": str(int(row.get("frozen", False)))}
        if is_minion:
            tags.update(HEALTH=str(body["max_health"]), **{k: str(int(k in body["keywords"])) for k in KEYWORDS})
        definitions[vocabulary[row["card_id"]] - 1] = dict(kind="minion" if is_minion else "tavern_spell",
                                                          tier=body["tier"], races=body.get("races", ()),
                                                          normal="base" if body.get("golden") else "")
        return Card(eid, row["card_id"], controller=16 if zone == "shop" else 1,
                    zone="HAND" if zone == "hand" else "PLAY", position=position,
                    card_type="MINION" if is_minion else "SPELL", attack=body.get("attack"),
                    health=body.get("health"), tier=body["tier"], tags=tags)

    client_zones = {zone: tuple(client_card(row, base + i, i + 1, zone) for i, row in enumerate(public[zone]))
                    for zone, base in (("shop", 100), ("board", 200), ("hand", 300))}
    eligible = (*client_zones["board"], *(card for card in client_zones["shop"] if card.card_type == "MINION"))
    state = PowerState(1)
    state.build, state.mode, state.revision, state.power_lines = "258741", "GT_BATTLEGROUNDS", 8, 170
    state.players[1] = 9
    state.entities[9] = Entity(9, tags={"PLAYSTATE": "PLAYING", "BACON_FREE_REFRESH_COUNT": "1",
                                        "BACON_PLAYER_EXTRA_GOLD_NEXT_TURN": "2"})
    native_mask = np.frombuffer(game.legal_mask(0), dtype=np.uint8).astype(bool)
    actions = [Action(kind, source) for key, kind, source in (
        ("A_REFRESH", Kind.REFRESH, 11), ("A_FREEZE", Kind.FREEZE, 12),
        ("A_UPGRADE", Kind.UPGRADE, 13), ("A_HERO_POWER", Kind.HERO_POWER, 14)) if native_mask[layout[key]]]
    hero = Card(15, own["hero"]["id"], controller=1, zone="PLAY", card_type="HERO", health=own["health"],
                tags={"HEALTH": str(own["health"]), "ARMOR": str(own["armor"])})
    power_control = Card(14, power["id"], controller=1, zone="PLAY", card_type="HERO_POWER",
                         cost=power["price"] or 0, tags={"NUM_TIMES_HERO_POWER_USED_THIS_GAME": str(power["uses_game"])})
    refresh = Card(11, "TB_BaconShop_8p_Reroll_Button", controller=1, zone="PLAY",
                   card_type="GAME_MODE_BUTTON", cost=own["refresh_price"])
    for i, card in enumerate(client_zones["shop"]):
        is_minion = card.card_type == "MINION"
        source = 500 + i
        state.entities[source] = Entity(source, "TB_BaconShop_DragBuy" if is_minion else "TB_BaconShop_DragBuy_Spell",
                                        tags={"COST": str(public["shop"][i]["cost"]), "CONTROLLER": "1", "ZONE": "PLAY"})
        allowed = native_mask[layout["A_BUY"] + i]
        state._options(f"option {i} type=POWER mainEntity={source} error=NONE")
        state._options(f"target 0 entity={card.entity_id} error={'NONE' if allowed else 'REQ_ENOUGH_MANA'}")
        if allowed:
            actions.append(Action(Kind.BUY, card.entity_id, option_id=i))
    actions.extend(Action(Kind.SELL, card.entity_id) for i, card in enumerate(client_zones["board"])
                   if native_mask[layout["A_SELL"] + i])
    for i, card in enumerate(client_zones["hand"]):
        if native_mask[layout["A_PLAY"] + i * layout["N_POS"]]:
            if card.card_id == spell_id:
                # The frozen engine lists the board before the Tavern, irrespective of packet order.
                actions.extend(Action(Kind.PLAY, card.entity_id, target=target.entity_id, option_id=57)
                               for target in reversed(eligible))
            else:
                actions.append(Action(Kind.PLAY, card.entity_id))
    obs = Observation(game_id="power-0", build=state.build, revision=8, log_position=170, mode=state.mode,
                      phase=Phase.RECRUIT, local_player_id=1, turn=native_view["turn"], gold=own["gold"],
                      tavern_tier=public["global"]["tier"], upgrade_cost=own["upgrade_price"], hero=hero,
                      controls=(refresh, power_control), actions=tuple(actions), **client_zones)
    regions = {"control:recruit_timer": Rectangle(28, 270, 40, 20)}
    if targeted:
        regions.update({f"entity:{card.entity_id}": Rectangle(125 + 100 * i, 200, 60, 60)
                        for i, card in enumerate(obs.board)})
        regions.update({f"entity:{card.entity_id}": Rectangle(125 + 100 * i, 72, 60, 60)
                        for i, card in enumerate(obs.shop)})
        regions[f"entity:{obs.hand[-1].entity_id}"] = Rectangle(180, 350, 64, 64)
    frame = FrameProof(7, state.build, "recruit-fixture", obs.game_id, 8, 0, 5., (620, 470), regions, origin=(10, 20),
                       match_token="scenario", log_position=170)
    supplemental = {zone: {card.entity_id: {key: value for key, value in row.items()
                                             if key not in ("card_id", "is_minion", "minion", "tier") and value is not None}
                           for card, row in zip(client_zones[zone], public[zone], strict=True)}
                    for zone in client_zones}
    for zone in ("hand", "shop"):
        for card, row in zip(client_zones[zone], public[zone], strict=True):
            if row["is_minion"]:
                supplemental[zone][card.entity_id]["minion"] = {
                    key: row["minion"][key] for key in ("attached", "shield_hits", "mission_progress", "granted_summons")}
    for card, row in zip(client_zones["board"], public["board"], strict=True):
        supplemental["board"][card.entity_id]["tier"] = row["tier"]
    facts = RecruitFacts(frame, public["global"], {
        key: public[key] for key in ("lobby_races", "deity", "quests", "owned_rewards", "secrets", "trinkets", "opponents")
    }, supplemental, 0)

    def project(current=obs, supplied=facts):
        return ordinary_inputs(state, current, frame, supplied, layout, vocabulary, definitions,
                               foreground=7, now=5.1)

    result = project()
    np.testing.assert_array_equal(result.features, floats)
    np.testing.assert_array_equal(result.cards, cards)
    np.testing.assert_array_equal(result.mask, native_mask)
    assert result.bindings[layout["A_END"]].action.evidence == "verified_phase_wait"
    with pytest.raises(ValueError, match="contradicts the client at global.gold"):
        project(supplied=replace(facts, global_values={**facts.global_values, "gold": 98}))
    with pytest.raises(ValueError, match="no complete model binding"):
        project(replace(obs, actions=(*obs.actions, Action(Kind.PLAY, 900, target=150))))
    with pytest.raises(ValueError, match="Unverified recruit inputs"):
        project(supplied=replace(facts, used_actions=None))
    cfg = json.loads(tg.hsrl_config_json())
    limited = project(supplied=replace(facts, used_actions=(cfg["turn_action_caps"] or [100])[0]))
    assert list(np.flatnonzero(limited.mask)) == [layout["A_END"]]

    class EndOnly:
        def choose(self, _features, _cards, mask):
            return int(np.flatnonzero(mask).item())

    dispatched = []
    controller = Controller(EndOnly(), dispatched.append, "37.2.0.258741")
    issued = controller.step(limited.observation, frame, foreground=7, now=5.1, decision=limited)
    assert issued.state == "dispatched"
    assert [(gesture.kind, gesture.start, gesture.end) for gesture in dispatched] == [("wait", None, None)]
    after = replace(obs, phase=Phase.COMBAT, revision=9, log_position=180, actions=())
    combat = replace(frame, revision=9, log_position=180, observed_at=5.2)
    assert controller.step(after, combat, foreground=7, now=5.2).result == Result.CONFIRMED

    if not targeted:
        for source, menus in [("TB_BaconShop_Triples_01", 1), ("BG34_Treasure_953", 2)]:
            game_copy = game.copy()
            game_copy.debug(json.dumps(dict(cmd="add_spell", p=0, zone="hand", card=source, data=2)))
            hand_size = len(json.loads(game_copy.view(0))["me"]["hand"])
            game_copy.step(0, layout["A_PLAY"] + (hand_size - 1) * layout["N_POS"])
            definitions[vocabulary[source] - 1] = {"id": source}
            state.entities[499] = Entity(499, source, tags={"CONTROLLER": "1", "ZONE": "GRAVEYARD"})
            hold = None
            for seq in range(menus):
                pending_own = json.loads(game_copy.view(0))["me"]
                pending = pending_own["pending"]
                assert pending["kind"] == "discover"
                rows = [minion(row) for row in pending["options"]]
                choice = tuple(client_card(row, 600 + seq * 10 + i, i + 1, "choice") for i, row in enumerate(rows))
                hand_rows = [item(row, False) for row in pending_own["hand"]]
                hand = tuple(client_card(row, 300 + i, i + 1, "hand") for i, row in enumerate(hand_rows))
                state.revision, state.power_lines = 30 + seq, 400 + seq * 10
                req = 20 + seq
                current = replace(obs, phase=Phase.CHOICE, choices=choice, hand=hand, revision=state.revision,
                                  log_position=state.power_lines,
                                  interaction=InteractionContext("choice", req, owner=1, source_entity=499,
                                                                 choice_type="GENERAL", protocol="server_single"),
                                  actions=tuple(Action(Kind.CHOOSE, card.entity_id, choice_id=req) for card in choice))
                image = replace(frame, revision=current.revision, log_position=current.log_position,
                                regions={f"entity:{card.entity_id}": Rectangle(120 + i * 100, 185, 60, 58)
                                         for i, card in enumerate(choice)})
                additions = {card.entity_id: {k: row[k] for k in ("attached", "mission_progress", "granted_summons")}
                             for card, row in zip(choice, rows, strict=True)}
                hand_extras = {}
                for card, row in zip(hand, hand_rows, strict=True):
                    hand_extras[card.entity_id] = {k: v for k, v in row.items()
                                                  if k not in ("card_id", "is_minion", "minion", "tier") and v is not None}
                    hand_extras[card.entity_id]["minion"] = {k: row["minion"][k] for k in
                                                           ("attached", "shield_hits", "mission_progress", "granted_summons")}
                extras = {**facts.zones, "hand": hand_extras}
                globals_now = {**facts.global_values, "hand_size": len(hand)}
                proof = DiscoverFacts(replace(facts, frame=image, used_actions=1 + seq,
                                              global_values=globals_now, zones=extras), additions)
                answer = discover_inputs(state, current, image, proof, layout, vocabulary, definitions,
                                         foreground=7, now=5.1)
                native_features, native_cards = game_copy.observe(0)
                # Rust and NumPy can represent an empty summon sum with different signed zeros.
                np.testing.assert_array_equal(answer.features, np.frombuffer(native_features, dtype="<f4"))
                assert answer.cards.tobytes() == native_cards
                np.testing.assert_array_equal(answer.mask, np.frombuffer(game_copy.legal_mask(0), dtype=np.uint8).astype(bool))
                with pytest.raises(ValueError, match="candidate entities"):
                    discover_inputs(state, current, image, replace(proof, choices={}), layout, vocabulary, definitions,
                                    foreground=7, now=5.1)
                with pytest.raises(ValueError, match="source has no verified"):
                    discover_inputs(state, replace(current, interaction=replace(current.interaction, source_entity=777)),
                                    image, proof, layout, vocabulary, definitions, foreground=7, now=5.1)

                if hold is None:
                    spell = Card(499, source, controller=1, zone="HAND", card_type="SPELL", position=len(obs.hand) + 1)
                    cast = Action(Kind.PLAY, 499)
                    before = replace(obs, actions=(cast,), hand=(*obs.hand, spell))
                    played = Transaction.bind(image.session, before, cast, "37.2.0.258741", placement=0)
                    receipt = Resolution(current.revision - 1, Kind.PLAY, 499, started_at_log_position=180,
                                         log_position=185)
                    with_receipt = replace(current, resolutions=(receipt,))
                    assert played.observe(image.session, with_receipt)[0] == Result.PROCESSED
                    unrelated = replace(with_receipt, interaction=replace(current.interaction, source_entity=777))
                    assert played.observe(image.session, unrelated)[0] == Result.UNRESOLVED
                else:
                    receipt = Resolution(current.revision, Kind.CHOOSE, hold.action.source, origin="server_choices",
                                         block_type=f"CHOICE:{hold.action.choice_id}", choice_owner=1,
                                         started_at_log_position=401, log_position=402)
                    assert hold.observe(image.session, replace(current, resolutions=(receipt,)))[0] == Result.PROCESSED
                    wrong = replace(receipt, source=hold.before.choices[0].entity_id)
                    assert hold.observe(image.session, replace(current, resolutions=(wrong,)))[0] == Result.DEVIATED
                index = layout["A_CHOOSE"] + 1
                hold = Transaction.bind(image.session, current, answer.bindings[index].action, "37.2.0.258741")
                game_copy.step(0, index)
            assert json.loads(game_copy.view(0))["me"]["pending"] is None

    if targeted:
        source = obs.hand[-1]
        first = obs.board[0]
        selected = eligible[1 if targeted == "board" else len(obs.board)]
        play = layout["A_PLAY"] + (source.position - 1) * layout["N_POS"]
        target_pick = layout["A_CHOOSE"] + eligible.index(selected)
        followup = result.followups[play]
        assert tuple(intent.action.target for intent in followup.bindings.values()) == tuple(c.entity_id for c in eligible)
        game.step(0, play)
        pending_floats, pending_cards = game.observe(0)
        np.testing.assert_array_equal(followup.features, np.frombuffer(pending_floats, dtype="<f4"))
        assert followup.cards.tobytes() == pending_cards
        np.testing.assert_array_equal(followup.mask, np.frombuffer(game.legal_mask(0), dtype=np.uint8).astype(bool))
        game.step(0, target_pick)
        settled = json.loads(game.view(0))["me"]
        assert settled["board"][0]["atk"] == first.attack
        zone = "board" if targeted == "board" else "shop"
        assert settled[zone][selected.position - 1]["atk"] == selected.attack + (4 if targeted == "repair_shop" else 1)
        missing = replace(obs, actions=tuple(a for a in obs.actions if a.target != first.entity_id))
        with pytest.raises(ValueError, match="do not match the visible minions"):
            project(missing)

        class GemPolicy:
            def __init__(self):
                self.indices = iter((play, target_pick))

            def choose(self, _features, _cards, mask):
                index = next(self.indices)
                assert mask[index]
                return index

        def issue_gem(dispatch):
            handler = Controller(GemPolicy(), dispatch, "37.2.0.258741")
            event = handler.step(result.observation, frame, foreground=7, now=5.1, decision=result)
            assert event.state == "dispatched" and event.index == play
            assert handler.pending.decision_cost == 2
            return handler

        gestures = []
        handler = issue_gem(gestures.append)
        assert len(gestures) == 1 and gestures[0].start == regions[f"entity:{source.entity_id}"].center
        assert gestures[0].end == regions[f"entity:{selected.entity_id}"].center
        receipt = Resolution(9, Kind.PLAY, source=source.entity_id, target=selected.entity_id,
                             started_at_log_position=172, log_position=179, complete=True)
        cast = replace(obs, revision=9, log_position=180, hand=obs.hand[:-1], actions=(), resolutions=(receipt,))
        assert handler.step(cast, combat, foreground=7, now=5.2).result == Result.PROCESSED
        different = replace(cast, resolutions=(replace(receipt, target=first.entity_id),))
        handler = issue_gem(lambda _: None)
        assert handler.step(different, combat, foreground=7, now=5.2).result == Result.DEVIATED
        assert handler.paused


def test_purchase_receipt_requires_the_selected_entity(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from controller import Controller, DecisionInputs
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Action, Card, Kind, Observation, OptionSubmission, Phase, Resolution
    from model_actions import Intent
    from transactions import Result, Transaction

    action = Action(Kind.BUY, source=201, option_id=7, authorization_source=35)
    other = replace(action, source=202)
    first = Card(201, card_id="SAME_CARD", zone="PLAY", controller=2)
    second = replace(first, entity_id=202)
    before = Observation(game_id="match", build="258741", revision=11, log_position=100,
                         mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1,
                         turn=4, gold=7, tavern_tier=2, shop=(first, second), actions=(action, other),
                         client_submission_floor=60)
    transaction = Transaction.bind("log-session", before, action, "37.2.0.258741")
    assert transaction.still_authorized("log-session", before)
    assert transaction.observe("log-session", before)[0] == Result.UNRESOLVED
    assert transaction.observe("log-session", before, guard_proved_unsent=True)[0] == Result.UNSENT

    receipt = Resolution(12, Kind.BUY, source=202, started_at_log_position=103, log_position=108)
    wrong = replace(before, revision=13, log_position=109, gold=4, shop=(first,),
                    hand=(replace(second, controller=1, zone="HAND"),), resolutions=(receipt,))
    assert transaction.observe("log-session", wrong)[0] == Result.UNRESOLVED
    correct = replace(wrong, shop=(second,), hand=(replace(first, controller=1, zone="HAND"),),
                      resolutions=(replace(receipt, source=201),))
    assert transaction.observe("log-session", correct)[0] == Result.CONFIRMED
    assert transaction.observe("rotated-log-session", correct)[0] == Result.STALE
    assert not transaction.still_authorized("log-session", correct)

    submission = OptionSubmission(102, 7, None, 202, 0)
    witnessed = replace(wrong, client_submission_position=102, client_submissions=(102,), client_option_submission=submission)
    assert transaction.observe("log-session", witnessed)[0] == Result.DEVIATED
    assert transaction.observe("log-session", witnessed, guard_proved_unsent=True)[0] == Result.UNSENT
    for ambiguous in (replace(witnessed, client_submissions=(101, 102)),
                      replace(witnessed, client_submission_floor=101),
                      replace(witnessed, client_option_submission=replace(submission, option_id=9)),
                      replace(witnessed, resolutions=(replace(receipt, complete=False),)),
                      replace(witnessed, resolutions=(receipt, replace(receipt, source=201, log_position=109))),
                      replace(witnessed, hand=()), replace(witnessed, turn=5)):
        assert transaction.observe("log-session", ambiguous)[0] == Result.UNRESOLVED

    class FixedPurchase:
        def choose(self, _features, _cards, _mask):
            return 8

    class Audit:
        def __init__(self):
            self.events = []
            self.fail_on = None

        def write(self, event, **details):
            if event == self.fail_on:
                raise OSError("receipt file unavailable")
            self.events.append((event, details))

    gestures = []
    audit = Audit()
    controller = Controller(FixedPurchase(), gestures.append, "37.2.0.258741", audit=audit)
    regions = {"entity:201": Rectangle(40, 40, 30, 50), "entity:202": Rectangle(90, 40, 30, 50),
               "drop:hand": Rectangle(70, 180, 110, 30)}
    first_frame = FrameProof(7, "258741", "log-session", "match", 11, 0, 5., (250, 220), regions, log_position=100)
    next_frame = replace(first_frame, revision=13, log_position=109, observed_at=5.2)
    mask = np.zeros(335, dtype=bool)
    mask[8:10] = True
    decision = DecisionInputs(before, None, None, mask, {8: Intent(8, action), 9: Intent(9, other)})
    audit.fail_on = "intent"
    with pytest.raises(OSError, match="receipt file unavailable"):
        controller.step(before, first_frame, foreground=7, now=5.05, decision=decision)
    assert not gestures and controller.pending is None
    audit.fail_on = None
    assert controller.step(before, first_frame, foreground=7, now=5.05, decision=decision).state == "dispatched"
    assert gestures[0].start == regions["entity:201"].center
    assert controller.step(witnessed, next_frame, foreground=7, now=5.25).result == Result.DEVIATED
    assert controller.paused and controller.pending is None and len(gestures) == 1
    assert [event for event, _ in audit.events] == ["intent", "input", "receipt"]
    assert all(row["sequence"] == 1 and row["source"] == 201 for _, row in audit.events)
    assert audit.events[-1][1]["outcome"] == Result.DEVIATED

    failed = Audit()
    failed.fail_on = "input"
    partial = Controller(FixedPurchase(), gestures.append, "37.2.0.258741", audit=failed)
    outcome = partial.step(before, first_frame, foreground=7, now=5.05, decision=decision)
    assert outcome.state == "waiting" and outcome.detail == "input_delivery_unverified" and len(gestures) == 2
    assert partial.pending is not None and partial.pending.sequence == 1
    with pytest.raises(RuntimeError, match="unresolved"):
        partial.resume()
    assert partial.step(witnessed, next_frame, foreground=7, now=5.25).result == Result.DEVIATED
    assert [event for event, _ in failed.events] == ["intent", "receipt"] and len(gestures) == 2

    unavailable = Audit()
    unavailable.fail_on = "input"
    guarded = Controller(FixedPurchase(), lambda _gesture: False, "37.2.0.258741", audit=unavailable)
    assert guarded.step(before, first_frame, foreground=7, now=5.05, decision=decision).state == "waiting"
    assert guarded.pending.guard_proved_unsent
    assert guarded.step(witnessed, next_frame, foreground=7, now=5.25).result == Result.UNSENT


def test_live_pause_can_reconcile_same_match_without_a_client_frame(monkeypatch):
    import io
    from dataclasses import replace
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    monkeypatch.syspath_prepend(str(root / 'tools/live_replay'))
    from controller import DecisionInputs
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Action, Card, Kind, Observation, Phase, Resolution
    from live_session import ActionJournal, LiveControl
    from model_actions import Intent
    from transactions import Result

    action = Action(Kind.BUY, source=201, option_id=7, authorization_source=35)
    card = Card(201, 'CARD', zone='PLAY', controller=2)
    before = Observation(game_id='power-1', build='258741', revision=11, log_position=100,
                         mode='GT_BATTLEGROUNDS', phase=Phase.RECRUIT, local_player_id=1,
                         turn=4, gold=7, tavern_tier=2, shop=(card,), actions=(action,), client_submission_floor=60)
    receipt = Resolution(12, Kind.BUY, source=201, started_at_log_position=103, log_position=108)
    after = replace(before, revision=13, log_position=109, gold=4, shop=(), actions=(), resolutions=(receipt,),
                    hand=(replace(card, controller=1, zone='HAND'),), client_submission_position=102,
                    client_submissions=(102,))
    no_screen = SimpleNamespace(authorizes=lambda _frame: False, current_receipt=('stream', 'game', before))
    no_screen.receipt_observation = lambda: no_screen.current_receipt
    stream = io.StringIO()
    gesture_log = []

    class ReceiptJournal(ActionJournal):
        unavailable = False

        def write(self, event, **facts):
            if event == 'receipt' and self.unavailable:
                raise OSError('receipt temporarily unwritable')
            super().write(event, **facts)

    journal = ReceiptJournal(stream)
    controlled = LiveControl(no_screen, SimpleNamespace(choose=lambda *_: 8), None, None,
                             clock=lambda: 5.25, audit=journal)
    controlled.controller.dispatch = gesture_log.append
    regions = {'entity:201': Rectangle(40, 40, 30, 50), 'drop:hand': Rectangle(70, 180, 110, 30)}
    frame = FrameProof(7, '258741', 'stream', 'power-1', 11, 0, 5., (250, 220), regions,
                       match_token='game', log_position=100)
    mask = np.zeros(335, dtype=bool)
    mask[8] = True
    decision = DecisionInputs(before, None, None, mask, {8: Intent(8, action)})
    assert controlled.controller.step(before, frame, foreground=7, now=5.05, decision=decision).state == 'dispatched'
    controlled.controller.budget.used = 2
    controlled.pause()
    assert controlled.step(None, foreground=0).result == Result.UNRESOLVED
    with pytest.raises(RuntimeError, match='unresolved'):
        controlled.resume()
    for wrong_scope in (('stream', 'another-game', after), ('rotated', 'game', after),
                        ('stream', 'game', replace(after, local_player_id=2))):
        no_screen.current_receipt = wrong_scope
        assert controlled.step(None, foreground=0).detail == 'pending_action_log_context_not_witnessed'

    no_screen.current_receipt = ('stream', 'game', after)
    pending = controlled.controller.pending
    for ui_needed in (replace(pending, awaiting_confirmation=True),
                      replace(pending, transaction=replace(pending.transaction, timewarp=object()))):
        controlled.controller.pending = ui_needed
        assert controlled.step(None, foreground=0).detail == 'current_screen_needed_for_pending_action'
    controlled.controller.pending = pending
    journal.unavailable = True
    assert controlled.step(None, foreground=0).detail == 'pending_action_receipt_unwritable'
    assert controlled.controller.pending == pending and len(gesture_log) == 1
    journal.unavailable = False
    assert controlled.step(None, foreground=0).result == Result.CONFIRMED
    assert controlled.controller.paused and controlled.controller.pending is None
    assert controlled.controller.budget.used == 3 and len(gesture_log) == 1
    evidence = [json.loads(row) for row in stream.getvalue().splitlines()]
    assert evidence[-1]['event'] == 'receipt' and evidence[-1]['log_only'] and evidence[-1]['observed_cursor'] == 109
    controlled.resume()
    assert not controlled.controller.paused and controlled.resumed_at == 5.25


def test_recruit_quote_is_bound_to_the_exact_tile_even_when_unaffordable(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from legacy_protocol.model import Card, Observation
    from legacy_protocol.power import Entity, PowerState
    from recruit_cards import card_facts, purchase_quotes

    state = PowerState(1)
    minion = Card(100, "M", position=1, card_type="MINION", zone="PLAY", controller=16, cost=0)
    spell = Card(101, "S", position=2, card_type="SPELL", zone="PLAY", controller=16, cost=99)
    obs = Observation(local_player_id=1, shop=(minion, spell))
    state.entities[22] = Entity(22, "TB_BaconShop_DragBuy",
                                tags={"COST": "3", "INTERACTABLE_OBJECT_COST": "2", "CONTROLLER": "1", "ZONE": "PLAY"})
    state.entities[23] = Entity(23, "TB_BaconShop_DragBuy_Spell",
                                tags={"COST": "0", "CONTROLLER": "1", "ZONE": "PLAY"})
    state._options("option 1 type=POWER mainEntity=22 error=NONE")
    state._options("target 0 entity=100 error=REQ_ENOUGH_MANA")
    state._options("target 1 entity=101 error=NONE")  # Wrong purchase-control kind for this tile.
    state._options("target 2 entity=599 error=REQ_ENOUGH_MANA")
    assert state.options[0]["targets"] == [101] and 599 not in state.entities
    assert purchase_quotes(state, obs) == {100: 2}
    from recruit_cards import denied_purchase_resources
    associations = {}
    assert denied_purchase_resources(state, obs, associations) == {100: "gold"}
    assert associations == {22: 100}
    blocked = dict(state.options[0], error="REQ_ENOUGH_HEALTH", target_rows=[])
    old_options = state.options
    state.options = [blocked]
    assert denied_purchase_resources(state, obs, associations) == {100: "health"}
    assert denied_purchase_resources(state, obs, {}) == {}
    state.entities[22].tags["2442"] = "100"
    assert purchase_quotes(state, obs) == {100: 2}
    assert denied_purchase_resources(state, obs, {}) == {100: "health"}
    state.entities[22].tags.pop("2442")
    state.options = old_options
    state._options("option 2 type=POWER mainEntity=23 error=NONE")
    state._options("target 0 entity=101 error=NONE")
    assert purchase_quotes(state, obs) == {100: 2, 101: 0}
    state.entities[24] = Entity(24, "TB_BaconShop_DragBuy",
                                tags={"COST": "1", "CONTROLLER": "1", "ZONE": "PLAY"})
    state._options("option 3 type=POWER mainEntity=24 error=NONE")
    state._options("target 0 entity=100 error=127")  # Formal logs list alternative cost controls with rejected targets.
    assert purchase_quotes(state, obs) == {100: 2, 101: 0}
    state._options("target 1 entity=100 error=NONE")
    assert purchase_quotes(state, obs) == {101: 0}
    spell_definition = {"kind": "tavern_spell", "tier": 1}
    excavation = replace(spell, card_id="BG28_571", tags={"BACON_COSTS_HEALTH_TO_BUY": "1"})
    assert card_facts(excavation, spell_definition, "shop", 3)["purchase_resource"] == "health"
    assert card_facts(excavation, spell_definition, "shop", 0)["purchase_resource"] == "free"
    assert "purchase_resource" not in card_facts(excavation, spell_definition, "shop", None)
    assert "purchase_resource" not in card_facts(spell, spell_definition, "shop", 3)
    assert card_facts(replace(spell, tags={"BACON_COSTS_HEALTH_TO_BUY": "0"}), spell_definition,
                      "shop", 3)["purchase_resource"] == "gold"


def test_recruit_budget_uses_confirmed_actions_and_discards_unwitnessed_history(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from controller import Controller, DecisionInputs
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Action, Card, Kind, Observation, Phase, Resolution
    from model_actions import Intent
    from transactions import Result

    class Policy:
        def choose(self, _features, _cards, mask):
            return int(np.flatnonzero(mask).item())

    gem = Card(40, "BG20_GEM", controller=1, zone="HAND", card_type="SPELL", position=1)
    host = Card(50, "BODY", controller=1, zone="PLAY", card_type="MINION", position=1)
    tile = Card(60, "BODY", controller=16, zone="PLAY", card_type="MINION", position=1)
    buy = Action(Kind.BUY, tile.entity_id, option_id=3)
    spell = Action(Kind.PLAY, gem.entity_id, target=host.entity_id, option_id=4)
    recruit = Observation(game_id="game", build="258741", revision=10, log_position=110,
                          mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1, turn=4,
                          gold=3, board=(host,), hand=(gem,), shop=(tile,), actions=(buy, spell),
                          client_submission_floor=50, client_submissions=(70,), client_submission_position=70)
    regions = {"entity:40": Rectangle(140, 250, 38, 44), "entity:50": Rectangle(140, 140, 38, 44),
               "entity:60": Rectangle(140, 60, 38, 44), "drop:hand": Rectangle(70, 253, 30, 33)}

    def frame(observation, seconds, stream="stream"):
        return FrameProof(7, "258741", stream, observation.game_id, observation.revision, 0, seconds, (400, 360),
                          regions, origin=(10, 20), match_token="match", log_position=observation.log_position)

    def model(observation, index, action=None, **extra):
        mask = np.zeros(335, dtype=bool)
        mask[index] = True
        bindings = {index: Intent(index, action)} if action is not None else {}
        return DecisionInputs(observation, np.zeros(1), np.zeros(1), mask, bindings, **extra)

    delivered = []
    handler = Controller(Policy(), delivered.append, "37.2.0.258741")
    mid_turn = frame(recruit, 5.)
    assert handler.recruit_actions_used(mid_turn, recruit, foreground=7, now=5.) is None
    handler = Controller(Policy(), lambda _gesture: False, "37.2.0.258741")
    battle = replace(recruit, phase=Phase.COMBAT, turn=3, revision=9, log_position=100, actions=())
    passive_observer = Controller(Policy(), lambda _gesture: False, "37.2.0.258741")
    spectator_battle = replace(battle, client_submissions=(), client_submission_position=None)
    spectator_recruit = replace(recruit, client_submissions=(), client_submission_position=None)
    passive_observer.step(spectator_battle, frame(spectator_battle, 5.), foreground=7, now=5.)
    assert passive_observer.recruit_actions_used(frame(spectator_recruit, 5.1), spectator_recruit,
                                                foreground=7, now=5.1) is None
    handler.step(battle, frame(battle, 5.), foreground=7, now=5.)
    assert handler.recruit_actions_used(frame(recruit, 5.1), recruit, foreground=7, now=5.1) == 0
    decision = model(recruit, 8, buy)
    assert handler.step(recruit, frame(recruit, 5.2), foreground=7, now=5.2, decision=decision).state == "guarded"
    assert handler.recruit_actions_used(frame(recruit, 5.25), recruit, foreground=7, now=5.25) is None
    assert handler.step(recruit, frame(recruit, 5.3), foreground=7, now=5.3).result == Result.UNSENT
    assert handler.budget.used == 0 and handler.budget.minions_bought == 0

    handler.dispatch = delivered.append
    assert handler.step(recruit, frame(recruit, 5.4), foreground=7, now=5.4, decision=decision).state == "dispatched"
    purchased = replace(tile, controller=1, zone="HAND", position=2)
    buy_receipt = Resolution(11, Kind.BUY, source=tile.entity_id, started_at_log_position=121, log_position=124)
    after_buy = replace(recruit, revision=11, log_position=126, client_submission_position=120,
                        client_submissions=(70, 120), hand=(gem, purchased), shop=(), gold=0,
                        actions=(spell,), resolutions=(buy_receipt,))
    assert handler.pending.transaction.observe("stream", after_buy, guard_proved_unsent=True)[0] == Result.UNSENT
    assert handler.step(after_buy, frame(after_buy, 5.5), foreground=7, now=5.5).result == Result.CONFIRMED
    assert handler.budget.used == 1 and handler.budget.minions_bought == 1
    followup = model(after_buy, 30, spell)
    compound = model(after_buy, 46, followups={46: followup})
    assert handler.step(after_buy, frame(after_buy, 5.6), foreground=7, now=5.6, decision=compound).state == "dispatched"
    spell_receipt = Resolution(12, Kind.PLAY, source=gem.entity_id, target=host.entity_id,
                               started_at_log_position=131, log_position=134)
    after_spell = replace(after_buy, revision=12, log_position=136, client_submission_position=130,
                          client_submissions=(70, 120, 130), hand=(replace(purchased, position=1),),
                          actions=(), resolutions=(spell_receipt,))
    assert handler.step(after_spell, frame(after_spell, 5.7), foreground=7, now=5.7).result == Result.PROCESSED
    assert handler.budget.used == 3 and handler.budget.minions_bought == 1
    handler.pause()
    external = replace(after_spell, revision=13, log_position=140, client_submission_position=138,
                       client_submissions=(70, 120, 130, 138))
    assert handler.step(external, frame(external, 5.8), foreground=7, now=5.8).state == "paused"
    assert handler.budget.used is None and handler.budget.minions_bought is None
    assert handler.recruit_actions_used(frame(after_spell, 5.9, "new-stream"), after_spell,
                                       foreground=7, now=5.9) is None
    next_battle = replace(external, phase=Phase.COMBAT, revision=14, log_position=150)
    handler.step(next_battle, frame(next_battle, 6., "new-stream"), foreground=7, now=6.)
    next_turn = replace(next_battle, phase=Phase.RECRUIT, turn=5, revision=15, log_position=170)
    assert handler.recruit_actions_used(frame(next_turn, 6.1, "new-stream"), next_turn,
                                       foreground=7, now=6.1) == 0
    assert handler.budget.minions_bought == 0


def test_submission_history_counts_headers_and_marks_an_unreadable_interval(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from legacy_protocol.model import Observation, OptionSubmission
    from legacy_protocol.power import PowerState
    from recruit_budget import submissions_since

    state = PowerState()

    def line(method, body):
        state.feed(f"D 04:56:02.1 GameState.{method}() - {body}")

    line("DebugPrintPower", "CREATE_GAME")
    line("SendChoices", "id=2 ChoiceType=MULLIGAN")
    line("SendChoices", "m_chosenEntities[0]=20")
    line("SendOption", "selectedOption=2 selectedSubOption=-1 selectedTarget=40 selectedPosition=0")
    observed = Observation.from_dict(state.observe().to_dict())
    assert observed.client_submission_floor == 1 and observed.client_submissions == (2, 4)
    assert submissions_since(observed, 1) == (2, 4)
    assert observed.client_option_submission == OptionSubmission(4, 2, None, 40, 0)
    line("SendOption", "new format")
    line("SendOption", "selectedOption=4 selectedTarget=0")
    observed = state.observe()
    assert submissions_since(observed, 4) is None and submissions_since(observed, 5) == (6,)
    assert observed.client_option_submission is None
    line("DebugPrintPower", "CREATE_GAME")
    observed = state.observe()
    assert observed.client_submissions == () and submissions_since(observed, 6) is None
    assert observed.client_option_submission is None


@pytest.mark.parametrize(('card_type', 'timewarp', 'expected'), [
    ('MINION', False, 1), ('SPELL', False, 0), ('MINION', True, 0),
])
def test_ordinary_minion_purchase_counter_excludes_spell_and_timewarp_tiles(monkeypatch, card_type, timewarp, expected):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from controller import PendingInput
    from legacy_protocol.model import Action, Card, Kind, Observation, Phase, Resolution
    from recruit_budget import RecruitBudget
    from transactions import Result, Transaction

    budget = RecruitBudget()
    scope = dict(session='log', match_token='match')
    battle = Observation(game_id='power-1', mode='GT_BATTLEGROUNDS', build='258741', phase=Phase.COMBAT,
                         turn=6, revision=30, log_position=80, local_player_id=1, client_submissions=(71,),
                         client_submission_floor=60)
    tile = Card(42, 'OFFER', controller=16, zone='PLAY', position=1, card_type=card_type)
    before = replace(battle, turn=7, phase=Phase.RECRUIT, revision=31, log_position=85, shop=(tile,))
    budget.observe(battle, **scope)
    budget.observe(before, **scope)
    assert budget.used == budget.minions_bought == 0
    action = Action(Kind.BUY, source=42)
    transaction = Transaction('log', before, action, timewarp=object() if timewarp else None, match_token='match')
    result = Resolution(32, Kind.BUY, source=42, started_at_log_position=90, log_position=97)
    after = replace(before, revision=33, log_position=101, client_submissions=(71, 88), resolutions=(result,))
    pending = PendingInput(8, transaction, False, False)
    assert budget.observe(after, pending=pending, result=Result.CONFIRMED, **scope) == 1
    assert budget.minions_bought == expected


def test_combat_memory_matches_native_seen_board_and_excludes_combat_mutations(monkeypatch):
    from dataclasses import replace

    tg = pytest.importorskip("taverngym")
    if not tg.server_rules_version().startswith("37.2"):
        pytest.skip("requires the 37.2 engine")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from combat_memory import CombatMemory
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Observation, Phase
    from legacy_protocol.power import Entity, PowerState
    from observation import KEYWORDS, minion
    from public_opponents import public_opponent_facts

    game = tg.Game(372, tg.hsrl_config_json())
    layout = dict(tg.layout())
    for player in range(8):
        game.step(player, layout["A_CHOOSE"])
    for player in range(8):
        for _ in range(8):
            legal = np.frombuffer(game.legal_mask(player), dtype=np.uint8)
            if legal[layout["A_END"]]:
                break
            choice = int(np.flatnonzero(legal)[0])
            assert layout["A_CHOOSE"] <= choice < layout["A_PLAY"]
            game.step(player, choice)
        else:
            pytest.fail("opening test menus did not settle")
    view = json.loads(game.view(0))
    paired = view["me"]["next_opponent"]
    other = view["opponents"][paired - 1]
    minion_id = "BG36_110"
    game.debug(json.dumps(dict(cmd="add_minion", p=paired, zone="board", card=minion_id, atk=15, hp=23)))
    game.debug(json.dumps(dict(cmd="add_minion", p=0, zone="board", card=minion_id, atk=2, hp=4)))
    native_card = json.loads(game.view(paired))["me"]["board"][0]
    assert native_card["atk"] == 15
    for player in range(8):
        game.step(player, layout["A_END"])
    native_view = json.loads(game.view(0))
    assert native_view["turn"] == 2 and native_view["opponents"][paired - 1]["seen_turn"] == 1

    opponent = paired + 1
    state = PowerState(1)
    state.mode, state.build, state.revision, state.power_lines = "GT_BATTLEGROUNDS", "258741", 10, 100
    state.game_entity = 1
    state.players = {1: 2, opponent: 3}
    state.entities[1] = Entity(1, tags={"BACON_IN_COMBAT_PHASE": "1"})
    state.entities[2] = Entity(2, tags={"PLAYSTATE": "PLAYING", "TURN": "1", "RESOURCES": "3",
                                      "BACON_CURRENT_COMBAT_PLAYER_ID": "1", "NEXT_OPPONENT_PLAYER_ID": str(opponent)})
    state.entities[3] = Entity(3, tags={"PLAYSTATE": "PLAYING"})
    hero = other["hero"]["id"]
    public_tags = {"CARDTYPE": "HERO", "ZONE": "SETASIDE", "PLAYER_LEADERBOARD_PLACE": "2",
                   "HEALTH": str(other["health"]), "ARMOR": str(other["armor"]), "PLAYER_TECH_LEVEL": str(other["tier"])}
    state.entities[40] = Entity(40, hero, tags={**public_tags, "PLAYER_ID": str(opponent)})
    other_seat = 2 if opponent != 2 else 3
    state.entities[41] = Entity(41, hero, tags={**public_tags, "PLAYER_ID": str(other_seat)})
    clone_tags = {**public_tags, "PLAYER_ID": str(opponent), "ZONE": "PLAY", "CONTROLLER": "16",
                  "BACON_COMBAT_PHASE_HERO": "1", "OPPONENT_SIDE_GHOSTLY": "0"}
    state.entities[50] = Entity(50, hero, tags=clone_tags)
    minion_tags = {"CARDTYPE": "MINION", "ZONE": "PLAY", "CONTROLLER": "16", "ZONE_POSITION": "1",
                   "ATK": str(native_card["atk"]), "HEALTH": str(native_card["max_hp"]),
                   **{tag: str(int(tag in native_card["keywords"])) for tag in KEYWORDS}}
    state.entities[60] = Entity(60, minion_id, tags=minion_tags)
    state.entities[61] = Entity(61, minion_id, tags={**minion_tags, "CONTROLLER": "7", "ATK": "250"})
    opening = state.observe()
    roster, _ = public_opponent_facts(state, opening)
    assert list(roster) == list(range(2, 9))
    assert roster[opponent]["next"] and not roster[other_seat]["next"]
    assert roster[opponent]["placement"] == 0 and "placement" not in roster[other_seat]
    frame = FrameProof(7, opening.build, "stream", opening.game_id, 10, 0, 5., (500, 410),
                       {"scene:combat_before_opening_effects": Rectangle(22, 44, 420, 335),
                        "portrait:50": Rectangle(180, 68, 44, 55), "entity:60": Rectangle(120, 130, 37, 44)},
                       origin=(10, 20), match_token="match", log_position=100)
    vocabulary = {minion_id: 1}
    definitions = (dict(kind="minion", tier=native_card["tier"], races=native_card["races"]),)
    evidence = {60: {"attached": 0, "mission_progress": 0, "granted_summons": 0}}
    memory = CombatMemory()
    state.entities[51] = Entity(51, hero, tags={**clone_tags, "PLAYER_ID": str(other_seat)})
    with pytest.raises(ValueError, match="ambiguous"):
        memory.verify_opening(state, opening, frame, evidence, definitions, vocabulary, foreground=7, now=5.)
    del state.entities[51]
    witnessed = memory.verify_opening(state, opening, frame, evidence, definitions, vocabulary, foreground=7, now=5.)
    assert witnessed.player_id == opponent and witnessed.combat_controller == 16
    assert [card.entity_id for card in witnessed.cards] == [60]
    state.entities[60].tags["ATK"] = "999"
    memory.before_attack(state, session=frame.session, match=frame.match_token)
    assert memory.first_attack[1].cards[0].attack == 999
    with pytest.raises(ValueError, match="already underway"):
        memory.verify_opening(state, opening, frame, evidence, definitions, vocabulary, foreground=7, now=5.)

    recruit = replace(opening, phase=Phase.RECRUIT, turn=2)
    facts = memory.model_facts(recruit)
    assert facts[opponent]["last"] and not facts[other_seat]["last"]
    assert not facts[other_seat]["seen_board"] and len(facts[opponent]["seen_board"]) == 1
    assert facts[opponent]["seen_board"][0]["attack"] == 15
    floats, _ = game.observe(0)
    stride = layout["N_BOARD"] * layout["MINION_F"]
    idx = layout["OBS_FLOATS"] - layout["ACTION_BUDGET_F"] - (8 - paired) * stride
    native = np.frombuffer(floats, dtype="<f4")[idx:idx + layout["MINION_F"]]
    np.testing.assert_array_equal(np.asarray(minion(facts[opponent]["seen_board"][0]), dtype=np.float32), native)
    assert not memory.model_facts(replace(recruit, turn=3))

    state.entities[50].tags["OPPONENT_SIDE_GHOSTLY"] = "1"
    ghost_history = CombatMemory()
    ghost_history.verify_opening(state, opening, frame, evidence, definitions, vocabulary, foreground=7, now=5.)
    ghost_facts = ghost_history.model_facts(recruit)
    assert ghost_facts[opponent]["seen_board"] and not any(row["last"] for row in ghost_facts.values())

    memory.align("reconnected-stream", frame.match_token, "power-1", 1)
    assert not memory.model_facts(recruit)


def test_twelfth_hand_slot_keeps_insertion_and_magnetic_targets_distinct(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from legacy_protocol.model import Action, Card, InteractionSpec, Kind, Observation, Phase
    from model_actions import intents

    layout = {"N_BOARD": 7, "N_HAND": 16, "N_SHOP": 8, "N_CHOICE": 16, "N_POS": 8,
              "A_END": 0, "A_REFRESH": 1, "A_FREEZE": 2, "A_UPGRADE": 3, "A_HERO_POWER": 4,
              "A_BUY": 8, "A_SELL": 16, "A_ACTIVATE": 23, "A_CHOOSE": 30, "A_PLAY": 46, "A_MAGNETIZE": 174}
    hand = tuple(Card(100 + i, card_type="MINION", position=i+1) for i in range(12))
    board = (Card(200, position=1), Card(201, position=2))
    plain = Action(Kind.PLAY, hand[-1].entity_id, option_id=9)
    attach = Action(Kind.PLAY, hand[-1].entity_id, target=board[1].entity_id, option_id=9,
                    interaction=InteractionSpec(placement="magnetize", mandatory=True))
    frame = Observation(mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1,
                        hand=hand, board=board, actions=(plain, attach))
    result = intents(frame, layout)
    move = 46 + 11 * 8
    magnetic = 174 + 11 * 7 + 1
    assert set(result) == {move, move + 2, magnetic}
    assert result[move].placement == 0 and result[move + 2].placement == 2
    assert result[magnetic].action.target == board[1].entity_id


@pytest.mark.parametrize("turn", [6, 9])
@pytest.mark.parametrize("purchase_only", [True, False])
def test_timewarp_preserves_unaffordable_slot_and_matches_exit_contract(monkeypatch, turn, purchase_only):
    from dataclasses import replace
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from geometry import FrameProof, Rectangle
    from hero_selection import HeroLobby, make_view
    from legacy_protocol.model import Action, Card, InteractionContext, Kind, Observation, Phase
    from live_session import LiveControl, LiveLog, LobbyEvidence
    from timewarp import Quote, TimewarpFrame, TimewarpOffer, timewarp_inputs
    import recruit_inputs
    monkeypatch.setattr(recruit_inputs, "recruit_rules", lambda: {"timewarp_purchase_only": purchase_only})
    from window_driver import WindowsGestureDriver

    races = ("BEAST", "DEMON", "DRAGON", "MECHANICAL", "PIRATE")
    view = make_view(("unused_hero_1", "unused_hero_2"), HeroLobby(races, None, 1, "match"))
    view["global"].update(turn=turn, hero_select=0, gold=9)
    view["opponents"] = [dict(hero=None, alive=True, health=30, armor=0, tier=3,
                              placement=0, last=False, next=False, seen_board=()) for _ in range(7)]

    def item(card_id):
        return dict(card_id=card_id, is_minion=False, locked=0, temporary=0, combined=0, frozen=0,
                    kept=0, marked=0, spell_data=0, tier=3, held_gold=0, spell_bonus=0)

    buy = Action(Kind.CHOOSE, 71, choice_id=8)
    leave = Action(Kind.CHOOSE, 73, choice_id=8)
    offer = TimewarpOffer("match", 10, 2, (Quote(71, item("A"), 1, buy), Quote(72, item("B"), 3, None)),
                          None if purchase_only else leave)
    frame = Observation(game_id="match", revision=10, mode="GT_BATTLEGROUNDS", phase=Phase.CHOICE,
                        local_player_id=1, turn=turn, choices=(Card(71, card_id="A"), Card(72, card_id="B")),
                        interaction=InteractionContext("choice", 8, owner=1), actions=(buy,) if purchase_only else (buy, leave))
    layout = {"N_ACTIONS": 335, "A_CHOOSE": 30, "N_CHOICE": 16}
    features, cards, mask, bindings = timewarp_inputs(view, frame, offer, {"A": 111, "B": 222}, layout)
    expected = {30: buy} if purchase_only else {30: buy, 32: leave}
    np.testing.assert_array_equal(np.flatnonzero(mask), list(expected))
    assert bindings == expected
    from taverngym import layout as native_layout
    sizes = dict(native_layout())
    menus = sizes["GLOBAL_F"] + sizes["N_QUESTS"] * sizes["QUEST_F"]
    choice_cost = (menus + sizes["PENDING_KINDS"] + sizes["N_BOARD"] * sizes["MINION_F"]
                   + (sizes["N_HAND"] + sizes["N_SHOP"]) * sizes["ITEM_F"] + 2)
    assert features[38] == 0.5 and features[menus + 8] == 1
    assert features[choice_cost] == np.float32(1/5) and features[choice_cost + sizes["ITEM_F"]] == np.float32(3/5)
    np.testing.assert_array_equal(cards[50:53], [111, 222, 0])
    with pytest.raises(ValueError, match="in order"):
        timewarp_inputs(view, frame, replace(offer, quotes=offer.quotes[::-1]), {}, layout)
    wrong = replace(buy, kind=Kind.SELL)
    with pytest.raises(ValueError, match="purchase lacks"):
        timewarp_inputs(view, replace(frame, actions=(wrong, leave)),
                        replace(offer, quotes=(replace(offer.quotes[0], authorized=wrong), offer.quotes[1])), {}, layout)
    with pytest.raises(ValueError, match="owned server request"):
        timewarp_inputs(view, replace(frame, interaction=replace(frame.interaction, choice_type="MULLIGAN")),
                        offer, {"A": 111, "B": 222}, layout)

    observed = replace(frame, build="258741", log_position=123)
    regions = {f"entity:{source}": Rectangle(i * 30 + 10, 90, 20, 20) for i, source in enumerate((71, 72, 73))}
    regions["control:chronum"] = Rectangle(15, 25, 12, 12)
    capture = FrameProof(7, "258741", "fixture", "match", 10, 0, 2., (350, 350), regions,
                         origin=(10, 20), match_token="fixture-match", log_position=123)
    log = LiveLog.__new__(LiveLog)
    log.stream = capture.session
    log.network = SimpleNamespace(match=capture.match_token)
    log.lobby_conflicted = False
    log.lobby_evidence = LobbyEvidence(log.lobby_scope(observed), 80, tuple(sorted(races)), None)
    source = SimpleNamespace(index={"A": 111, "B": 222}, layout=layout,
                             matching_observation=lambda _frame: observed, authorizes=lambda _frame: True,
                             merge_lobby_fields=log.merge_lobby_fields)

    def choose(current_features, current_cards, current_mask):
        np.testing.assert_array_equal(current_features, features)
        np.testing.assert_array_equal(current_cards, cards)
        np.testing.assert_array_equal(current_mask, mask)
        return 30

    strokes = []
    monkeypatch.setattr(WindowsGestureDriver, "dispatch", lambda _driver, gesture: strokes.append(gesture))
    control = LiveControl(source, SimpleNamespace(choose=choose), None, None, clock=lambda: 2.1)
    assert control.step(capture, foreground=7, timewarp=TimewarpFrame(replace(capture), offer, view)).state == "waiting"
    assert control.step(capture, foreground=7, timewarp=TimewarpFrame(capture, offer)).state == "waiting"
    disputed = {**view, "lobby_races": ("NAGA",)}
    assert "contradict" in control.step(capture, foreground=7, timewarp=TimewarpFrame(capture, offer, disputed)).detail
    assert strokes == []
    incomplete = {key: value for key, value in view.items() if key not in ("lobby_races", "deity")}
    incomplete["global"] = {key: value for key, value in view["global"].items()
                            if key not in ("has_deity", "deity_attack", "deity_health")}
    step = control.step(capture, foreground=7, timewarp=TimewarpFrame(capture, offer, incomplete))
    assert step.state == "dispatched" and step.index == 30
    assert [stroke.start for stroke in strokes] == [regions["entity:71"].center]
    assert control.controller.pending.transaction.timewarp is offer


def test_geometry_rejects_stale_or_ambiguous_purchase_source(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from geometry import FrameProof, plan, Rectangle
    from legacy_protocol.model import Action, Kind, Observation, Phase
    from model_actions import Intent
    from transactions import Transaction

    buy = Action(Kind.BUY, source=42, option_id=7)
    obs = Observation(game_id="match", build="258741", revision=5, log_position=100, ui_revision=2,
                      mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1, turn=4, actions=(buy,))
    transaction = Transaction.bind("log", obs, buy, "37.2.0.258741")
    intent = Intent(10, buy)
    regions = {"entity:42": Rectangle(100, 100, 20, 30), "drop:hand": Rectangle(100, 225, 100, 30)}
    frame = FrameProof(7, "258741", "log", "match", 5, 2, 5.0, (350, 350), regions)
    good = plan(intent, transaction, obs, frame, foreground=7, now=5.1)
    assert good.kind == "drag" and good.start == (110, 115) and good.end == (150, 240)
    with pytest.raises(ValueError, match="do not agree"):
        plan(intent, transaction, obs, frame, foreground=8, now=5.1)
    with pytest.raises(ValueError, match="do not agree"):
        plan(intent, transaction, obs, frame, foreground=7, now=5.4)
    conflict = replace(frame, regions={**regions, "entity:43": Rectangle(101, 101, 20, 30)})
    with pytest.raises(ValueError, match="ambiguous center"):
        plan(intent, transaction, obs, conflict, foreground=7, now=5.1)


def test_open_timewarp_purchase_requires_exact_paid_tile_and_remaining_offer(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from legacy_protocol.model import Action, Card, InteractionContext, Kind, Observation, Phase, Resolution
    from timewarp import Quote, TimewarpOffer
    from transactions import Result, Transaction

    buy_a = Action(Kind.CHOOSE, source=71, choice_id=8)
    buy_b = Action(Kind.CHOOSE, source=72, choice_id=8)
    leave = Action(Kind.CHOOSE, source=73, choice_id=8)
    tile_a, tile_b = Card(71, card_id="A"), Card(72, card_id="B")
    before = Observation(game_id="match", build="258741", revision=10, log_position=100, turn=6,
                         mode="GT_BATTLEGROUNDS", phase=Phase.CHOICE, local_player_id=1,
                         choices=(tile_a, tile_b), interaction=InteractionContext("choice", 8, owner=1),
                         actions=(buy_a, buy_b, leave))
    all_quotes = (Quote(71, {"card_id": "A"}, 1, buy_a), Quote(72, {"card_id": "B"}, 1, buy_b))
    original = TimewarpOffer("match", 10, 2, all_quotes, leave)
    transaction = Transaction.bind("log", before, buy_a, "37.2.0.258741", timewarp=original)
    matching = Resolution(11, Kind.CHOOSE, source=71, origin="server_choices", block_type="CHOICE:8",
                          choice_owner=1, started_at_log_position=101, log_position=105)
    later = replace(before, revision=12, log_position=109, choices=(tile_b,), actions=(buy_b, leave),
                    resolutions=(matching,))
    remaining = TimewarpOffer("match", 12, 1, (all_quotes[1],), leave)
    assert transaction.observe("log", later)[0] == Result.UNRESOLVED
    assert transaction.observe("log", later, current_timewarp=remaining)[0] == Result.CONFIRMED
    omitted = Quote(74, {"card_id": "C"}, 2, Action(Kind.CHOOSE, source=74, choice_id=8))
    trimmed = replace(transaction, timewarp=replace(original, quotes=(*all_quotes, omitted)))
    assert trimmed.observe("log", later, current_timewarp=remaining)[0] == Result.CONFIRMED
    missing_affordable = replace(trimmed, timewarp=replace(original, quotes=(*all_quotes, replace(omitted, price=1))))
    assert missing_affordable.observe("log", later, current_timewarp=remaining)[0] == Result.UNRESOLVED
    assert transaction.observe("log", later, current_timewarp=replace(remaining, balance=2))[0] == Result.UNRESOLVED
    wrong_source = replace(later, resolutions=(replace(matching, source=72),))
    assert transaction.observe("log", wrong_source, current_timewarp=remaining)[0] == Result.UNRESOLVED
    exit_transaction = Transaction.bind("log", before, leave, "37.2.0.258741", timewarp=original)
    after_exit = replace(later, phase=Phase.RECRUIT, choices=(), actions=(), interaction=None,
                         resolutions=(replace(matching, source=73),))
    assert exit_transaction.observe("log", after_exit)[0] == Result.CONFIRMED
    assert exit_transaction.observe("log", replace(after_exit, resolutions=()))[0] == Result.UNRESOLVED
    assert exit_transaction.observe("log", after_exit, current_timewarp=remaining)[0] == Result.UNRESOLVED


@pytest.mark.parametrize("build", ["258741", "260263", "260747", "37.2.2.260747"])
def test_observed_timewarp_menu_reads_current_owned_balance_and_quotes(monkeypatch, build):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from legacy_protocol.model import Action, Card, InteractionContext, Kind, Observation, Phase, Resolution
    from legacy_protocol.power import Entity, PowerState
    from timewarp import observed_timewarp_depletion, observed_timewarp_menu

    state = PowerState(2)
    state.build = build
    state.players[2], state.game_entity, state.power_lines = 12, 1, 100
    state.entities = {
        1: Entity(1, tags={'BACON_ALT_TAVERN_IN_PROGRESS': '1', 'BACON_TIMES_VISITED_ALT_TAVERN': '2'}),
        12: Entity(12, tags={'RESOURCES': '3', 'RESOURCES_USED': '2', 'BACON_ALT_TAVERN_COIN': '5'}),
        264: Entity(264, 'BG34_BlackMarket'),
    }
    tile = Card(71, 'A', position=1, tags={'BACON_TIMEWARPED': '1', 'COST': '1', 'BACON_OVERRIDE_BG_COST': '1'})
    context = InteractionContext('choice', 15, 1, 1, source_entity=264, owner=2,
                                 choice_type='GENERAL', protocol='server_single')
    auth = Action(Kind.CHOOSE, source=71, choice_id=15)
    current = Observation(game_id=f'power-{state.generation}', log_position=100, mode='GT_BATTLEGROUNDS', build=build,
                          phase=Phase.CHOICE, local_player_id=2, turn=9, gold=1,
                          actions=(auth,), choices=(tile,), interaction=context)
    menu = observed_timewarp_menu(state, current)
    assert menu == {
        'request': 15, 'visit': 2, 'balance': 1, 'quotes': [{'entity': 71, 'card_id': 'A', 'price': 1}],
        'exit_authorized': False,
    }
    assert observed_timewarp_menu(state, replace(current, gold=5)) is None
    assert observed_timewarp_menu(state, replace(current, interaction=replace(context, owner=3))) is None
    assert observed_timewarp_menu(state, replace(current, actions=(replace(auth, choice_id=14),))) is None
    assert observed_timewarp_menu(state, replace(current, choices=(replace(tile, tags={**tile.tags, 'COST': '2'}),))) is None
    receipt = Resolution(2, Kind.CHOOSE, tile.entity_id, origin='server_choices', block_type='CHOICE:15',
                         choice_owner=2, started_at_log_position=101, log_position=102)
    state.power_lines = 105
    after = replace(current, log_position=105, resolutions=(receipt,), interaction=None, choices=(), actions=())
    monkeypatch.setattr(state, 'observe', lambda: after)
    assert observed_timewarp_depletion(state, current, menu) is None
    state.entities[12].tags['RESOURCES_USED'] = '3'
    assert observed_timewarp_depletion(state, current, menu) == {
        'entity': 71, 'card_id': 'A', 'price': 1, 'from_request': 15, 'before_balance': 1, 'after_balance': 0,
        'receipt_cursor': 102, 'auto_close_cursor': 106,
    }
    after = replace(after, resolutions=(replace(receipt, source=72),))
    assert observed_timewarp_depletion(state, current, menu) is None


def test_timewarp_shop_model_purchase_and_exit_use_distinct_causal_receipts(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from controller import Controller, PendingInput
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Action, Card, InteractionContext, Kind, Observation, Phase, Resolution
    from timewarp import Quote, TimewarpOffer, TimewarpPayment
    from transactions import Result, Transaction

    a, b = Card(71, card_id="A"), Card(72, card_id="B")
    buy_a, buy_b = Action(Kind.BUY, source=71, option_id=2), Action(Kind.BUY, source=72, option_id=3)
    leave = Action(Kind.ACTIVATE, source=73, option_id=4)
    control = Card(73, card_id="RETURN", card_type="GAME_MODE_BUTTON", controller=1, zone="PLAY")
    before = Observation(game_id="match", build="258741", revision=10, log_position=100, turn=6,
                         mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1,
                         shop=(a, b), controls=(control,), actions=(buy_a, buy_b, leave))
    quotes = (Quote(71, {"card_id": "A"}, 1, buy_a), Quote(72, {"card_id": "B"}, 1, buy_b))
    original = TimewarpOffer("match", 10, 2, quotes, leave)
    paid = Transaction.bind("log", before, buy_a, "37.2.0.258741", timewarp=original)
    purchase_receipt = Resolution(11, Kind.BUY, source=71, started_at_log_position=101, log_position=105)
    after_buy = replace(before, revision=12, log_position=109, shop=(b,), hand=(replace(a, controller=1, zone="HAND"),),
                        actions=(buy_b, leave), resolutions=(purchase_receipt,))
    remaining = replace(original, revision=12, balance=1, quotes=(quotes[1],))
    assert paid.observe("log", after_buy, current_timewarp=remaining)[0] == Result.CONFIRMED
    assert paid.observe("log", after_buy)[0] == Result.UNRESOLVED
    assert paid.observe("log", after_buy, current_timewarp=replace(remaining, balance=2))[0] == Result.UNRESOLVED

    followup = replace(after_buy, phase=Phase.CHOICE, choices=(Card(80, card_id="DISCOVER"),),
                       interaction=InteractionContext("choice", 12, owner=1, source_entity=90,
                                                      choice_type="GENERAL", protocol="server_single"),
                       actions=(Action(Kind.CHOOSE, 80, choice_id=12),))
    assert paid.observe("log", followup)[0] == Result.UNRESOLVED
    assert paid.observe("log", followup, remaining_chronum=2)[0] == Result.UNRESOLVED
    assert paid.observe("log", replace(followup, resolutions=()), remaining_chronum=1)[0] == Result.UNRESOLVED
    frame = FrameProof(7, "258741", "log", followup.game_id, followup.revision, 0, 5., (350, 350),
                       {"control:chronum": Rectangle(20, 20, 20, 20)}, match_token="fixture-match",
                       log_position=followup.log_position)
    handler = Controller(None, None, "37.2.0.258741")
    handler.pending = PendingInput(30, paid, False, False)
    assert handler.step(followup, frame, foreground=7, now=5.1,
                        timewarp=TimewarpPayment(replace(frame), 1)).result == Result.UNRESOLVED
    assert handler.step(followup, frame, foreground=7, now=5.1,
                        timewarp=TimewarpPayment(frame, 1)).result == Result.PROCESSED
    assert handler.pending is None

    departure = Transaction.bind("log", after_buy, leave, "37.2.0.258741", timewarp=remaining)
    leave_receipt = Resolution(13, Kind.ACTIVATE, source=73, started_at_log_position=111, log_position=116)
    normal_shop = replace(after_buy, revision=14, log_position=118, shop=(Card(74, card_id="ORDINARY"),),
                          controls=(), actions=(), resolutions=(leave_receipt,))
    assert departure.observe("log", normal_shop)[0] == Result.CONFIRMED
    assert departure.observe("log", replace(normal_shop, controls=(control,)))[0] == Result.UNRESOLVED


def test_magnetic_input_requires_the_gap_to_the_left_of_the_exact_host(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from geometry import FrameProof, Rectangle, plan
    from legacy_protocol.model import Action, Card, InteractionSpec, Kind, Observation, Phase
    from model_actions import Intent
    from transactions import Transaction

    source = Card(40, card_type="MINION", controller=1, tags={"MAGNETIC": "1"})
    left = Card(41, card_type="MINION", controller=1, tags={"CARDRACE": "MECHANICAL"})
    host = replace(left, entity_id=42)
    attach = Action(Kind.PLAY, source=40, target=42, option_id=8,
                    interaction=InteractionSpec(placement="magnetize", mandatory=True))
    obs = Observation(game_id="match", build="258741", revision=5, log_position=100,
                      mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1,
                      turn=4, hand=(source,), board=(left, host), actions=(attach,))
    transaction = Transaction.bind("log", obs, attach, "37.2.0.258741")
    regions = {"entity:40": Rectangle(150, 240, 30, 30), "entity:41": Rectangle(120, 160, 20, 40),
               "entity:42": Rectangle(220, 160, 20, 40)}
    frame = FrameProof(7, "258741", "log", "match", 5, 0, 5., (350, 350), regions)
    intent = Intent(175, attach)
    with pytest.raises(ValueError, match="magnetize:42"):
        plan(intent, transaction, obs, frame, foreground=7, now=5.1)
    qualifying = replace(frame, regions={**regions, "magnetize:42": Rectangle(190, 170, 10, 20)})
    assert plan(intent, transaction, obs, qualifying, foreground=7, now=5.1).end == (195, 180)
    right = replace(frame, regions={**regions, "magnetize:42": Rectangle(250, 170, 10, 20)})
    with pytest.raises(ValueError, match="left of its host"):
        plan(intent, transaction, obs, right, foreground=7, now=5.1)


@pytest.mark.parametrize("count", [11, 12])
def test_expanded_hand_requires_exact_pixels_and_checks_the_requested_gap(monkeypatch, count):
    from dataclasses import replace

    image = pytest.importorskip("PIL.Image")
    drawing = pytest.importorskip("PIL.ImageDraw")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from controller import Controller
    from geometry import Rectangle
    from legacy_protocol.model import Action, Card, Kind, Observation, Phase, Resolution
    from live_capture import CaptureBinding, ClientCapture
    from model_actions import Intent
    from transactions import Result, Transaction

    hand = tuple(Card(100 + i, card_id="MINION", card_type="MINION", controller=1, zone="HAND", position=i+1)
                 for i in range(count))
    played = hand[-1]
    first = Card(55, card_id="FIRST", card_type="MINION", controller=1, zone="PLAY", position=1)
    advertised = Action(Kind.PLAY, source=played.entity_id, option_id=14)
    before = Observation(game_id="match", build="258741", revision=10, log_position=100, turn=6,
                         mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1,
                         board=(first,), hand=hand, actions=(advertised,))
    index = 46 + (count - 1) * 8 + 1
    mask = np.zeros(335, dtype=bool)
    mask[index] = True
    bindings = {index: Intent(index, advertised, placement=1)}
    picture = image.new("RGB", (350, 350), "#504138")
    painter = drawing.Draw(picture)
    regions = {"placement:1": Rectangle(240, 150, 26, 50)}
    for i, card in enumerate(hand):
        x = 8 + i * 24
        y = 240 + (i - count // 2) ** 2 // 3
        painter.rectangle((x, y, x + 44, y + 31), outline="#ede0be", fill="#222b48", width=3)
        regions[f"entity:{card.entity_id}"] = Rectangle(x, y, 11, 13)
    entries = tuple((card.entity_id, card.position, card.card_id) for card in hand)
    rendered = {"hand": {"ready": True, "expected": entries, "observed": entries}}
    capture = ClientCapture(picture, CaptureBinding("log", "server", "match", "258741", 10, 0, 100,
                                                    "recruit", 6, None, (), count),
                            {"window": 7, "origin": (0, 0)}, 5., 5.01, rendered)
    frame = capture.frame(regions, hand=hand)
    ambiguous = {**regions, f"entity:{played.entity_id}": regions[f"entity:{hand[-2].entity_id}"]}
    with pytest.raises(ValueError, match="distinct visible hit regions"):
        capture.frame(ambiguous, hand=hand)
    stale = replace(capture, rendered_zones={"hand": {**rendered["hand"], "observed": entries[:-1]}})
    with pytest.raises(ValueError, match="client playback do not agree"):
        stale.frame(regions, hand=hand)

    class B24Stub:
        def choose(self, features, cards, mask):
            return index

    sends = []
    controller = Controller(B24Stub(), sends.append, "37.2.0.258741")
    with pytest.raises(ValueError, match="expanded hand"):
        controller.issue(before, capture.frame(regions), None, None, mask, bindings, foreground=7, now=5.1)
    assert sends == []
    controller.issue(before, frame, None, None, mask, bindings, foreground=7, now=5.1)
    assert sends[0].start == regions[f"entity:{played.entity_id}"].center
    assert sends[0].end == (253, 175)
    assert [sample.region for sample in sends[0].press_samples] == [regions[f"entity:{card.entity_id}"] for card in hand[-2:]]
    assert controller.pending.transaction.still_authorized("log", before)

    receipt = Resolution(12, Kind.PLAY, source=played.entity_id, started_at_log_position=101, log_position=106)
    landed = replace(played, zone="PLAY", position=2)
    after = replace(before, revision=13, log_position=108, board=(first, landed), hand=hand[:-1],
                    actions=(), resolutions=(receipt,))
    transaction = controller.pending.transaction
    assert transaction.observe("log", after)[0] == Result.CONFIRMED
    wrong = replace(after, board=(replace(landed, position=1), replace(first, position=2)))
    assert transaction.observe("log", replace(wrong, client_task_list=9))[0] == Result.UNRESOLVED
    assert controller.update("log", wrong)[0] == Result.DEVIATED
    assert controller.paused and controller.pending is None and len(sends) == 1
    with pytest.raises(ValueError, match="placement"):
        Transaction.bind("log", before, advertised, "37.2.0.258741", placement=2)


def test_consumed_spell_can_continue_with_a_distinct_processed_receipt(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from legacy_protocol.model import Action, Card, Kind, Observation, Phase, Resolution
    from transactions import Result, Transaction

    source = Card(40, card_id="SPELL", controller=1, card_type="BATTLEGROUND_SPELL", zone="HAND", position=1)
    play = Action(Kind.PLAY, source=40, option_id=7)
    before = Observation(game_id="match", build="258741", revision=5, log_position=100,
                         mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1,
                         turn=4, hand=(source,), actions=(play,))
    receipt = Resolution(6, Kind.PLAY, source=40, started_at_log_position=101, log_position=105)
    after = replace(before, revision=7, log_position=108, actions=(), resolutions=(receipt,))
    transaction = Transaction.bind("log", before, play, "37.2.0.258741", placement=0)
    assert transaction.observe("log", after)[0] == Result.UNRESOLVED
    consumed = replace(after, hand=())
    assert transaction.observe("log", replace(consumed, options_pending=True))[0] == Result.UNRESOLVED
    assert transaction.observe("log", consumed)[0] == Result.PROCESSED


def test_model_only_confirms_the_selected_hero_and_finishes_inflight_when_paused(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from controller import Controller, DecisionInputs
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Action, Card, InteractionContext, Kind, Observation, Phase
    from model_actions import Intent
    from transactions import Result

    class Policy:
        def choose(self, features, cards, mask):
            return 31

    sent = []
    controller = Controller(Policy(), sent.append, "37.2.0.258741")
    heroes = (Card(21, card_id="A", card_type="HERO"), Card(22, card_id="B", card_type="HERO"))
    actions = tuple(Action(Kind.CHOOSE, card.entity_id, choice_id=8) for card in heroes)
    obs = Observation(game_id="match", build="258741", revision=5, log_position=100, ui_revision=2,
                      mode="GT_BATTLEGROUNDS", phase=Phase.CHOICE, local_player_id=1, choices=heroes,
                      interaction=InteractionContext("choice", 8, owner=1, choice_type="MULLIGAN"), actions=actions)
    frame = FrameProof(7, "258741", "log", "match", 5, 2, 5.0, (350, 350),
                       {"entity:21": Rectangle(100, 100, 20, 30), "entity:22": Rectangle(210, 100, 20, 30)},
                       log_position=100)
    mask = np.zeros(335, dtype=bool)
    mask[30:32] = True
    bindings = {30 + i: Intent(30 + i, action) for i, action in enumerate(actions)}
    decision = DecisionInputs(obs, None, None, mask, bindings)
    assert controller.step(obs, replace(frame, log_position=99), foreground=7, now=5.1, decision=decision).state == "waiting"
    assert controller.step(obs, frame, foreground=7, now=5.1, decision=decision).index == 31
    assert sent[0].start == (220, 115)
    controller.pause()
    screen = replace(frame, observed_at=5.15, selected=(21,), regions={"control:confirm": Rectangle(200, 210, 20, 30)})
    assert controller.step(obs, screen, foreground=7, now=5.2).state == "waiting"
    selected = replace(screen, selected=(22,))
    assert controller.step(obs, selected, foreground=7, now=5.2).state == "confirming"
    assert [g.kind for g in sent] == ["select", "confirm"]
    assert controller.step(obs, selected, foreground=7, now=5.21).state == "waiting"
    after = replace(obs, revision=6, log_position=105, phase=Phase.RECRUIT, choices=(), hero=heroes[1])
    after_frame = replace(frame, revision=6, log_position=105, observed_at=5.22)
    assert controller.step(after, after_frame, foreground=7, now=5.23).result == Result.CONFIRMED
    assert controller.step(after, after_frame, foreground=7, now=5.23).state == "paused"
    assert len(sent) == 2


def test_recovery_redraws_after_no_input_and_rejoins_only_a_clean_later_turn(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from controller import Controller
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Action, Kind, Observation, Phase
    from model_actions import Intent
    from transactions import Result

    class Policy:
        def choose(self, features, cards, mask):
            return 10

    sent = []

    def dispatch(gesture):
        sent.append(gesture)
        return len(sent) != 1

    controller = Controller(Policy(), dispatch, "37.2.0.258741")
    old = Action(Kind.BUY, source=42, option_id=7)
    before = Observation(game_id="match", build="258741", revision=5, log_position=100,
                         mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1,
                         turn=4, actions=(old,))
    endpoint = Rectangle(180, 220, 100, 30)
    first = FrameProof(7, "258741", "log", "match", 5, 0, 5., (350, 350),
                       {"entity:42": Rectangle(100, 100, 20, 30), "drop:hand": endpoint})
    mask = np.zeros(335, dtype=bool)
    mask[10] = True
    args = None, None, mask, {10: Intent(10, old)}
    controller.issue(before, first, *args, foreground=7, now=5.1)
    assert controller.update("log", before)[0] == Result.UNSENT
    with pytest.raises(ValueError, match="fresh observed frame"):
        controller.issue(before, first, *args, foreground=7, now=5.11)
    controller.issue(before, replace(first, observed_at=5.2), *args, foreground=7, now=5.22)
    controller.pause()
    observed = replace(before, revision=6, log_position=101)
    frame = replace(first, revision=6, observed_at=5.3)
    assert controller.recover_recruit(observed, frame, foreground=7, now=5.31)[0] == Result.UNRESOLVED
    later_action = replace(old, source=53, option_id=8)
    later = replace(observed, turn=5, actions=(later_action,))
    assert controller.recover_recruit(replace(later, options_pending=True), frame,
                                      foreground=7, now=5.31)[0] == Result.UNRESOLVED
    assert controller.recover_recruit(later, replace(frame, selected=(53,)),
                                      foreground=7, now=5.31)[0] == Result.UNRESOLVED
    assert controller.recover_recruit(later, frame, foreground=7, now=5.31)[0] == Result.RETIRED
    assert controller.paused and len(sent) == 2
    controller.resume()
    frame = replace(frame, observed_at=5.4, regions={"entity:53": Rectangle(200, 100, 20, 30), "drop:hand": endpoint})
    controller.issue(later, frame, None, None, mask, {10: Intent(10, later_action)}, foreground=7, now=5.41)
    assert sent[-1].start == (210, 115)


def test_loop_keeps_unverified_input_across_disconnect_and_rejoins_same_match(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from controller import Controller, DecisionInputs
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Action, Kind, Observation, Phase
    from model_actions import Intent
    from transactions import Result

    class B24Stub:
        calls = 0

        def choose(self, features, cards, mask):
            self.calls += 1
            return 10

    gestures = []

    def dispatch(gesture):
        gestures.append(gesture)
        if len(gestures) == 1:
            raise OSError("Disconnected after mouse press")
        return True

    policy = B24Stub()
    controller = Controller(policy, dispatch, "37.2.0.258741")
    old = Action(Kind.BUY, 42, option_id=7)
    before = Observation(game_id="power-1", build="258741", revision=41, log_position=510,
                         mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT, local_player_id=1, turn=6, actions=(old,))
    endpoint = Rectangle(180, 220, 100, 30)
    first = FrameProof(7, "258741", "file-1", before.game_id, 41, 0, 5., (350, 350),
                       {"entity:42": Rectangle(100, 100, 20, 30), "drop:hand": endpoint},
                       match_token="same-server-match", log_position=510)
    mask = np.zeros(335, dtype=bool)
    mask[10] = True
    decision = DecisionInputs(before, None, None, mask, {10: Intent(10, old)})
    outcome = controller.step(before, first, foreground=7, now=5.1, decision=decision)
    assert outcome.detail == "input_delivery_unverified" and len(gestures) == 1
    assert controller.step(before, None, foreground=7, now=5.2).state == "waiting"
    assert controller.pending is not None
    controller.pause()

    new = Action(Kind.BUY, 53, option_id=8)
    later = replace(before, game_id="power-2", revision=12, log_position=45, turn=7, actions=(new,))
    later_frame = replace(first, session="file-2", game_id=later.game_id, revision=12, log_position=45,
                          observed_at=5.25, regions={"entity:53": Rectangle(200, 100, 20, 30), "drop:hand": endpoint})
    invalid = controller.step(later, replace(later_frame, match_token="other-match"), foreground=7, now=5.3)
    assert invalid.result == Result.STALE and controller.pending is not None
    torn = controller.step(replace(later, options_pending=True), later_frame, foreground=7, now=5.31)
    assert torn.result == Result.STALE and controller.pending is not None
    provision = controller.step(later, later_frame, foreground=7, now=5.32)
    assert provision.result == Result.RETIRED and controller.pending is None
    assert controller.paused and len(gestures) == 1

    controller.resume()
    next_frame = replace(later_frame, observed_at=5.33)
    assert controller.step(later, next_frame, foreground=7, now=5.35, decision=decision).state == "waiting"
    fresh = DecisionInputs(later, None, None, mask, {10: Intent(10, new)})
    assert controller.step(later, next_frame, foreground=7, now=5.35, decision=fresh).state == "dispatched"
    assert policy.calls == 2 and [gesture.start for gesture in gestures] == [(110, 115), (210, 115)]


def test_linked_shop_quotes_require_a_unique_friendly_control(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.projection import linked_shop_quotes
    quote=dict(controller=5,zone='PLAY',card_id='TB_BaconShop_DragBuy',tags={'2442':'61'},cost=2)
    from legacy_client.live.builds import LOG_BUILDS
    import json
    profile = Path(__file__).resolve().parents[1] / 'desktop/legacy_client/258741.json'
    assert tuple(json.loads(profile.read_bytes())['allowed_builds']) == LOG_BUILDS
    data=dict(build='260747',local_player_id=5,shop=[{'entity_id':61}],controls=[quote])
    for build in LOG_BUILDS:
        assert linked_shop_quotes(dict(data, build=build)) == {61:2}
    assert linked_shop_quotes(dict(data, build='260748')) == {}
    assert linked_shop_quotes({**data,'controls':[quote,dict(quote,cost=3)]})=={}
    assert linked_shop_quotes({**data,'controls':[dict(quote,controller=7)]})=={}
    assert linked_shop_quotes({**data,'shop':[{'entity_id':62}]})=={}
