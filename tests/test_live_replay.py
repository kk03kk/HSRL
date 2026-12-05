import json
from pathlib import Path
import sys

import pytest


def test_time_management_uses_owned_ordered_branches_and_a_matching_server_receipt(monkeypatch):
    from dataclasses import replace

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'tools/live_replay'))
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from legacy_protocol.model import Action, Card, InteractionSpec, InteractionStage, Kind, Observation, OptionSubmission, Phase, Resolution
    from live_replay_audit import branch_receipt
    from model_actions import time_management_branches

    parent = Card(20, 'BG31_881', controller=2, zone='HAND', position=1, card_type='SPELL')
    row = tuple(Card(eid, cid, controller=2, zone='SETASIDE', tags={'PARENT_CARD': '20'})
                for eid, cid in ((21, 'BG31_881t'), (22, 'BG31_881t2')))
    stages = tuple(InteractionStage('branch', 'candidate', card.entity_id) for card in row)
    actions = tuple(Action(Kind.PLAY, 20, option_id=5, sub_option_id=slot,
                           interaction=InteractionSpec((*stages, InteractionStage('branch', 'choose', entity)), mandatory=True))
                    for slot, entity in ((1, 22), (0, 21)))
    before = Observation(game_id='power-1', mode='GT_BATTLEGROUNDS', phase=Phase.RECRUIT, turn=9, local_player_id=2,
                         hand=(parent,), branches=row, actions=actions, ready=True, log_position=100)
    layout = {'N_HAND': 16, 'N_POS': 7, 'A_PLAY': 46, 'A_CHOOSE': 30}
    options = time_management_branches(before, layout)
    assert [(intent.index, intent.action.sub_option_id) for intent in options[46]] == [(30, 0), (31, 1)]
    assert time_management_branches(replace(before, actions=actions[:1]), layout) == {}
    assert time_management_branches(replace(before, branches=(row[0], replace(row[1], tags={'PARENT_CARD': '19'}))), layout) == {}

    receipt = Resolution(1, Kind.PLAY, source=20, sub_option_id=1, origin='server_power', complete=True,
                         started_at_log_position=105, log_position=108)
    after = replace(before, hand=(), log_position=109, client_submission_floor=99, client_submissions=(101,),
                    client_option_submission=OptionSubmission(101, 5, 1, None, 0), resolutions=(receipt,))
    checked = branch_receipt(before, after, options)
    assert (checked['model_branch_slot'], checked['target_branch'], checked['receipt_cursor']) == (31, 22, 108)
    assert branch_receipt(before, replace(after, resolutions=(replace(receipt, sub_option_id=0),)), options) is None
    assert branch_receipt(before, replace(after, hand=before.hand), options) is None
    assert branch_receipt(before, replace(after, client_submissions=(101, 102)), options) is None


@pytest.mark.parametrize('reference', [
    '27', '[entityName=Old Card id=27 zone=HAND zonePos=1 cardId=OLD player=1]',
])
def test_transformed_card_drops_old_characteristics_and_options(monkeypatch, reference):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from legacy_protocol.power import PowerState

    state = PowerState(1)

    def push(body, method='GameState.DebugPrintPower'):
        state.feed(f'D 02:00:00.0000000 {method}() - {body}')

    push('CREATE_GAME')
    push('FULL_ENTITY - Creating ID=27 CardID=OLD')
    for tag, value in {'CARDTYPE': 'MINION', 'ATK': '9', 'HEALTH': '7', 'DAMAGE': '3',
                       'CONTROLLER': '1', 'ZONE': 'HAND', 'ZONE_POSITION': '1',
                       'DIVINE_SHIELD': '1', 'TAUNT': '1', 'ATTACHED': '1'}.items():
        push(f'tag={tag} value={value}')
    push('id=14', 'GameState.DebugPrintOptions')
    push('option 1 type=POWER mainEntity=27 error=NONE', 'GameState.DebugPrintOptions')
    push(f'CHANGE_ENTITY - Updating Entity={reference} CardID=NEW')

    changed = state.entities[27].card()
    assert (changed.entity_id, changed.card_id, changed.name) == (27, 'NEW', '')
    assert (changed.zone, changed.position, changed.controller) == ('HAND', 1, 1)
    assert changed.card_type == '' and changed.attack is None and changed.health is None
    assert changed.tags == {'CONTROLLER': '1', 'ZONE': 'HAND', 'ZONE_POSITION': '1'}
    assert state.options_pending and state.options == [] and state.current_option is None

    for tag, value in {'CARDTYPE': 'MINION', 'ATK': '2', 'HEALTH': '4', 'TAUNT': '1'}.items():
        push(f'tag={tag} value={value}')
    observed = state.entities[27].card()
    assert (observed.attack, observed.health, observed.tags.get('TAUNT')) == (2, 4, '1')
    assert 'DIVINE_SHIELD' not in observed.tags
    assert state.options_pending
    push('id=15', 'GameState.DebugPrintOptions')
    push('option 1 type=POWER mainEntity=27 error=NONE', 'GameState.DebugPrintOptions')
    assert not state.options_pending and state.options[0]['entity'] == 27

    push('SHOW_ENTITY - Updating Entity=27 CardID=NEW')
    push('tag=HEALTH value=5')
    revealed = state.entities[27].card()
    assert (revealed.attack, revealed.health, revealed.tags.get('TAUNT')) == (2, 5, '1')
    assert not state.options_pending


def test_client_playback_waits_for_transformed_card_type(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from legacy_protocol.client_objects import ClientObjects
    from legacy_protocol.model import Card, Observation

    playback = ClientObjects()
    method = 'PowerTaskList.DebugPrintPower'
    reference = '[entityName=Old Card id=27 zone=HAND zonePos=1 cardId=OLD player=1]'
    playback.feed(method, f'SHOW_ENTITY - Updating Entity={reference} CardID=OLD', 1)
    playback.feed(method, 'tag=CARDTYPE value=MINION', 2)
    desired = Observation(local_player_id=1, hand=(Card(27, 'NEW', controller=1, zone='HAND',
                                                       position=1, card_type='SPELL'),))
    playback.feed(method, f'CHANGE_ENTITY - Updating Entity={reference} CardID=NEW', 3)
    assert not playback.inspect(desired, 'hand')['ready']
    playback.feed(method, 'tag=CARDTYPE value=SPELL', 4)
    assert playback.inspect(desired, 'hand')['ready']


def test_client_playback_requires_bob_and_retained_slots_for_an_empty_shop(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from legacy_protocol.client_objects import ClientObjects
    from legacy_protocol.model import Card, Observation

    playback = ClientObjects()
    method = 'PowerTaskList.DebugPrintPower'
    empty = Observation(local_player_id=1)

    def push(*lines):
        for line in lines:
            playback.feed(method, line, playback.position + 1)

    push('CREATE_GAME', 'FULL_ENTITY - Creating ID=45 CardID=OLD_ARCHIVED', 'tag=ZONE value=4')
    assert not playback.inspect(empty, 'shop')['ready']
    push('FULL_ENTITY - Creating ID=62 CardID=TB_BaconShopBob_SKIN_G', 'tag=CARDTYPE value=HERO',
         'tag=ZONE value=PLAY', 'tag=CONTROLLER value=12', 'tag=ZONE_POSITION value=0',
         'FULL_ENTITY - Creating ID=79 CardID=OFFER', 'tag=CARDTYPE value=4',
         'tag=ZONE value=1', 'tag=CONTROLLER value=12', 'tag=ZONE_POSITION value=1')
    offer = Observation(local_player_id=1, shop=(Card(79, 'OFFER', controller=12, zone='PLAY',
                                                       position=1, card_type='MINION'),))
    assert playback.inspect(offer, 'shop')['ready']
    assert not playback.inspect(empty, 'shop')['ready'] and playback.positioned == {79}
    frozen = playback.snapshot()

    push('TAG_CHANGE Entity=79 tag=ZONE value=4')
    assert playback.inspect(empty, 'shop')['ready'] and not playback.positioned
    assert frozen.inspect(offer, 'shop')['ready'] and not frozen.inspect(empty, 'shop')['ready']
    push('TAG_CHANGE Entity=79 tag=ZONE value=PLAY')
    assert playback.inspect(offer, 'shop')['ready']
    push('FULL_ENTITY - Creating ID=79 CardID=HIDDEN')
    assert playback.inspect(empty, 'shop')['ready'] and not playback.positioned
    push('TAG_CHANGE Entity=62 tag=ZONE value=SETASIDE')
    assert not playback.inspect(empty, 'shop')['ready']
    push('RESET_GAME')
    assert not playback.inspect(empty, 'shop')['ready'] and not playback.bob_controllers


def test_transformed_shop_quote_invalidates_even_when_buy_was_unavailable(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from legacy_protocol.power import PowerState

    state = PowerState(1)
    messages = [
        ('Power', 'CREATE_GAME'),
        ('Options', 'id=14'),
        ('Options', 'option 1 type=POWER mainEntity=12 error=NONE'),
        ('Options', 'subOption 1 entity=12 error=NONE'),
        ('Options', 'target 0 entity=27 error=NOT_ENOUGH_MANA'),
        ('Power', 'CHANGE_ENTITY - Updating Entity=39 CardID=OTHER'),
    ]
    for method, body in messages:
        state.feed(f'D 02:00:00.0000000 GameState.DebugPrint{method}() - {body}')
    assert not state.options_pending and state.options[0]['sub_options'][0]['target_rows']

    state.feed('D 02:00:00.0001000 GameState.DebugPrintPower() - CHANGE_ENTITY - Updating Entity=27 CardID=UPDATED')
    assert state.options_pending and state.options == [] and state.current_sub_option is None


def test_choice_header_blocks_recruit_and_foreign_packets_do_not_close_it(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from legacy_protocol.model import Kind, Phase
    from legacy_protocol.power import PowerState

    state = PowerState(1)

    def push(method, *rows):
        for body in rows:
            state.feed(f'D 02:00:00.0000000 GameState.DebugPrint{method}() - {body}')

    push('Power', 'CREATE_GAME', 'Player EntityID=2 PlayerID=1', 'tag=RESOURCES value=3',
         'FULL_ENTITY - Creating ID=30 CardID=TB_BaconShop_8p_Reroll_Button',
         'tag=CONTROLLER value=1', 'tag=CARDTYPE value=GAME_MODE_BUTTON', 'tag=ZONE value=PLAY')
    push('Game', 'GameType=GT_BATTLEGROUNDS')
    push('Options', 'id=3', 'option 0 type=POWER mainEntity=30 error=NONE')
    assert {action.kind for action in state.observe().actions} == {Kind.REFRESH}

    push('EntityChoices', 'id=10 PlayerId=1 ChoiceType=GENERAL CountMin=1 CountMax=1')
    opened = state.observe()
    assert opened.phase == Phase.CHOICE and not opened.ready and not opened.actions
    assert state.options_pending
    push('EntityChoices', 'Entities[0]=41')
    unresolved = state.observe()
    assert not unresolved.ready and not unresolved.actions
    assert 'state_health:choice_packet_has_unresolved_entities' in unresolved.warnings
    push('Power', 'FULL_ENTITY - Creating ID=41 CardID=OFFER', 'tag=CARDTYPE value=MINION')
    assert [action.source for action in state.observe().actions] == [41]

    push('EntityChoices', 'id=10 PlayerId=2 ChoiceType=GENERAL CountMin=1 CountMax=1', 'Entities[0]=42')
    push('EntitiesChosen', 'id=10 PlayerId=2 EntitiesCount=1')
    assert state.observe().ready and [action.source for action in state.observe().actions] == [41]
    push('EntitiesChosen', 'Entities[0]=42', 'id=10 EntitiesCount=0')
    assert state.observe().interaction.owner == 1
    push('Options', 'id=4', 'option 0 type=POWER mainEntity=30 error=NONE')
    assert state.options_pending and not state.options

    push('EntitiesChosen', 'id=10 PlayerId=1 EntitiesCount=1')
    closed = state.observe()
    assert closed.phase == Phase.RECRUIT and not closed.ready and not closed.actions
    push('EntitiesChosen', 'Entities[0]=41')
    assert state.observe().options_pending and not state.observe().actions
    push('Options', 'id=5', 'option 0 type=POWER mainEntity=30 error=NONE')
    ready = state.observe()
    assert ready.ready and not ready.options_pending and ready.actions[0].kind == Kind.REFRESH


@pytest.mark.parametrize(
    ("preview_alias", "release_dbf", "expected_status", "expected_index"),
    [(None, 10, "dbf", 1), ("BGTEST_10", 11, "identity_conflict", None)],
)
def test_release_identity_flows_to_log_replay(
    monkeypatch, tmp_path, preview_alias, release_dbf, expected_status, expected_index
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    import rehearse

    paths = {
        "catalog": [{"id": "PRE15_10", "kind": "minion", "dbf": 10, "official_id": preview_alias}],
        "release-cards": [{"id": "BGTEST_10", "dbfId": release_dbf}],
        "layout-receipt": {"layout": {}},
    }
    output = tmp_path / "report.json"
    args = ["rehearse.py", "--power-log", str(tmp_path / "Power.log"), "--out", str(output)]
    for option, document in paths.items():
        path = tmp_path / f"{option}.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        args += [f"--{option}", str(path)]

    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(
        rehearse, "replay", lambda path, index, layout, player_id: {"release_index": index.get("BGTEST_10")}
    )
    rehearse.main()

    report = json.loads(output.read_bytes())
    assert report["release_mapping"]["rows"][0]["status"] == expected_status
    assert report["log_rehearsal"]["release_index"] == expected_index


@pytest.mark.parametrize("golden_type", [4, 5])
def test_zero_dbf_golden_uses_verified_normal_relationship(monkeypatch, golden_type):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from hsdata_release import audit, GOLDEN_TAG

    stats = {"atk": 0, "hp": 0, "tier": 0, "cost": 0}
    stable = [
        {"id": "PRE15_10", "dbf": 10, "kind": "minion", **stats},
        {"id": "PRE15_10_G", "dbf": 0, "kind": "minion", "normal": "PRE15_10", **stats},
    ]
    definitions = {
        "BGTEST_10": {"id": "BGTEST_10", "dbf": 10, "tags": {"CARDTYPE": 4, GOLDEN_TAG: 11}},
        "BGTEST_10_G": {"id": "BGTEST_10_G", "dbf": 11, "tags": {"CARDTYPE": golden_type}},
    }
    catalog, mapped = audit(stable, definitions)
    assert [row["id"] for row in catalog] == [row["id"] for row in stable]
    assert catalog[0]["official_id"] == "BGTEST_10"
    if golden_type == 4:
        assert mapped[1]["status"] == "golden_relationship"
        assert catalog[1]["official_id"] == "BGTEST_10_G"
    else:
        assert mapped[1]["status"] == "card_type_conflict"
        assert "official_id" not in catalog[1]


def test_hero_skin_needs_a_matching_parent_and_power(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from hsdata_release import hero_skin_aliases
    from rehearse import replay_index

    stable = [{"id": "HERO", "kind": "hero"}]
    mapped = [{"release_id": "HERO", "release_dbf": 30}]

    def definition(card_id, power, parent):
        return {"id": card_id, "tags": {"CARDTYPE": 3, "BACON_SKIN": 1,
                                        "BACON_SKIN_PARENT_ID": parent, "HERO_POWER": power}}

    rows = {
        "HERO": {"id": "HERO", "tags": {"CARDTYPE": 3, "HERO_POWER": 41}},
        "SAFE": definition("SAFE", 41, 30),
        "ALTERED_POWER": definition("ALTERED_POWER", 42, 30),
        "WRONG_HERO": definition("WRONG_HERO", 41, 31),
    }
    aliases = hero_skin_aliases(stable, mapped, rows)
    assert aliases == {"SAFE": "HERO"}
    assert replay_index(stable, (), (), aliases) == {"HERO": 1, "SAFE": 1}


def test_ucha_monkeys_share_the_engine_slot_only_with_reciprocal_definitions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from hsdata_release import GOLDEN_TAG, NORMAL_TAG, audit
    from rehearse import replay_index

    stats = {"atk": 2, "hp": 2, "tier": 1, "cost": 0}
    stable = [{"id": "PRE15_136214", "dbf": 136214, "kind": "minion", **stats},
              {"id": "S15_MONKEY", "dbf": 0, "kind": "minion", **stats}]
    definitions = {
        cid: {"id": cid, "dbf": dbf, "tags": {"CARDTYPE": 4, **links}}
        for cid, dbf, links in (("BG37_330", 136214, {}), ("BG37_330t", 136216, {GOLDEN_TAG: 136217}),
                               ("BG37_330_Gt", 136217, {NORMAL_TAG: 136216}))
    }
    catalog, mapped = audit(stable, definitions)
    assert mapped[1]["status"] == "shared_engine_token"
    aliases = {alias: mapped[1]["stable_id"] for alias in mapped[1]["aliases"]}
    index = replay_index(catalog, (), (), aliases)
    assert index["S15_MONKEY"] == index["BG37_330t"] == index["BG37_330_Gt"] == 2

    definitions["BG37_330_Gt"]["tags"][NORMAL_TAG] = 135999
    catalog, mapped = audit(stable, definitions)
    assert mapped[1]["status"] == "unresolved"
    assert "official_id" not in catalog[1]
