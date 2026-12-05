"""Audit the release policy contract against saved logs and matched screenshots."""

import argparse
from collections import Counter, defaultdict
from dataclasses import fields
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

from live_capture import CaptureBinding, ClientCapture
from live_session import B24, CLIENT_BUILD, LiveLog, RELEASE
from release_deployment import OfficialDeployment, ReleasePolicy


def opening(capture, state, observation, replay, policy, ocr):
    from geometry import plan
    from hero_screen import HeroOpening
    from hero_selection import hero_inputs, hero_lobby_from_panel
    from model_actions import Intent
    from transactions import Transaction

    screen = HeroOpening.read(capture, observation, ocr, clock=lambda: capture.finished_at)
    frame = screen.portraits.selection_frame(capture, observation, screen.area)
    lobby = hero_lobby_from_panel(state, observation, frame, screen.race_panel.text,
                                 foreground=frame.window, now=capture.finished_at, deities=replay.deities)
    features, cards, mask, actions = hero_inputs(observation, lobby, replay.index, replay.layout)
    index = policy.choose(features, cards, mask)
    action = actions[index]
    bound = Transaction.bind(frame.session, observation, action, CLIENT_BUILD, match_token=frame.match_token)
    gesture = plan(Intent(index, action), bound, observation, frame, foreground=frame.window, now=capture.finished_at)
    return {'races': lobby.races, 'deity': lobby.deity, 'portraits': len(screen.portraits.boxes),
            'legal_actions': len(actions), 'model_action': index, 'selected_entity': action.source,
            'proposed_point': gesture.start}


def receipts(paths):
    grouped = defaultdict(list)
    for path in paths:
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row.get('capture_path') and row['capture_binding']['phase'] in ('choice', 'recruit'):
                grouped[row['capture_binding']['cursor']].append(row)
    return grouped


def load_capture(row, observation):
    from PIL import Image

    saved = row['capture_binding']
    context = observation.interaction
    actual = (observation.game_id, observation.build, observation.revision, observation.ui_revision,
              observation.log_position, observation.phase, observation.turn, context.request_id if context else None,
              [card.entity_id for card in observation.choices])
    keys = ('game_id', 'build', 'revision', 'ui_revision', 'cursor', 'phase', 'turn', 'request', 'choices')
    if actual != tuple(saved[name] for name in keys):
        raise ValueError('Capture receipt does not match its Power.log cursor')
    payload = Path(row['capture_path']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != row['capture_sha256']:
        raise ValueError('Saved capture hash differs from its receipt')
    with Image.open(BytesIO(payload)) as loaded:
        image = loaded.convert('RGB')
    if list(image.size) != row['capture_size']:
        raise ValueError('Saved capture dimensions differ from its receipt')
    binding = CaptureBinding(**{f.name: tuple(saved[f.name]) if f.name == 'choices' else saved[f.name]
                                for f in fields(CaptureBinding)})
    return ClientCapture(image, binding, row['viewport'], 1., 1.05, row.get('rendered_zones'))


def recruit_coverage(replay, observation, report):
    from model_actions import intents, targeted_spell
    from public_fields import recruit_fields
    from public_opponents import public_opponent_facts
    from recruit_cards import missing_fields, recruit_cards

    state = replay.state
    if (observation.phase != 'recruit' or not observation.ready or observation.options_pending
            or observation.local_player_id not in range(1, 9)):
        return
    report['option_groups'] += 1
    report['turns'][observation.turn] += 1
    _, _, missing = recruit_fields(state, observation)
    _, roster = public_opponent_facts(state, observation)
    report['missing_globals'].update(set(missing) - roster.keys())
    for zone in ('hand', 'board', 'shop'):
        report['unmapped_cards'].update(card.card_id for card in getattr(observation, zone) if card.card_id not in replay.index)
    try:
        zones = recruit_cards(state, observation, replay.layout, replay.index, replay.definitions)
        mapped = {intent.action for intent in intents(observation, replay.layout).values()}
    except ValueError as error:
        report['projection_errors'][str(error)] += 1
        return
    report['missing_card_fields'].update('.'.join(part for part in key.split('.') if not part.startswith('entity:'))
                                         for key in missing_fields(zones))
    for card in zones['shop'].values():
        if 'cost' in card:
            report['quoted_shop_tiles'][card['card_id'], card['cost']] += 1
    for card in zones['board'].values():
        if card.get('mission_progress', 0) > 0:
            report['mission_progress'][card['card_id'], card['mission_progress']] += 1
    for action in observation.actions:
        if action in mapped or action.kind in ('reorder', 'cancel', 'end'):
            continue
        source = state.entities.get(action.source)
        card = source.card_id if source else ''
        if targeted_spell(observation, action):
            report['target_spell_candidates'][card] += 1
        else:
            report['unmapped_actions'][action.kind, card, action.sub_option_id is not None] += 1


def branch_receipt(before, after, options):
    from legacy_protocol.model import Kind
    from transactions import submissions_since

    sent = after.client_option_submission
    if (sent is None or sent.target is not None or sent.position != 0 or before.game_id != after.game_id
            or before.turn != after.turn or before.local_player_id != after.local_player_id
            or submissions_since(after, before.log_position) != (sent.log_position,)):
        return None
    chosen = [(play, intent) for play, branches in options.items() for intent in branches
              if (intent.action.option_id, intent.action.sub_option_id) == (sent.option_id, sent.sub_option_id)]
    if len(chosen) != 1:
        return None
    play, intent = chosen[0]
    completed = [receipt for receipt in after.resolutions if receipt.complete and receipt.origin == 'server_power'
                 and receipt.kind == Kind.PLAY and receipt.source == intent.action.source and receipt.target is None
                 and receipt.sub_option_id == sent.sub_option_id and receipt.started_at_log_position is not None
                 and receipt.log_position is not None and sent.log_position < receipt.started_at_log_position
                 <= receipt.log_position <= after.log_position]
    if len(completed) != 1 or any(card.entity_id == intent.action.source for card in after.hand):
        return None
    return {'turn': before.turn, 'options_cursor': before.log_position, 'submission_cursor': sent.log_position,
            'receipt_cursor': completed[0].log_position, 'card_id': 'BG31_881', 'source': intent.action.source,
            'target_branch': intent.action.interaction.stages[-1].target, 'model_play_slot': play,
            'model_branch_slot': intent.index, 'selected_sub_option': sent.sub_option_id}


def audit(power, journals, policy=None, deployment=None):
    replay = LiveLog(deployment=deployment)
    from hero_selection import owned_hero_offer
    from discover_screen import discover_frame
    from log_tail import event_time
    from model_actions import intents, targeted_spell, time_management_branches
    from public_fields import recruit_fields
    from public_opponents import public_opponent_facts
    from recruit_inputs import discover_source
    from timewarp import observed_timewarp_depletion, observed_timewarp_menu, observed_timewarp_purchase

    state = replay.state
    grouped = receipts(journals)
    if journals and not grouped:
        raise ValueError('No saved recruit or choice captures were provided')
    result = {'opening': [], 'timewarp': [], 'timewarp_purchases': [], 'timewarp_depletions': [], 'discover': [], 'recruit_turns': {},
              'choose_one_receipts': [],
              'capture_errors': [], 'input_sent': False}
    coverage = {name: Counter() for name in ('turns', 'missing_globals', 'missing_card_fields', 'unmapped_cards',
                                             'target_spell_candidates', 'unmapped_actions', 'quoted_shop_tiles',
                                             'mission_progress', 'projection_errors')}
    coverage['option_groups'] = 0
    counters = defaultdict(Counter)
    markets = {}
    source_hash = hashlib.sha256()
    ocr = None
    in_options = False
    held_branches = None
    anchor = power.stat().st_mtime
    with power.open('rb') as stream:
        for cursor, raw in enumerate(stream, 1):
            source_hash.update(raw)
            if not raw.endswith(b'\n'):
                result['partial_tail_ignored'] = True
                break
            line = raw.decode('utf-8-sig' if cursor == 1 else 'utf-8')
            if (markets and 'GameState.DebugPrintPower()' in line
                    and 'Entity=GameEntity tag=BACON_ALT_TAVERN_IN_PROGRESS value=0' in line):
                before, previous_menu = markets[max(markets)]
                if payment := observed_timewarp_depletion(state, before, previous_menu):
                    result['timewarp_depletions'].append({'turn': before.turn, **payment})
            option_line = 'GameState.DebugPrintOptions()' in line
            if in_options and not option_line:
                offered = state.observe()
                recruit_coverage(replay, offered, coverage)
                try:
                    options = time_management_branches(offered, replay.layout)
                except ValueError:
                    options = {}
                held_branches = (offered, options) if options else None
            in_options = option_line
            generation = state.generation
            state.feed(line)
            if state.generation != generation:
                replay.created_at = event_time(line, anchor)
                replay.outcome = replay.outcome_at = None
                markets.clear()
                held_branches = None
            if (held_branches is not None and state.client_option_submission is not None
                    and state.client_option_submission.sub_option_id is not None
                    and 'GameState.DebugPrintPower() -' in line and 'BLOCK_END' in line):
                before, options = held_branches
                if receipt := branch_receipt(before, state.observe(), options):
                    result['choose_one_receipts'].append(receipt)
                    held_branches = None
            replay.record_outcome(line, anchor)
            if cursor not in grouped:
                continue
            current = state.observe()
            for row in grouped.pop(cursor):
                try:
                    capture = load_capture(row, current)
                    if owned_hero_offer(current):
                        if ocr is None:
                            from lobby_screen import load_ocr

                            sys.path.append(str(RELEASE / 'ocr-site'))
                            ocr = load_ocr()
                        if policy is None:
                            policy = B24()
                        result['opening'].append({'cursor': cursor, **opening(capture, state, current, replay, policy, ocr)})
                    elif menu := observed_timewarp_menu(state, current):
                        result['timewarp'].append({'turn': current.turn, 'cursor': cursor, **menu})
                        if (prior := markets.get(menu['visit'])) is not None:
                            if payment := observed_timewarp_purchase(*prior, current, menu):
                                result['timewarp_purchases'].append({'turn': current.turn, **payment})
                        markets[menu['visit']] = current, menu
                    elif source := discover_source(state, current, replay.index, replay.definitions):
                        row_proof = {'turn': current.turn, 'cursor': cursor, 'source': source.card_id,
                                     'candidates': len(current.choices)}
                        try:
                            frame = discover_frame(capture, current)
                        except ValueError as error:
                            row_proof['wait'] = str(error)
                        else:
                            row_proof['regions'] = {name: box.center for name, box in frame.regions.items()}
                        result['discover'].append(row_proof)
                    elif current.phase == 'recruit':
                        counts = counters[current.turn]
                        counts['frames'] += 1
                        _, _, missing = recruit_fields(state, current)
                        _, roster = public_opponent_facts(state, current)
                        unverified = len(set(missing) - roster.keys())
                        counts['min_unverified_globals'] = min(unverified, counts.get('min_unverified_globals', unverified))
                        ready = row.get('layout_rows_ready') or ()
                        counts['all_card_rows_aligned'] += {zone for zone, _ in ready} == {'hand', 'shop', 'board'}
                        try:
                            bound = {intent.action for intent in intents(current, replay.layout).values()}
                        except ValueError:
                            counts['unverified_option_slot_order'] += 1
                        else:
                            pending = {str(action.kind) for action in current.actions if action not in bound
                                       and action.kind not in ('reorder', 'cancel', 'end') and not targeted_spell(current, action)}
                            counts.update(f'unmapped:{kind}' for kind in pending)
                except ValueError as error:
                    result['capture_errors'].append({'cursor': cursor, 'reason': str(error)})

    network = power.with_name('GameNetLogger.log')
    if network.is_file():
        payload = network.read_bytes()
        for line in payload.decode('utf-8-sig').splitlines():
            replay.network.feed(line, network.stat().st_mtime)
        result['network'] = {'sha256': hashlib.sha256(payload).hexdigest(), 'final_state': replay.network.status,
                             'reconnect_routes': payload.count(b'reconnecting=True'),
                             'settlement_log_confirmed': replay.network.closed_match(replay.created_at, replay.outcome_at)}
    for key in ('quoted_shop_tiles', 'mission_progress', 'unmapped_actions'):
        coverage[key] = [{'key': values, 'count': count} for values, count in sorted(coverage[key].items())]
    end = state.observe()
    result.update(power_sha256=source_hash.hexdigest(), log_lines=state.power_lines, coverage=coverage,
                  log_generations=state.generation, unvisited_cursors=sorted(grouped),
                  final_phase=end.phase, final_turn=end.turn, outcome=replay.outcome,
                  recruit_turns=dict(sorted(counters.items())))
    if policy is not None:
        result['model_engine'] = policy.engine.build_info()['source_hash']
        result['model'] = getattr(policy, 'name', 'historical B24')
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--power', type=Path, required=True)
    cli.add_argument('--journals', type=Path, nargs='+', default=[])
    cli.add_argument('--model', help='Use a synchronized release model for captured openings')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    deployment = OfficialDeployment.open() if args.model else None
    policy = ReleasePolicy(args.model, deployment) if args.model else None
    result = audit(args.power, args.journals, policy, deployment)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    if result['capture_errors'] or result['unvisited_cursors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
