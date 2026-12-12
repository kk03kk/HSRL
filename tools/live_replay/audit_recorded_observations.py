"""Cross-check archived decision-time public observations against Power.log."""
import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'desktop'))
from legacy_client.live.logs import LogReader
from legacy_client.live.actions import bind_actions
from legacy_client.live.projection import hand_item_evidence, linked_shop_quotes, public_hand_lock


def audit(folder):
    power, = (folder / 'session-archives').glob('*/raw/*/Power.log')
    reader = LogReader(folder)
    reader.state.balanced_async_blocks = True
    differences, estimates, model_diffs = Counter(), Counter(), Counter()
    examples = {}
    numeric_details = []
    shop_quotes_checked = 0
    binding_counts = Counter()
    binding_delta = Counter()
    windows = {}
    receipts = {}
    physical = set()
    for item in map(json.loads, (folder/'actions.jsonl').read_text(encoding='utf8').splitlines()):
        if item.get('physical'):
            physical.add(item['decision_id'])
        if item.get('outcome')=='applied':
            receipts[item['decision_id']] = item['received_at_log_position']
    submissions = []
    metadata = {}
    def feed(line):
        reader.feed(line.rstrip(), anchor=anchor)
        if 'GameState.SendOption() - selectedOption=' in line:
            sent = reader.state.last_option_submission or {}
            submissions.append((reader.state.power_lines, 'option', sent.get('source'), sent.get('target'), sent.get('option_id')))
            entity = reader.state.entities.get(sent.get('source'))
            player = reader.state.entities.get(reader.state.players.get(reader.state.local_player_id))
            metadata[reader.state.power_lines] = dict(card=entity.card_id if entity else None,
                    zone=entity.tags.get('ZONE') if entity else None, position=sent.get('position'),
                    turn=player.tags.get('TURN') if player else None)
        elif 'GameState.SendChoices()' in line and 'm_chosenEntities[' in line:
            chosen = re.search(r'\bid=(\d+)\b',line)
            submissions.append((reader.state.power_lines, 'choice', int(chosen[1]) if chosen else None, None, None))
    rows = 0
    anchor = power.stat().st_mtime
    with gzip.open(folder / 'decisions-full.jsonl.gz', 'rt', encoding='utf8') as records, power.open(encoding='utf-8-sig') as lines:
        for line in records:
            row = json.loads(line)
            if row.get('event') != 'decision':
                continue
            snap = row['snapshot']
            old = snap['client']
            decision_id = row['decision_id']
            windows[decision_id] = (old['log_position'], receipts.get(decision_id),
                                    row['decision']['binding'], row['parent_decision_id'])
            rebound = json.loads(json.dumps([asdict(b) for b in bind_actions(snap)]))
            by_action = lambda items: {b['action']:b for b in items}
            binding_counts['same_legal_bindings' if by_action(rebound)==by_action(row['bindings'])
                           else 'different_legal_bindings'] += 1
            a,b=by_action(rebound),by_action(row['bindings'])
            for slot in a.keys() | b.keys():
                if a.get(slot)!=b.get(slot):
                    binding_delta[f"{slot}/{(a.get(slot) or b[slot])['kind']}/" +
                                  ('excluded' if slot not in b else 'archived_only' if slot not in a else 'changed')] += 1
            while reader.state.power_lines < old['log_position']:
                feed(next(lines))
            actual = json.loads(json.dumps(reader.state.observe(source_updated_at=reader.latest_time).to_dict()))
            if snap['options'] != json.loads(json.dumps(reader.state.options)):
                differences['options'] += 1
                examples.setdefault('options', [old['turn'], old['log_position']])
            for field in ('local_player_id', 'phase', 'turn', 'gold', 'tavern_tier', 'upgrade_cost',
                          'hero', 'shop', 'board', 'hand', 'choices', 'actions', 'controls'):
                if old.get(field) != actual.get(field):
                    differences[field] += 1
                    examples.setdefault(field, [old['turn'], old['log_position']])
            view = snap['view']
            for card, item in zip(actual['hand'], view['hand']):
                if card['card_id'] != item['card_id']:
                    continue
                evidence = hand_item_evidence(card, actual['controls'], actual['turn'])
                for tag, field in [('MODEL_LOCKED_TURNS','locked'), ('MODEL_HELD_GOLD','held_gold'),
                                   ('MODEL_SPELL_DATA','spell_data')]:
                    expected = evidence.get(tag)
                    observed = item.get(field, 0)
                    if expected is None:
                        if field != 'locked' or card['card_type'] != 'MINION' or not public_hand_lock(card) or observed:
                            continue
                        expected = 'at least 1'
                    if observed != expected:
                        model_diffs['hand.'+field] += 1
                        numeric_details.append(dict(field='hand.'+field,turn=actual['turn'],cursor=old['log_position'],
                            entity=card['entity_id'],card=card['card_id'],raw=expected,encoded=observed))
            quotes=linked_shop_quotes({**actual,'build':old.get('build')})
            for card,feature in zip(actual['shop'],view['shop']):
                price=quotes.get(card['entity_id'])
                if price is None or feature['card_id']!=card['card_id']:continue
                shop_quotes_checked+=1
                if price!=feature['cost']:
                    model_diffs['shop.cost']+=1
                    numeric_details.append(dict(field='shop.cost',turn=old['turn'],cursor=old['log_position'],
                        entity=card['entity_id'],card=card['card_id'],raw=price,encoded=feature['cost']))
            for src, dest in [('turn','turn'), ('gold','gold'), ('tavern_tier','tier'), ('upgrade_cost','upgrade_price')]:
                value = actual.get(src)
                if src=='gold' and view.get('pending')==8:
                    dest='chronum'
                if value is not None and value != view['global'].get(dest):
                    model_diffs[dest] += 1
                    numeric_details.append(dict(field=dest, turn=old['turn'], cursor=old['log_position'],
                        raw=value, encoded=view['global'].get(dest), pending=view.get('pending'),
                        source=view.get('pending_source')))
            for zone in ('board','hand','shop'):
                if [c['card_id'] for c in actual[zone]] != [c['card_id'] for c in view[zone]]:
                    model_diffs[zone + '.identities'] += 1
            for card, feature in zip(actual['board'], view['board']):
                for f in ('attack','health'):
                    if card.get(f) is not None and feature.get(f) != card[f]:
                        model_diffs['board.'+f] += 1
            estimates.update(snap['approximation']['fields'].keys())
            rows += 1
        for line in lines:
            feed(line)
    unmatched = []
    agreements = Counter()
    for cursor, kind, src, target, option_id in submissions:
        candidates = [key for key,(a,b,_,_) in windows.items() if b is not None and a<cursor<=b
                      and (key in physical or windows[key][3] in physical)]
        sources = [windows[key][2] for key in candidates]
        if any(b['kind'] in ('buy','sell') and b['source']==target and b['option_id']==option_id for b in sources):
            agreements['authorized_buy_sell_card'] += 1
        elif any(b['source']==src and (b.get('option_id') is None or b['option_id']==option_id) for b in sources):
            explicit_positions=[b['position'] for b in sources if b['kind']=='play' and b['source']==src
                                and b.get('position') is not None]
            if explicit_positions and not any(metadata[cursor]['position']==pos+1
                    or (pos==0 and metadata[cursor]['position']==0) for pos in explicit_positions):
                agreements['position_mismatch'] += 1
                unmatched.append([cursor,kind,src,target,'submitted insertion differs from selected slot'])
                continue
            if not target or any(b['target']==target or (b['kind']=='target' and b['source']==target)
                                 for b in sources):
                agreements['source_and_explicit_target'] += 1
            else:
                agreements['source_only'] += 1
                unmatched.append([cursor,kind,src,target,'target requires gesture-stage evidence'])
        else:
            agreements['unmatched'] += 1
            unmatched.append([cursor,kind,src,target,'no matching source in confirmed gesture window'])
    return dict(decisions=rows, raw_differences=differences, first_difference=examples,
                model_public_field_differences=model_diffs, numeric_details=numeric_details, estimated_rows=estimates,
                shop_quotes_checked=shop_quotes_checked,
                legal_binding_comparison=binding_counts, binding_differences=binding_delta, physical_decisions=len(physical),
                missing_model_decision=sorted(physical-windows.keys()), submissions=agreements,
                submissions_to_review=[dict(cursor=c,kind=k,source=s,target=t,reason=reason,**metadata.get(c,{}))
                                       for c,k,s,t,reason in unmatched])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('match', type=Path)
    print(json.dumps(audit(parser.parse_args().match), ensure_ascii=False, indent=2))
