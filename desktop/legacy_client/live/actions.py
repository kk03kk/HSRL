"""Server Options/EntityChoices -> identity-bound 245 actions. No action ranking."""
from dataclasses import asdict, replace

from .contracts import is_hero_draft,Binding,Blocked
from .action_profiles import peer_actions

def plain_power_options(options,entity):
    return [option for option in options if option.get('entity')==entity and option.get('type')=='POWER'
            and not option.get('has_targets') and not option.get('targets') and not option.get('sub_options')]

def secondary_plain_power(options,entity):
    plain=plain_power_options(options,entity)
    if len(plain)>=2 and plain[1]['error']=='NONE' and all(row['error']!='NONE' for row in plain[2:]):
        return plain[1]
    return None


def choose_one_play(first, second, entities):
    """A Choose One card can have a second, untargeted POWER row in hand."""
    if (first.kind!=second.kind or first.kind!='play' or first.source!=second.source
            or str(entities[first.source].get('tags',{}).get('CHOOSE_ONE'))!='1'):
        return None
    branch,plain=sorted((first,second),key=lambda b:bool(b.branches),reverse=True)
    if (branch.branches and not plain.branches and not branch.targets and not plain.targets
            and replace(branch,option_id=None,branches=())==replace(plain,option_id=None)):
        # The structured authorization names both physical choices. Using
        # the plain row would discard the second step's entity/suboption
        # proof even though the same hand-to-board drag opens the popup.
        return branch
    return None

def magnetic_host(source, host, public_item):
    from .projection import RACE_IDS
    tags = source.get('tags', {})
    if str(tags.get('MAGNETIC', '0')) != '1':
        return False
    allowed = {'MECHANICAL'}
    extra = tags.get('MAGNETIC_TO_RACE')
    if extra is not None:
        race = RACE_IDS.get(str(extra), str(extra))
        if race in ('UNDEAD', 'DEMON', 'ELEMENTAL'):
            allowed.add(race)
    else:
        card = source['card_id'].removesuffix('_G')
        if card == 'BG_DEEP_015':
            allowed.add('UNDEAD')
        elif card == 'BG31_859':
            allowed.add('ELEMENTAL')
        elif card.startswith('BG25_807t'):
            allowed.add('DEMON')
    raw = str(host.get('tags', {}).get('CARDRACE', '')).split(',')
    races = {RACE_IDS.get(r, r) for r in raw}
    if public_item and public_item.get('card_id') == host['card_id']:
        races.update((public_item.get('minion') or {}).get('races') or ())
    return bool(races & (allowed | {'26', 'ALL'}))


def bind_actions(snapshot):
    snapshot.pop('binding_conflicts',None)
    peer_round = peer_actions(snapshot)
    data=snapshot['client']
    board,hand,shop=(data.get(k,[]) for k in ('board','hand','shop'))
    groups={z:{c['entity_id']:i for i,c in enumerate(data.get(z,[]))} for z in ('board','hand','shop')}
    for name, limit in (('hand', 16), ('board', 7), ('shop', 8)):
        zone=data[name]
        if (len(zone)>limit or len(groups[name])!=len(zone)
                or [card['position'] for card in zone]!=list(range(1,len(zone)+1))):
            raise Blocked('uncertain client slot order: '+name)
    entities={c['entity_id']:c for z in ('board','hand','shop','controls') for c in data.get(z,[])}
    out=[]
    if data.get('interaction') or data.get('choices'):
        interaction=data.get('interaction') or {}
        if interaction.get('min_select',1)!=1 or interaction.get('max_select',1)!=1:
            raise Blocked('multi-select is not represented by the trained 245-action policy')
        if not data.get('choices') or len(data['choices'])>16: raise Blocked('choice list missing/overflow')
        if interaction.get('mode')=='branch' and len(interaction.get('branch_options',[]))!=len(data['choices']):
            raise Blocked('branch option count differs from displayed candidates')
        draft = is_hero_draft(data)
        for i,c in enumerate(data['choices']):
            # EntityChoices also includes premium-locked hero slots. Preserve
            # their observation/geometry index, but never authorize their click.
            # Actual 254477 frames show all four heroes CAN_BE_DRAFTED=1 while
            # slots one/four have BACON_LOCKED_MULLIGAN_HERO=1 and a padlock.
            if draft:
                tags=c.get('tags',{})
                locked=tags.get('BACON_LOCKED_MULLIGAN_HERO','0')
                draft=tags.get('BACON_HERO_CAN_BE_DRAFTED','1')
                if str(locked) not in ('0','1') or str(draft) not in ('0','1'):
                    raise Blocked('hero choice availability tag is not understood')
                if str(locked)=='1' or str(draft)=='0':continue
            mode=interaction.get('mode')
            branch=interaction.get('branch_options',[])
            if mode=='branch' and branch[i][2]!='NONE':continue
            slot = len(out) if draft else i
            if snapshot['view']['pending'] == 8:
                physical = data.get('market_row_entities') or [card['entity_id'] for card in data['choices']]
                slot = physical.index(c['entity_id'])
                if snapshot['view']['choices'][slot]['cost'] > snapshot['view']['global']['chronum']:
                    continue
            out.append(Binding(30+slot,'target' if mode=='target' else 'branch' if mode=='branch' else 'choose',
                source=c['entity_id'],target=c['entity_id'] if interaction.get('mode')=='target' else None,
                choice_id=interaction.get('request_id'),sub_option_id=branch[i][1] if mode=='branch' else None,
                targets=tuple(branch[i][3]) if mode=='branch' else ()))
        # V1.1 动作规则 forbid_cancel=1：训练/评测在采样前清掉 Cancel(7)，V1.1 从未
        # 见过 cancel 合法。实机若把 7 放进掩码，argmax 可能落在这个未训练的位
        # 上——历史实机回放里出现过 play/cancel 循环。只有当取消是唯一可授权动作
        # 时才保留它，否则空掩码会直接 Blocked 死锁。
        if not out and peer_round:
            raise Blocked('no representable non-cancel choice on the peer contract')
        if not out and not peer_round and interaction.get('cancel_authorized'):
            out.append(Binding(7,'cancel',choice_id=interaction.get('request_id')))
        return tuple(out)
    # Native EndTurn means stop recruiting. Real BG has no usable END_TURN
    # server option: realization is waiting, never clicking a fabricated button.
    out.append(Binding(0,'end'))
    powers=snapshot['view'].get('power_entities',[])
    for option in snapshot['options']:
        if option.get('error')!='NONE': continue
        oid=option['id'];eid=option.get('entity');kind=option.get('type')
        if kind in ('END_TURN','ENDTURN'): continue
        c=entities.get(eid)
        if c is None: continue
        cid=c['card_id'].lower()
        targets=tuple(option.get('targets',()))
        branches=tuple((r['entity'],r['id'],r['error'],tuple(r.get('targets',()))) for r in option.get('sub_options',()))
        if branches and (len(branches)!=2 or any(r[0] is None for r in branches)):
            raise Blocked('branch authorization is not represented by two witnessed entities')
        if 'dragbuy' in cid:
            for target in targets:
                if target in groups['shop']:
                    out.append(Binding(8+groups['shop'][target],'buy',source=target,option_id=oid))
        elif 'dragsell' in cid:
            for target in targets:
                if target in groups['board']:
                    out.append(Binding(16+groups['board'][target],'sell',source=target,option_id=oid))
        elif 'techup' in cid: out.append(Binding(3,'upgrade',source=eid,option_id=oid))
        elif 'reroll_button' in cid: out.append(Binding(1,'refresh',source=eid,option_id=oid))
        elif 'lockall' in cid:
            # Freeze is a toggle, not an idempotent "freeze" command.  The
            # engine's trained A_FREEZE means freeze (set_frozen(true)); a
            # second press on an already frozen Tavern unfreezes it.  In the
            # 03:02 game a model Freeze arrived while every shop slot was
            # FROZEN=1; the click cleared the freeze and no new root followed.
            # Do not present that opposite transition under the trained action.
            # The real client exposes no separate unfreeze action in the 245
            # vocabulary, so omit Freeze until at least one slot is unfrozen.
            if peer_round or not shop or not all(str(c.get('tags',{}).get('FROZEN','0'))=='1' for c in shop):
                out.append(Binding(2,'freeze',source=eid,option_id=oid))
        elif eid in groups['hand']:
            h=groups['hand'][eid]
            if c['card_type']=='MINION':
                public_board = snapshot['view'].get('board', [])
                # Untargeted, server-authorized hand play uses a board insertion
                # position for Magnetic. No target-selection dialog is opened.
                positional = (peer_round and kind == 'POWER' and option.get('has_targets') is False
                              and not targets and not branches and str(c.get('tags',{}).get('MAGNETIC')) == '1')
                hosts = {}
                for pos, host in enumerate(board):
                    if not positional and host['entity_id'] not in targets:
                        continue
                    item = public_board[pos] if pos < len(public_board) else None
                    if magnetic_host(c, host, item):
                        hosts[pos] = host['entity_id']
                if len(board)<7:
                    for pos in range(len(board)+1):
                        if peer_round and pos in hosts:
                            continue
                        out.append(Binding(46+h*8+pos,'play',source=eid,position=pos,option_id=oid,targets=targets,branches=branches))
                for pos, target in hosts.items():
                    out.append(Binding(174+h*7+pos,'magnetize',source=eid,target=target,option_id=oid,
                                       position=pos if positional else None))
            elif c['card_type'] in ('SPELL','BATTLEGROUND_SPELL'):
                out.append(Binding(46+h*8,'play',source=eid,option_id=oid,targets=targets,branches=branches))
        elif eid in powers:
            out.append(Binding(4+powers.index(eid),'hero_power',source=eid,option_id=oid,targets=targets,branches=branches))
        elif eid in groups['board']:
            i=groups['board'][eid]
            plain_moves=plain_power_options(snapshot['options'],eid)
            is_move=bool(plain_moves and option is plain_moves[0])
            if c.get('tags',{}).get('INTERACTABLE_OBJECT')=='1' and not is_move:
                out.append(Binding(23+i,'activate',source=eid,option_id=oid,targets=targets))
            if is_move and not peer_round:
                for j in range(len(board)):
                    if i!=j: out.append(Binding(286+i*7+j,'move',source=eid,position=j,option_id=oid))
        elif eid==snapshot['view'].get('dark_gift_entity'):
            out.append(Binding(6,'dark_gift',source=eid,option_id=oid,targets=targets))
    unique={}
    ambiguous=set()
    for b in out:
        if not 0<=b.action<335: raise Blocked('action overflow')
        if b.action in ambiguous:
            if b.action in snapshot.get('binding_conflicts',{}):
                snapshot['binding_conflicts'][b.action]['server_bindings'].append(asdict(b))
            continue
        if b.action in unique and unique[b.action]!=b:
            # Multiple DragBuy authorizers can have different COST/option IDs
            # while authorizing the same entity/UI gesture. Never merge targets
            # or branches that give one flat action different meanings.
            if replace(unique[b.action],option_id=None)==replace(b,option_id=None): continue
            if chosen:=choose_one_play(unique[b.action],b,entities):
                unique[b.action]=chosen
                continue
            if snapshot.get('action_profile')=='37.2-hsrl' and b.kind=='play' and b.source in groups['hand']:
                # Clunker Junker offers both the generic play and its targeted
                # battlecry. With eligible friendly Mechs the native model must
                # make the ensuing target decision on the explicit server row.
                targeted,plain=sorted((unique[b.action],b),key=lambda v:bool(v.targets),reverse=True)
                if (entities[b.source]['card_id'].removesuffix('_G')=='BG29_503'
                        and targeted.targets and set(targeted.targets)<=groups['board'].keys()
                        and not plain.targets and not targeted.branches and not plain.branches
                        and replace(targeted,option_id=None,targets=())==replace(plain,option_id=None)):
                    unique[b.action]=targeted
                    continue
            if snapshot.get('action_profile') in ('player150','v24-native','37.2-hsrl'):
                # An unsupported slot cannot authorize any physical action,
                # but does not invalidate other independently proven slots.
                first=unique.pop(b.action)
                if snapshot.get('action_profile')=='37.2-hsrl':
                    snapshot.setdefault('binding_conflicts',{})[b.action]=dict(
                        reason='distinct server authorizations share one policy action',
                        server_bindings=[asdict(first),asdict(b)])
                ambiguous.add(b.action)
                continue
            raise Blocked('ambiguous server action')
        unique[b.action]=b
    return tuple(unique.values())
