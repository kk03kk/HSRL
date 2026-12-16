"""Visible log entities/history -> canonical model view, with explicit unknowns.

Engine-only counters require named, sourced context facts. They are never obtained
by constructing a random simulator Game or treating an old candidate model as input.
"""
import copy
import time
from . import encoding as O
from .builds import LOG_BUILDS
from .contracts import is_hero_draft,Blocked

RACE_IDS={'20':'BEAST','15':'DEMON','24':'DRAGON','18':'ELEMENTAL','17':'MECHANICAL',
          '14':'MURLOC','23':'PIRATE','43':'QUILBOAR','11':'UNDEAD','126':'ABERRATION','92':'NAGA'}

def number(tags,key,default=None):
    value=tags.get(key,default)
    try: return int(value) if value is not None else None
    except (TypeError,ValueError): raise Blocked('invalid numeric tag:'+key)

def control_cost(card):
    # Client action-control quote overrides raw card COST; no universal price.
    return number(card['tags'],'INTERACTABLE_OBJECT_COST',card.get('cost'))


def public_hand_lock(card):
    tags = card['tags']
    return tags.get('LITERALLY_UNPLAYABLE') == '1' and tags.get('UNPLAYABLE_VISUALS') == '1'


def hand_item_evidence(card,controls,turn):
    """Translate public locks into the distinct HandCard and Item::Spell fields."""
    tags=card['tags']
    result={}
    if card['card_id']=='BG36_520t':
        left=number(tags,'TAG_SCRIPT_DATA_NUM_1')
        if left is not None and left>0:
            result['MODEL_SPELL_DATA']=left
    if not public_hand_lock(card):
        return result
    creator=tags.get('CREATOR_DBID')
    if creator in ('127288','127324'):  # Search Through Time, Timewarped Beanstalk
        result['MODEL_LOCKED_TURNS']=1
    if creator=='132581' and isinstance(turn,int) and 0<turn<7:
        result['MODEL_LOCKED_TURNS']=7-turn
    attached = [c for c in controls if c.get('controller') == card.get('controller')
                and c.get('zone') == 'PLAY' and c['tags'].get('ATTACHED') == str(card['entity_id'])]
    # Faelin holds the card until its tier is reached. The native lock field is a flag here.
    if any(c.get('card_id') == 'BG22_HERO_201pe' for c in attached):
        result['MODEL_LOCKED_TURNS'] = 1
    for enchant,key in (('TB_BaconShop_HP_068e3','MODEL_LOCKED_TURNS'),
                        ('BG36_HERO_101pe','MODEL_LOCKED_TURNS'),('BG27_HERO_801p2e','MODEL_HELD_GOLD')):
        counters={number(c['tags'],'TAG_SCRIPT_DATA_NUM_1') for c in attached if c.get('card_id')==enchant}
        if len(counters)==1:
            value=counters.pop()
            if value is not None and value>0:
                result[key]=value
                if key=='MODEL_HELD_GOLD':result['MODEL_LOCKED_TURNS']=1
    return result

def magnetic_sources(controls,owner):
    """Active magnetic enchants prove at least this many distinct attached modules."""
    hosts={}
    for card in controls:
        if card.get('card_type')!='ENCHANTMENT' or card.get('zone')!='PLAY' or card.get('controller')!=owner:
            continue
        tags=card['tags']
        host,creator=tags.get('ATTACHED'),tags.get('CREATOR')
        if tags.get('MAGNETIC')=='1' and str(host).isdecimal() and str(creator).isdecimal() and int(creator)>0:
            hosts.setdefault(int(host),set()).add(int(creator))
    return hosts


def linked_shop_quotes(data):
    """Build 258741 keeps each DragBuy quote attached to its shop entity while a choice suspends Options."""
    if str(data.get('build')) not in LOG_BUILDS:return {}
    shop={card['entity_id'] for card in data['shop']}
    quotes={}
    for control in data['controls']:
        if (control.get('controller')!=data['local_player_id'] or control.get('zone')!='PLAY'
                or control.get('card_id') not in ('TB_BaconShop_DragBuy','TB_BaconShop_DragBuy_Spell')):
            continue
        target=control['tags'].get('2442')
        if not str(target).isdecimal() or int(target) not in shop:continue
        cost=control_cost(control)
        if cost is not None and cost>=0:quotes.setdefault(int(target),set()).add(cost)
    return {target:next(iter(values)) for target,values in quotes.items() if len(values)==1}

def banked_refresh_count(controls, player_tags, owner):
    tag = 'BACON_FREE_REFRESH_COUNT'

    def count(tags):
        try:
            value = number(tags, tag)
        except Blocked:
            return None
        return value if value is not None and value >= 0 else None

    owned = [card for card in controls if card.get('controller') == owner and card.get('zone') == 'PLAY']
    inventory = {value for card in owned if card['card_id'] == 'Bacon_Free_Refresh_Player_Ench'
                 if (value := count(card['tags'])) is not None}
    if inventory:
        # The enchantment persists through combat even while the refresh button is retired.
        return (next(iter(inventory)), 'friendly_refresh_enchantment:'+tag) if len(inventory) == 1 else (None, None)
    witnessed = {}
    if (value := count(player_tags)) is not None:
        witnessed['own_player:'+tag] = value
    buttons = {value for card in owned if card['card_id'].casefold() == 'tb_baconshop_8p_reroll_button'
               if (value := count(card['tags'])) is not None}
    if len(buttons) > 1:
        return None, None
    if buttons:
        witnessed['friendly_refresh_control:'+tag] = next(iter(buttons))
    if len(set(witnessed.values())) == 1:
        source, value = next(iter(witnessed.items()))
        return value, source
    return None, None

def ordered_hero_powers(data):
    powers=[c for c in data['controls'] if c['card_type']=='HERO_POWER']
    if len(powers)>2:raise Blocked('hero power slot overflow')
    if len(powers)<2:return powers
    slots=[number(c['tags'],'MODEL_POWER_SLOT') for c in powers]
    if set(slots)=={0,1}:
        return [powers[slots.index(0)],powers[slots.index(1)]]
    hero_tags=(data.get('hero') or {}).get('tags',{})
    additional_id=number(hero_tags,'ADDITIONAL_HERO_POWER_ENTITY_1')
    secondary=[c for c in powers if c['entity_id']==additional_id
               and number(c['tags'],'ADDITIONAL_HERO_POWER_INDEX')==1]
    primary=[c for c in powers if c['entity_id']!=additional_id
             and number(c['tags'],'ADDITIONAL_HERO_POWER_INDEX',0)==0]
    if len(primary)!=1 or len(secondary)!=1:
        raise Blocked('two power slots require explicit slot identity')
    return primary+secondary

def rogers_remaining(card):
    """The public tooltip on Rogers shows the remaining gold, per entity."""
    if card.get('card_id') not in ('BG33_823', 'BG33_823_G'):
        return None
    tags = card.get('tags', {})
    remaining = number(tags, 'TAG_SCRIPT_DATA_NUM_1')
    threshold = number(tags, 'TAG_SCRIPT_DATA_NUM_3')
    if threshold in (9, 10) and remaining is not None and 1 <= remaining <= threshold:
        return remaining
    return None


def card_minion(card, printed_races=()):
    t=card['tags']
    for key in ('ATK','HEALTH'):
        if key not in t: raise Blocked('minion stat missing:'+key)
    races=str(t.get('CARDRACE','')).split(',')
    races=[RACE_IDS.get(r,r) for r in races]
    races=list(O.RACE_NAMES) if races==['ALL'] or races==['26'] else [] if races in (['0'],['INVALID'],['NONE']) else [r for r in races if r]
    if races and len(printed_races) > 1 and set(races).issubset(printed_races):
        races = list(printed_races)
    if set(races)-set(O.RACE_NAMES): raise Blocked('unknown minion race')
    max_health=number(t,'HEALTH')
    aliases={'IMMUNE_ATTACKING':'IMMUNE_WHILE_ATTACKING'}
    unverified=[k for k in O.KEYWORD_NAMES if k not in t and aliases.get(k,k) not in t]
    return dict(card_id=card['card_id'],attack=number(t,'ATK'),health=max_health-number(t,'DAMAGE',0),
        max_health=max_health,tier=card['tier'],golden=bool(number(t,'PREMIUM',0)),
        attached=number(t,'MODEL_ATTACHED_COUNT'),shield_hits=number(t,'MODEL_SHIELD_HITS',number(t,'DIVINE_SHIELD')),
        keywords=[k for k in O.KEYWORD_NAMES if number(t,aliases.get(k,k),number(t,k,0))>0],
        unverified_keywords=unverified,races=races if 'CARDRACE' in t else None)

class Projector:
    def __init__(self,profile,vocabulary_info):
        self.profile=profile;self.info=vocabulary_info;self.memory={};self.game_id=None

    def _pending_source(self,state,data):
        interaction=data.get('interaction') or {}
        entity=state.entities.get(interaction.get('source_entity'))
        if entity is None or not entity.card_id or entity.card_id in self.info:
            return entity.card_id if entity else None
        owner=data.get('local_player_id')
        if (interaction.get('mode')!='choice' or interaction.get('choice_type')!='GENERAL'
                or owner is None or interaction.get('owner')!=owner):
            return entity.card_id
        source=entity.card()
        tags=source.tags
        if (source.card_type!='ENCHANTMENT' or source.zone!='PLAY' or source.controller!=owner
                or tags.get('ATTACHED')!=str(state.players.get(owner)) or tags.get('USE_DISCOVER_VISUALS')!='1'):
            return entity.card_id
        creator_id=tags.get('CREATOR','')
        creator=state.entities.get(int(creator_id)) if str(creator_id).isdecimal() else None
        if creator is None or creator.card().controller!=owner:
            return entity.card_id
        # Scheduled player effects use an enchantment entity in Power.log. The
        # simulator encodes the original spell as the Discover's source.
        info=self.info.get(creator.card_id,{})
        dbf=info.get('dbf')
        if (info.get('kind')=='tavern_spell' and dbf and tags.get('CREATOR_DBID')==str(dbf)
                and entity.card_id==creator.card_id+'pe'):
            return creator.card_id
        return entity.card_id

    def _item(self,card,zone,price=None):
        t=card['tags'];is_minion=card['card_type']=='MINION'
        c=copy.deepcopy(card)
        if card['card_id'] not in self.info: raise Blocked('card absent from trained vocabulary:'+card['card_id'])
        c['tier']=self.info[card['card_id']]['tier'] if c.get('tier') is None else c['tier']
        # Engine-specific counters/flags require a producer with reviewed
        # semantics. Absent tags are unknown, including flags that often are 0.
        result=dict(card_id=c['card_id'],is_minion=is_minion,cost=0 if zone=='hand' else price,
            locked=number(t,'MODEL_LOCKED_TURNS') if zone=='hand' else 0,
            temporary=number(t,'MODEL_TEMPORARY') if zone=='hand' else False,
            combined=number(t,'MODEL_COMBINED') if zone=='hand' else False,
            frozen=bool(number(t,'FROZEN',0)) if zone=='shop' else number(t,'MODEL_DOOMED_THIS_TURN') if zone=='hand' else False,
            kept=number(t,'MODEL_KEPT_FROM_LAST_TURN') if zone=='shop' else False,
            marked=number(t,'MODEL_DARKMOON_TICKET') if zone=='shop' else number(t,'MODEL_LINKED_GROUP') if zone=='hand' else False,
            tier=c['tier'])
        if zone=='hand' and 'MODEL_HELD_GOLD' in t:
            result['held_gold']=number(t,'MODEL_HELD_GOLD')
        if is_minion:
            result['minion']=card_minion(c, self.info[card['card_id']].get('races', ()))
            if c['card_id'] in ('BG33_823', 'BG33_823_G'):
                result['bounty_gold_remaining'] = rogers_remaining(c)
        else:
            # Most spells' simulator data is zero; only a fact producer can
            # certify this. Do not turn absent SCRIPT_DATA into a guessed zero.
            result['spell_data']=number(t,'MODEL_SPELL_DATA')
        return result

    def build(self,reader,data,*,now=None,facts=None,allow_owned_choice_block=False,allow_idle_live_tail=False):
        now=time.time() if now is None else now
        if reader.spectating:raise Blocked('spectator session cannot authorize player input')
        if not reader.caught_up or not reader.history_complete: raise Blocked('need complete CREATE_GAME history')
        current_tail=allow_idle_live_tail and reader.live_tail_current()
        if reader.latest_time is None or not (-.5<=now-reader.latest_time<=self.profile.get('max_source_age',15)
                or current_tail and reader.latest_time<=now):
            raise Blocked('stale source log; no input')
        if data['build'] not in self.profile['allowed_builds']: raise Blocked('unreviewed client build')
        if data['mode']!='GT_BATTLEGROUNDS': raise Blocked('only solo Battlegrounds is supported')
        if data['phase'] not in ('recruit','choice'): raise Blocked('not a decision phase')
        if 'client_combat_playback_pending' in data.get('warnings',[]):
            raise Blocked('client combat playback has not reached server recruit; input paused')
        if not data['ready'] or data['options_pending'] or data.get('client_task_list') is not None:
            raise Blocked('server snapshot or visual playback is pending')
        if data['warnings']: raise Blocked('client state warning:'+','.join(data['warnings']))
        if reader.state.block_stack and not (allow_owned_choice_block and data.get('choices')
                and (data.get('interaction') or {}).get('owner')==data.get('local_player_id')):
            raise Blocked('server block is still open')
        if self.game_id!=data['game_id']:
            self.game_id=data['game_id'];self.memory={}
        state=reader.state;pid=data['local_player_id']
        if pid is None: raise Blocked('local player unknown')
        ids=[c['entity_id'] for z in ('board','hand','shop') for c in data[z]]
        if len(ids)!=len(set(ids)): raise Blocked('duplicate entity across zones')
        for z in ('board','hand','shop'):
            if [c['position'] for c in data[z]]!=list(range(1,len(data[z])+1)):
                raise Blocked('noncontiguous visible zone:'+z)
            if z in ('board','hand') and any(c['controller']!=pid for c in data[z]):
                raise Blocked('wrong local controller:'+z)
        pt=state.entities[state.players[pid]].tags
        hero=data['hero'];hero_select=is_hero_draft(data)
        if hero is None and not hero_select: raise Blocked('local hero missing')
        facts=copy.deepcopy(facts or {})
        if facts and (facts.get('game_id')!=data['game_id'] or facts.get('revision')!=data['revision']):
            raise Blocked('public context facts are not bound to this revision')
        global_values=copy.deepcopy(facts.get('global',{}))
        derived=dict(turn=data['turn'],hero_select=int(hero_select),game_over=0,me_alive=1,
            health=hero['health'] if hero else None,armor=number(hero['tags'],'ARMOR',0) if hero else None,
            gold=data['gold'],tier=data['tavern_tier'],upgrade_price=data['upgrade_cost'],
            board_len=len(data['board']),hand_len=len(data['hand']))
        global_values.update({k:v for k,v in derived.items() if v is not None})
        # Gem/spell tags may denote total value rather than extra stats; deity
        # tags may refer to lobby/owned state. No unreviewed identity mapping.
        aliases={'gold_next_turn':'BACON_PLAYER_EXTRA_GOLD_NEXT_TURN',
                 'won_last':'BACON_WON_LAST_COMBAT'}
        for name,tag in aliases.items():
            if tag in pt: global_values[name]=number(pt,tag)
        for name,spec in self.profile.get('reviewed_feature_aliases',{}).items():
            if name not in O.GLOBAL_FIELD_NAMES or not spec.get('evidence'):
                raise Blocked('unreviewed feature transformation')
            if spec['tag'] in pt:global_values[name]=number(pt,spec['tag'])+spec.get('offset',0)
        controls=data['controls']
        if 'global.free_refreshes' not in facts.get('provenance', {}):
            count, _ = banked_refresh_count(controls, pt, pid)
            if count is not None:
                global_values['free_refreshes'] = count
        control=lambda token:next((c for c in controls if token in c['card_id'].lower()),None)
        for name,token in [('refresh_price','reroll_button')]:
            c=control(token)
            if c and control_cost(c) is not None: global_values[name]=control_cost(c)
        control_by_id={c['entity_id']:c for c in controls}
        slot_prices={}
        for opt in state.options:
            source=control_by_id.get(opt['entity'])
            if not source or 'dragbuy' not in source['card_id'].lower() or control_cost(source) is None:continue
            for row in opt.get('target_rows',[]):
                if row['error'] in ('NONE','REQ_ENOUGH_MANA','REQ_ENOUGH_HEALTH'):
                    slot_prices.setdefault(row['entity'],set()).add(control_cost(source))
        # A slot-specific discount/free card does not establish the model's
        # global minion_price. Keep it unknown without a separate producer.
        powers=ordered_hero_powers(data)
        for i in range(2):
            if i>=len(powers):
                global_values.update({f'power{i}_usable':0,f'power{i}_price':0,f'power{i}_uses_game':0})
            else:
                c=powers[i]
                global_values[f'power{i}_usable']=int(any(o['entity']==c['entity_id'] and o['error']=='NONE' for o in state.options))
                if control_cost(c) is not None: global_values[f'power{i}_price']=control_cost(c)
                if 'MODEL_USES_GAME' in c['tags']: global_values[f'power{i}_uses_game']=number(c['tags'],'MODEL_USES_GAME')
        view=copy.deepcopy(facts.get('view',{}))
        view.update(format='hsrl.live-public-view.v1',global_=None)
        view.pop('global_',None);view['global']=global_values
        view.update(hero=hero['card_id'] if hero else None,power0=powers[0]['card_id'] if powers else None,
            power1=powers[1]['card_id'] if len(powers)>1 else None,power_entities=[c['entity_id'] for c in powers])
        grant = facts.get('provenance', {}).get('trinket_granting_power')
        if grant and len(powers) <= 1:
            slot, passive = grant
            if not powers or number(powers[0]['tags'], 'ADDITIONAL_HERO_POWER_INDEX', 0) == 1-slot:
                if slot == 0 and powers:
                    view['power1'] = view['power0']
                    for key in ('usable', 'price', 'uses_game'):
                        global_values['power1_' + key] = global_values['power0_' + key]
                view[f'power{slot}'] = passive
                # Keep the native slot for observation and a hole for authorization.
                # Only the other, actual power can have a server-bound click.
                ids = [None, None]
                if powers:
                    ids[1-slot] = powers[0]['entity_id']
                view['power_entities'] = ids if powers else []
                for key in ('usable', 'price', 'uses_game'):
                    global_values[f'power{slot}_{key}'] = 0
        choice_quotes=linked_shop_quotes(data) if data.get('choices') else {}
        for zone in ('board','hand','shop'):
            values=[]
            for c in data[zone]:
                patched=copy.deepcopy(c)
                patched['tags'].update(facts.get('entity_tags',{}).get(str(c['entity_id']),{}))
                prices=slot_prices.get(c['entity_id'],set())
                price=number(patched['tags'],'MODEL_PURCHASE_PRICE')
                if len(prices)==1:price=next(iter(prices))
                elif not prices and zone=='shop':price=choice_quotes.get(c['entity_id'],price)
                value=self._item(patched,zone,price=price if zone=='shop' else 0)
                values.append(value['minion'] if zone=='board' else value)
            view[zone]=values
        interaction=data.get('interaction') or {}
        view['pending']=1 if hero_select else facts.get('pending',None if data['choices'] else 0)
        view['pending_source']=(self._pending_source(state,data) if view['pending'] in (2,3,4) else None)
        view['choices']=[]
        rewards = {r['entity_id']: r for r in data.get('choice_rewards', ())
                   if r['card_type'] == 'BATTLEGROUND_QUEST_REWARD'}
        for c in data['choices']:
            if view['pending']==3:
                if not view['pending_source']: raise Blocked('Choose-One source missing')
                view['choices'].append(dict(card_id=view['pending_source'],card_only=True))
            elif hero_select or view['pending']==5: view['choices'].append(dict(card_id=c['card_id'],card_only=True))
            elif view['pending']==7:
                reward = rewards.get(number(c['tags'], 'TAG_SCRIPT_DATA_ENT_1'))
                goal = number(c['tags'], 'QUEST_PROGRESS_TOTAL')
                # The client clicks the quest. Native observations encode its linked reward.
                rid = reward['card_id'] if reward else None
                view['choices'].append(dict(card_id=rid, is_minion=False, cost=goal, tier=0, spell_data=0,
                    locked=0, temporary=False, combined=False, frozen=False, kept=False, marked=False))
            else:
                patched=copy.deepcopy(c);patched['tags'].update(facts.get('entity_tags',{}).get(str(c['entity_id']),{}))
                # Native Quest encodes the quest goal as cost, Trinket its
                # observation quote (even when a free transaction is offered),
                # Timewarp Chronum. A raw universal COST=0 is not equivalent.
                quote=number(patched['tags'],'MODEL_OFFER_PRICE') if view['pending'] in (6,7,8) else 0
                view['choices'].append(self._item(patched,'choices',price=quote))
        required=('lobby_races','quests','owned_rewards','secrets','trinkets','opponents','deity')
        unknown=list(view.get('unknown',[]))+[k for k in required if k not in view]
        unknown += ['global.'+k for k in O.GLOBAL_FIELD_NAMES if k not in global_values]
        if view['pending'] is None: unknown.append('pending.kind')
        # Collect all missing numeric/flag fields for actionable coverage reports.
        def missing(value,path):
            if isinstance(value,dict):
                for k,v in value.items():
                    if k=='unverified_keywords':
                        unknown.extend(path+'.keywords.'+name for name in v)
                    if v is None and k not in ('card_id',): unknown.append(path+'.'+k)
                    elif isinstance(v,(dict,list)): missing(v,path+'.'+k)
            elif isinstance(value,list):
                for i,v in enumerate(value): missing(v,path+'.'+str(i))
        for z in ('board','hand','shop','choices'):
            missing(view[z],z)
        view['unknown']=unknown
        return dict(game_id=data['game_id'],revision=data['revision'],build=data['build'],
            captured_at=data['captured_at'],source_time=reader.latest_time,client=data,
            options=copy.deepcopy(state.options),view=view)
