"""Explicit lossy public-state adapter for execution-focused client integration.

Never completes a real game with a simulator. Strategic unknowns are estimated;
server authorizations, identities, turn/playback and transaction gates stay real.
"""
import copy
from . import encoding as O
from .contracts import is_hero_draft,Blocked
from .projection import Projector,number,RACE_IDS,ordered_hero_powers,hand_item_evidence,magnetic_sources,public_hand_lock
from .facts import context_facts
from .choice_ui import plain_discovery
from .lifecycle import server_single_request


class AdaptiveProjector(Projector):
    def __init__(self,profile,info):
        super().__init__(profile,copy.deepcopy(info));self.estimates={}
        self.trained_cards=frozenset(info)
        self.lobby_game = None
        self.lobby_races = None
        self.shop_turn = None
        self.frozen_offers = {}
        self.previous_frozen = {}

    def kept_offers(self,data,entities):
        game,turn=data['game_id'],data.get('turn')
        if type(turn) is not int or turn<=0:
            return set()
        if self.shop_turn!=(game,turn):
            self.previous_frozen=self.frozen_offers if self.shop_turn==(game,turn-1) else {}
            self.shop_turn=(game,turn)
            self.frozen_offers={}
        kept=set()
        for offer in data['shop']:
            eid,cid=offer['entity_id'],offer['card_id']
            identity=(cid,offer.get('controller'))
            if self.previous_frozen.get(eid)==identity:
                kept.add(eid)
                continue
            # Across combat the client can copy a frozen offer into a hidden
            # entity, then copy it back to a new tavern entity next recruit.
            origin=offer['tags'].get('COPIED_FROM_ENTITY_ID')
            copy_entity=entities.get(int(origin)) if str(origin).isdecimal() else None
            if copy_entity is None or copy_entity.card_id!=cid or copy_entity.tags.get('FROZEN')!='1':
                continue
            ancestor=copy_entity.tags.get('COPIED_FROM_ENTITY_ID')
            if (str(ancestor).isdecimal() and self.previous_frozen.get(int(ancestor))==identity
                    and copy_entity.tags.get('CONTROLLER')==str(offer.get('controller'))
                    and copy_entity.card().zone=='REMOVEDFROMGAME'):
                kept.add(eid)
        self.frozen_offers={c['entity_id']:(c['card_id'],c.get('controller')) for c in data['shop']
                            if c['tags'].get('FROZEN')=='1'}
        return kept

    def observe_lobby(self, game_id, races):
        from .encoding import RACES
        if not game_id or len(races) != 5 or len(set(races)) != 5 or set(races) - set(RACES):
            raise Blocked('five distinct public lobby types are required')
        races = tuple(sorted(races))
        if game_id == self.lobby_game and self.lobby_races and self.lobby_races != races:
            raise Blocked('public lobby evidence conflicts within this game')
        self.lobby_game, self.lobby_races = game_id, races

    def build_public(self,reader,data,*,now=None):
        # Published entities are immutable. Only replace top-level metadata;
        # copying nested historical receipts every inference is unnecessary.
        data=dict(data);est={}
        def estimate(path,value,reason):est[path]=dict(value=value,reason=reason);return value
        choices=data.get('choices',[])
        hero_choice=is_hero_draft(data)
        # Resource tags need not exist during the initial hero selection.
        if hero_choice:
            if data['gold'] is None:data['gold']=estimate('global.gold',0,'hero-selection pre-recruit baseline')
            if data['turn'] is None:data['turn']=estimate('global.turn',0,'hero-selection phase')
            data['warnings']=[w for w in data['warnings'] if w!='gold_unknown']
        interaction=data.get('interaction') or {}
        if choices and data['ready'] and interaction.get('owner')==data['local_player_id']:
            # EntityChoices independently authorizes selection while the next
            # ordinary Options list is intentionally suspended until selection.
            data['options_pending']=False;data['client_task_list']=None
        if self.lobby_game != data['game_id']:
            self.lobby_game, self.lobby_races = data['game_id'], None
        facts=context_facts(reader,data,self.info,lobby_races=self.lobby_races)
        facts['view'].pop('unknown',None)
        g=facts['global'];v=facts['view'];entity_tags=facts['entity_tags']
        for name in O.GLOBAL_FIELD_NAMES:
            if name not in g:g[name]=estimate('global.'+name,0,'unreconstructed engine counter; explicit neutral approximation')
        # Common semantic prices are observation estimates only. They NEVER
        # authorize an action or override the live Options legal mask.
        g['minion_price']=estimate('global.minion_price',3,'base purchase-price prior; actual action legality remains server-authorized')
        g['refresh_price']=estimate('global.refresh_price',1,'base refresh prior; explicit live quote overrides')
        for key,default in [('lobby_races',[0]*11),('quests',[]),('owned_rewards',[]),
                            ('trinkets',[]),('deity',None),('opponents',[None]*7)]:
            if key not in v:v[key]=estimate(key,default,'not reconstructed from current public evidence')
        if reader.combat_seen:
            estimate('opponents.seen_board',None,'only verified opening copies included; private counters and absent keywords use defaults')
        g['alive']=sum(bool(o and o['alive']) for o in v['opponents'])+1 if any(v['opponents']) else 8
        g['trinket_count']=len(v['trinkets']);g['deity_present']=int(v['deity'] is not None)
        modules=magnetic_sources(data.get('controls',()),data['local_player_id'])
        retained=self.kept_offers(data,reader.state.entities)
        for z in ('board','hand','shop','choices'):
            for i,c in enumerate(data.get(z,[])):
                cid=c['card_id'];t=c['tags']
                if not cid:raise Blocked('visible actionable entity has no card identity')
                if cid not in self.info:
                    self.info[cid]=dict(id=cid,tier=number(t,'TECH_LEVEL',0),atk=number(t,'ATK',0),
                        hp=number(t,'HEALTH',1),cost=number(t,'COST',0),races=[],keywords=[])
                    estimate(z+'.'+str(i)+'.card_embedding',0,'out-of-vocabulary card: padding identity, live stats and legal entity retained')
                info=self.info[cid];patch={}
                if z=='shop' and c['entity_id'] in retained and 'MODEL_KEPT_FROM_LAST_TURN' not in t:
                    patch['MODEL_KEPT_FROM_LAST_TURN']='1'
                if z=='hand':
                    patch.update({k:str(v) for k,v in hand_item_evidence(c,data.get('controls',()),data.get('turn')).items()
                                  if k not in t})
                def put(tag,value,reason):
                    if tag not in t and tag not in patch:patch[tag]=str(estimate(f'{z}.{i}.{tag}',value,reason))
                if z=='hand' and c['card_type']=='MINION' and public_hand_lock(c):
                    put('MODEL_LOCKED_TURNS',1,'client confirms hand minion is locked; exact duration unknown')
                for tag in ('MODEL_LOCKED_TURNS','MODEL_TEMPORARY','MODEL_COMBINED','MODEL_DOOMED_THIS_TURN',
                            'MODEL_KEPT_FROM_LAST_TURN','MODEL_DARKMOON_TICKET','MODEL_LINKED_GROUP','MODEL_SPELL_DATA'):
                    put(tag,0,'missing private item state; neutral approximation')
                put('MODEL_PURCHASE_PRICE',number(t,'INTERACTABLE_OBJECT_COST',number(t,'COST',
                    3 if c['card_type']=='MINION' else info.get('cost',0))),'public/base price approximation')
                put('MODEL_OFFER_PRICE',number(t,'COST',info.get('cost',0)),'displayed/base choice price')
                if c['card_type']=='MINION':
                    put('ATK',info.get('atk',0),'base attack when client omits current stat')
                    put('HEALTH',max(1,info.get('hp',1)),'base health when client omits current stat')
                    races=info.get('races',[])
                    put('CARDRACE',','.join(races) if races else 'NONE','base race; unreported dynamic additional races omitted')
                    aliases={'IMMUNE_ATTACKING':'IMMUNE_WHILE_ATTACKING'}
                    for kw in O.KEYWORD_NAMES:
                        tag=aliases.get(kw,kw)
                        if kw not in t and tag not in t:put(kw,int(kw in info.get('keywords',[])),'static keyword prior; unreported modifications omitted')
                    put('MODEL_SHIELD_HITS',number(t,'DIVINE_SHIELD',int('DIVINE_SHIELD' in info.get('keywords',[]))),
                        'explicit shield count or static prior')
                    sources=modules.get(c['entity_id'],())
                    put('MODEL_ATTACHED_COUNT',len(sources),'distinct active magnetic sources; lower bound'
                        if sources else 'no witnessed magnetic source; private attachments unknown')
                entity_tags[str(c['entity_id'])]=patch
        for i,c in enumerate(ordered_hero_powers(data)):
            g[f'power{i}_price']=number(c['tags'],'INTERACTABLE_OBJECT_COST',number(c['tags'],'COST',
                0 if c['card_id'] == 'TB_BaconShop_HP_104' else self.info.get(c['card_id'],{}).get('cost',0)))
        if choices:
            if hero_choice:kind=1
            elif all(c['card_type']=='HERO_POWER' for c in choices):kind=5
            elif all(c['card_type']=='BATTLEGROUND_TRINKET' for c in choices):kind=6
            elif any(c['tags'].get('QUEST')=='1' for c in choices):kind=7
            else:kind=estimate('pending.kind',2,'generic discover projection; unknown selection subtypes approximated')
            facts['pending']=kind
        result=super().build(reader,data,now=now,facts=facts,allow_owned_choice_block=True,allow_idle_live_tail=True)
        result['source_evidence']='current complete connected tail' if reader.live_tail_current() else 'recent source event'
        # Some inference-only quantities are derived late by the strict projector.
        # Every remaining imputation is recorded rather than called exact.
        view=result['view']
        if view['pending'] == 7:
            for i, row in enumerate(view['choices']):
                if row['card_id'] is None:
                    estimate(f'choices.{i}.card_id', None, 'linked quest reward unavailable')
                if row['cost'] is None:
                    row['cost'] = estimate(f'choices.{i}.cost', 0, 'offered quest goal unavailable')
                    view['unknown'].remove(f'choices.{i}.cost')
        source=view.get('pending_source')
        if (source and source not in self.trained_cards and view['pending']==2 and plain_discovery(data)
                and server_single_request(data) and all(c['card_id'] in self.trained_cards for c in choices)):
            # Scheduled effects can expose a player-owned enchantment ID
            # instead of the original spell. Missing source metadata is safe
            # only when the real offered cards and their authorization are known.
            entity=reader.state.entities.get(interaction.get('source_entity'))
            game=reader.state.entities.get(reader.state.game_entity)
            if entity is not None and (game is None or game.tags.get('BACON_ALT_TAVERN_IN_PROGRESS')!='1'):
                card=entity.card()
                owner=data['local_player_id']
                if (card.card_type=='ENCHANTMENT' and card.zone=='PLAY' and card.controller==owner
                        and card.tags.get('ATTACHED')==str(reader.state.players.get(owner))
                        and card.tags.get('USE_DISCOVER_VISUALS')=='1'):
                    view['pending_source']=estimate('pending_source',None,'unmapped player enchantment for an authorized ordinary discovery')
                    est['pending_source']['source_card_id']=source
        for key in view.get('unknown',[]):
            if key.startswith('global.'):
                name=key[7:]
                view['global'][name]=estimate(key,g.get(name,0),'late missing scalar')
            else:raise Blocked('adapter has an unhandled structural missing field:'+key)
        view['unknown']=[]
        est={k:r for k,r in est.items() if not (k.startswith('global.') and view['global'].get(k[7:])!=r['value'])}
        result['approximation']=dict(mode='public-approx-v1',lossless=False,fields=est,
            legal_actions='real server Options / EntityChoices; never estimated')
        result['comparison']='semantic-v1'
        self.estimates=est
        result['target_heroes']=[]
        if data.get('hero'):
            result['target_heroes'].append({**data['hero'],'is_local':True})
        for entity in reader.state.entities.values():
            if entity.card_id=='TB_BaconShopBob' and entity.tags.get('ZONE')=='PLAY':
                from dataclasses import asdict
                result['target_heroes'].append({**asdict(entity.card()),'is_local':False})
        return result


def direct_target_choice(snapshot, binding, *, hero_powers):
    """Recognize actions whose legal target list is available before the gesture."""
    if not binding.targets or binding.target is not None:
        return False
    if binding.kind == 'hero_power':
        return hero_powers and not binding.branches
    if binding.kind == 'activate':
        return (hero_powers and not binding.branches and binding.sub_option_id is None
                and any(c['entity_id']==binding.source for c in snapshot['client'].get('board',()))
                and any(o.get('id')==binding.option_id and o.get('entity')==binding.source
                        and o.get('error')=='NONE' and set(o.get('targets',()))==set(binding.targets)
                        for o in snapshot.get('options',())))
    if binding.kind == 'play':
        return any(c['entity_id'] == binding.source and c['card_type'] in ('SPELL','BATTLEGROUND_SPELL')
                   for c in snapshot['client']['hand'])
    return False


def prospective_target(snapshot,decision):
    """Model target decision before server commit; explicitly prospective."""
    from .interactions import target_snapshot
    s=target_snapshot(snapshot,(decision,snapshot,0),dict(target_open=True),allow_public_hero=True)
    s.setdefault('approximation',{})['target_timing']='prospective precommit public state'
    return s
