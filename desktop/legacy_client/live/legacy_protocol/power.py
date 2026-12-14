"""Incremental Power.log projection, inspired by the documented hslog protocol.

Not a rules engine. Retains unknown tags. Server option lists are authoritative
evidence; no hard-coded gold curve, card costs or fabricated legal targets.
"""
from __future__ import annotations

from collections import Counter,deque
from dataclasses import dataclass, field
import re
import time

from .model import Action, Card, Kind, Observation, Phase,Resolution, InteractionContext,FrozenTags

LINE = re.compile(r"^[DWE] [\d:.]+ (?P<method>[\w.]+)\(\) -\s*(?P<body>.*)$")
REF = re.compile(r"\[entityName=(.*?) id=(\d+) zone=(\w+) zonePos=(\d+) cardId=(\w*) player=(\d+)\]")
TAG = re.compile(r"tag=(\w+) value=([^\s]+)")
NUM_TYPES = {3: "HERO", 4: "MINION", 5: "SPELL", 10: "HERO_POWER", 2: "PLAYER", 1: "GAME",42:"BATTLEGROUND_SPELL",44:"BATTLEGROUND_TRINKET",12:"GAME_MODE_BUTTON"}
HAND_TYPES = ("MINION","SPELL","BATTLEGROUND_SPELL")
NUM_ZONES = {1: "PLAY", 2: "DECK", 3: "HAND", 4: "GRAVEYARD", 5: "REMOVEDFROMGAME", 6: "SETASIDE"}


def integer(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class VersionedTags(dict):
    """Dirty tracking makes unchanged entity views reusable and immutable."""
    def __init__(self,*a,**kw):super().__init__(*a,**kw);self.version=0
    def __setitem__(self,key,value):
        if key not in self or self[key]!=value:self.version+=1
        super().__setitem__(key,value)
    def __delitem__(self,key):super().__delitem__(key);self.version+=1
    def update(self,*a,**kw):
        for key,value in dict(*a,**kw).items():self[key]=value
    def setdefault(self,key,value=None):
        if key not in self:self[key]=value
        return self[key]
    def clear(self):
        if self:self.version+=1
        super().clear()
    def pop(self,key,*default):
        if key in self:self.version+=1
        return super().pop(key,*default)
    def popitem(self):
        result=super().popitem();self.version+=1;return result
    def __ior__(self,other):self.update(other);return self


@dataclass
class Entity:
    id: int
    card_id: str = ""
    name: str = ""
    tags: dict[str, str] = field(default_factory=dict)
    trinket_granting_power: str | None = field(default=None, init=False)
    _cached_key: tuple|None=field(default=None,init=False,repr=False,compare=False)
    _cached_card: Card|None=field(default=None,init=False,repr=False,compare=False)

    def __post_init__(self):self.tags=VersionedTags(self.tags)

    def card(self) -> Card:
        if not isinstance(self.tags,VersionedTags):self.tags=VersionedTags(self.tags);self._cached_key=None
        key=(self.card_id,self.name,self.tags.version)
        if key==self._cached_key:return self._cached_card
        health = integer(self.tags.get("HEALTH"))
        if health is not None:
            health -= integer(self.tags.get("DAMAGE"), 0)
        ct = self.tags.get("CARDTYPE", "")
        zone = self.tags.get("ZONE", "")
        result=Card(self.id, self.card_id, self.name,
                    integer(self.tags.get("CONTROLLER")), NUM_ZONES.get(integer(zone), zone),
                    integer(self.tags.get("ZONE_POSITION"), 0), NUM_TYPES.get(integer(ct), ct),
                    integer(self.tags.get("ATK")), health,
                    integer(self.tags.get("TECH_LEVEL")), integer(self.tags.get("COST")), FrozenTags(self.tags))
        self._cached_key=key;self._cached_card=result
        return result


class PowerState:
    def __init__(self, player_id: int | None = None):
        self.forced_player = player_id
        self.local_player_id = player_id
        self.entities: dict[int, Entity] = {}
        self.players: dict[int, int] = {}
        self.aliases: dict[str, int] = {}
        self.pending_alias_tags: dict[str, dict] = {}
        self.game_entity: int | None = None
        self.mode = "unknown"
        self.build = None
        self.scene = None
        self.revision = 0
        self.generation = 0
        self.active_entity: int | None = None
        self.options: list[dict] = []
        self.options_pending=False
        self.current_option: dict | None = None
        self.current_sub_option: dict | None = None
        self.choice: dict | None = None
        self.choice_rows: dict[int, int] = {}
        self.power_provider: str | None = None
        self.stats = Counter()
        self.last_error: str | None = None
        self.block_stack=[]
        self.resolutions=deque(maxlen=128)
        self.chosen_context=None
        self.power_lines=0;self.chosen_log_position=None
        self.chosen_rows={};self.chosen_count=None;self.chosen_owner=None
        self.projection_invalid_reason=None
        self.choice_display={}
        from .client_objects import ClientObjects
        self.client_objects=ClientObjects()
        self.client_task_list=None
        self.client_submission_position=None
        self.client_playback_position=None
        self.combat_hero_damage = None
        self.last_option_submission=None
        self.recent_option_submissions=deque(maxlen=256)

    def _stacked_magnetic_attachment(self, action):
        if action['kind'] != Kind.PLAY or not action.get('submission'):
            return None
        source = self.entities.get(action['source'])
        if (not source or source.tags.get('MAGNETIC') != '1'
                or (source.id, 'PLAY', 'SETASIDE') not in action.get('zone_transitions', ())):
            return None
        changes = action.get('entity_changes', ())
        attack_tag, health_tag = 'TAG_SCRIPT_DATA_NUM_1', 'TAG_SCRIPT_DATA_NUM_2'
        targets = {new for eid, tag, _, new in changes if eid == source.id and tag == attack_tag and new != '0'}
        host = integer(source.tags.get(attack_tag))
        if not host or targets != {str(host)}:
            return None

        # 255790 merges a repeated Amplifier into the existing enchantment.
        # Its creator may be a previous card, including a copy from a triple.
        increases = {}
        for eid, tag, old, new in changes:
            if tag in (attack_tag, health_tag) and integer(new, -1) > integer(old, -1) >= 0:
                increases.setdefault(eid, set()).add(tag)
        new_links = {eid for eid, tag, _, _ in changes if tag == 'ATTACHED'}
        matches = []
        for eid, tags in increases.items():
            if tags != {attack_tag, health_tag} or eid in new_links:
                continue
            attachment = self.entities[eid]
            # In 258741 BG26_146 stacks on its existing e2 enchantment,
            # including a copy carried over from a previous combat.
            if (source.card_id and (attachment.card_id == source.card_id + 'e'
                    or (source.card_id, attachment.card_id) == ('BG26_146', 'BG26_146e2'))
                    and attachment.tags.get('MAGNETIC') == '1'
                    and attachment.tags.get('CARDTYPE') == 'ENCHANTMENT'
                    and attachment.tags.get('CONTROLLER') == str(self.local_player_id)
                    and attachment.tags.get('ZONE') in ('PLAY', '1')
                    and attachment.tags.get('ATTACHED') == str(host)):
                matches.append(eid)
        return (matches[0], host) if len(matches) == 1 else None

    def _finish_block(self,entry,complete,closed_by=None):
        frame=entry["action"]
        if frame:
            if complete or closed_by=='next_options' and frame['kind'] in (Kind.REFRESH,Kind.PLAY,Kind.ACTIVATE,Kind.UPGRADE):
                frame['stacked_magnetic_attachment'] = self._stacked_magnetic_attachment(frame)
                from dataclasses import replace
                observation=replace(self.observe(),resolutions=(),actions=())
                keep={'FROZEN','EXHAUSTED','INTERACTABLE_OBJECT','INTERACTABLE_OBJECT_COST','PREMIUM','MAGNETIC','CARDRACE','ATTACHED','CREATOR',
                      'TAG_SCRIPT_DATA_NUM_1','TAG_SCRIPT_DATA_NUM_2','TAG_SCRIPT_DATA_NUM_3','MAGNETIC_TO_RACE'}
                from .constants import ABILITY_PROGRESS_TAGS
                keep.update(ABILITY_PROGRESS_TAGS)
                fields={zone:tuple(replace(c,tags={k:v for k,v in c.tags.items() if k in keep}) for c in getattr(observation,zone))
                    for zone in ('hand','board','shop','choices','controls')}
                view=replace(observation,**fields).to_dict()
                # Never embed older receipts recursively in new receipts.
                frame['post_state']={k:v for k,v in view.items() if k not in ('resolutions','actions')}
                # Older receipt identities remain available, while complete
                # result snapshots are bounded independently of log length.
                for i,r in enumerate(self.resolutions):
                    if i<len(self.resolutions)-15 and r.post_state is not None:
                        self.resolutions[i]=replace(r,post_state=None)
            self.resolutions.append(Resolution(at_revision=self.revision+1,complete=complete,closed_by=closed_by,log_position=self.power_lines,
                **{**frame,'zone_transitions':tuple(frame.get('zone_transitions',())),
                   'entity_changes':tuple(frame.get('entity_changes',()))}))
            self.stats["resolved_action_blocks" if complete else "partial_action_blocks"]+=1
        if not complete:self.stats["unterminated_blocks"]+=1

    def _abandon_blocks(self,closed_by=None):
        while self.block_stack:self._finish_block(self.block_stack.pop(),False,closed_by)

    def _block_action(self,body):
        bm=re.match(r"BLOCK_START BlockType=(\w+) Entity=(.*?) EffectCardId=.*? Target=(.*?)(?: SubOption=(-?\d+)|$)",body)
        if not bm or self.mode!="GT_BATTLEGROUNDS":return None
        if self.game_entity in self.entities and self.entities[self.game_entity].tags.get("BACON_IN_COMBAT_PHASE")=="1":return None
        block,ref,target_ref,sid=bm.groups()
        eid=self.resolve(ref)
        target=self.resolve(target_ref) if target_ref!="0" else None
        entity=self.entities.get(eid)
        if not entity:return None
        c=entity.card();cid=c.card_id.lower();kind=None;scope=None
        if block=="MOVE_MINION" and c.card_type=="MINION":
            kind=Kind.REORDER;scope="board" if c.controller==self.local_player_id else "shop"
        elif block=="PLAY":
            if c.controller==self.local_player_id:
                if "dragbuy" in cid:kind=Kind.BUY;eid,target=target,None
                elif "dragsell" in cid:kind=Kind.SELL;eid,target=target,None
                elif "techup" in cid:kind=Kind.UPGRADE
                elif "reroll_button" in cid:kind=Kind.REFRESH
                elif "lockall" in cid:kind=Kind.FREEZE
                elif c.zone=="HAND":kind=Kind.PLAY
                elif c.card_type=="HERO_POWER":kind=Kind.HERO_POWER
                elif c.card_type=="GAME_MODE_BUTTON" or c.tags.get("INTERACTABLE_OBJECT")=="1":kind=Kind.ACTIVATE
        if not kind:return None
        frame=dict(kind=kind,source=eid,target=target,sub_option_id=integer(sid) if sid not in (None,"-1") else None,
                   scope=scope,block_type=block,started_at_revision=self.revision+1,started_at_log_position=self.power_lines)
        sent = self.last_option_submission
        if (sent and sent['source'] == entity.id
                and (kind not in (Kind.BUY, Kind.SELL) or sent['target'] == eid)):
            frame['submission']=dict(self.last_option_submission)
        return frame

    def entity(self, eid: int) -> Entity:
        return self.entities.setdefault(eid, Entity(eid))

    def resolve(self, text: str) -> int | None:
        ref = REF.search(text)
        if ref:
            name, eid, zone, pos, cid, pid = ref.groups()
            e = self.entity(int(eid))
            e.card_id = e.card_id or cid
            if name and (not e.name or (cid and cid == e.card_id)):
                e.name = name
            # References often retain OLD values after TAG_CHANGE. Only explicit
            # tags may overwrite known state, otherwise removed combat copies
            # get resurrected by the next ATK/HEALTH update.
            for tag, value in (("ZONE",zone),("ZONE_POSITION",pos),("CONTROLLER",pid)):
                e.tags.setdefault(tag,value)
            self._infer_local(e)
            return e.id
        if text.isdigit():
            return int(text)
        if text == "GameEntity":
            return self.game_entity
        return self.aliases.get(text)

    def _infer_local(self, entity: Entity):
        # UI controller entities exist on the friendly side. Never infer from
        # opponent hands, turn ownership or a hard-coded player number.
        cid = entity.card_id.lower()
        if self.forced_player is None and ("reroll_button" in cid or "techup" in cid):
            pid = integer(entity.tags.get("CONTROLLER"))
            if pid is not None:
                self.local_player_id = pid

    def feed(self, line: str, *, source=None):
        self.stats["lines"] += 1
        if source!='scene' and 'LoadingScreen.' not in line:self.power_lines+=1
        m = LINE.match(line.strip())
        if not m:
            return
        method, body = m.group("method"), m.group("body").strip()
        self.client_objects.feed(method,body,self.power_lines)
        # These are client playback/submission evidence, NOT duplicate game
        # state. They must survive even when GameState is the semantic source.
        if method=='PowerProcessor.PrepareHistoryForCurrentTaskList':
            task=re.search(r'm_currentTaskList=(\d+)',body)
            if task:self.client_task_list=int(task[1])
            return
        if method=='PowerProcessor.EndCurrentTaskList':
            task=re.search(r'm_currentTaskList=(\d+)',body)
            if task and self.client_task_list==int(task[1]):
                self.client_task_list=None;self.client_playback_position=self.power_lines
            return
        if method in ('GameState.SendOption','GameState.SendChoices'):
            self.client_submission_position=self.power_lines
            self.last_option_submission=None
            if method=='GameState.SendOption':
                sent=re.fullmatch(r'selectedOption=(\d+) selectedSubOption=(-?\d+) selectedTarget=(\d+) selectedPosition=(\d+)',body)
                if sent:
                    option_id,sub,target,position=map(int,sent.groups())
                    opt=next((o for o in self.options if o['id']==option_id and o['error']=='NONE'),None)
                    if opt:
                        self.last_option_submission=dict(log_position=self.power_lines,option_id=option_id,
                            source=opt['entity'],owner=self.local_player_id,sub_option_id=sub,target=target,position=position)
                        self.recent_option_submissions.append(self.last_option_submission)
            return
        if method in ('ChoiceCardMgr.WaitThenShowChoices','ChoiceCardMgr.WaitThenHideChoicesFromPacket'):
            event=re.match(r'id=(\d+) (WAIT for taskList \d+|BEGIN|END WAIT)',body)
            if event:
                # BEGIN仅表示协程开始；21:36实战在其后3秒才显示面板。
                # 展示流程交由当前画面证明；隐藏流程不得误标为已显示。
                showing=method=='ChoiceCardMgr.WaitThenShowChoices'
                state=('waiting' if event[2].startswith('WAIT') else 'unknown') if showing else 'hidden'
                self.choice_display[int(event[1])]=state
                self.revision+=1;self.stats['choice_display_'+state]+=1
            return
        if method.startswith("LoadingScreen."):
            scene = re.search(r"currMode=(\w+)", body)
            if scene:
                self.scene = scene[1]
                self.revision += 1
            return
        if "DebugPrintGame" in method:
            if body.startswith("GameType="):
                self.mode = body.split("=", 1)[1]
            elif body.startswith("BuildNumber="):
                self.build = body.split("=", 1)[1]
            else:
                p = re.match(r"PlayerID=(\d+), PlayerName=(.*)", body)
                if p and int(p[1]) in self.players:
                    eid = self.players[int(p[1])]
                    self.aliases[p[2]] = eid
                    self.entity(eid).tags.update(self.pending_alias_tags.pop(p[2], {}))
            self.revision += 1
            return
        if "DebugPrintOptions" in method:
            if re.fullmatch(r"id=\d+",body):self._abandon_blocks('next_options')
            self._options(body)
            self.revision += 1
            return
        if "DebugPrintEntityChoices" in method:
            self._choices(body)
            self.revision += 1
            return
        if "DebugPrintEntitiesChosen" in method or "DebugPrintSendChoices" in method:
            cid = re.match(r"id=(\d+)", body)
            if 'DebugPrintEntitiesChosen' in method:
                if cid:
                    self.chosen_context=(int(cid[1]),self.revision+1);self.chosen_log_position=self.power_lines
                    self.chosen_rows={}
                    count=re.search(r'EntitiesCount=(\d+)',body)
                    self.chosen_count=int(count[1]) if count else None
                    owner=re.search(r'PlayerId=(\d+)',body)
                    ref=re.search(r'Player=(.*?) EntitiesCount=',body)
                    entity=self.entities.get(self.resolve(ref[1])) if ref else None
                    self.chosen_owner=int(owner[1]) if owner else integer(entity.tags.get('PLAYER_ID')) if entity else None
                elif self.chosen_context and (chosen:=re.match(r'Entities\[\d+\]=(.*)',body)):
                    eid=self.resolve(chosen[1]);choice_id,started=self.chosen_context
                    index=int(re.search(r'\[(\d+)\]',body)[1])
                    if eid is not None and index not in self.chosen_rows:
                        self.chosen_rows[index]=eid
                        self.resolutions.append(Resolution(self.revision+1,Kind.CHOOSE,eid,origin='server_choices',block_type='CHOICE:'+str(choice_id),started_at_revision=started,log_position=self.power_lines,started_at_log_position=self.chosen_log_position,choice_owner=self.chosen_owner))
                        self.revision+=1
            if 'DebugPrintEntitiesChosen' in method and cid and self.choice and self.choice["id"] == int(cid[1]) and (self.chosen_owner is None or self.chosen_owner==self.choice['owner']):
                self.choice = None
                self.choice_rows.clear()
                self.revision += 1
            return
        if not method.endswith(".DebugPrintPower"):
            return
        provider = method.split(".")[0]
        if body == "CREATE_GAME":
            if self.power_provider and provider != self.power_provider:
                return
            self.power_provider = provider
            self.entities.clear()
            self.players.clear()
            self.aliases.clear()
            self.pending_alias_tags.clear()
            self.options.clear()
            self.options_pending=False
            self.current_option = self.current_sub_option = None
            self.choice = None
            self.choice_rows.clear()
            self.chosen_context=None
            self.chosen_rows={};self.chosen_count=None;self.chosen_owner=None
            self.projection_invalid_reason=None
            self.choice_display.clear()
            self.client_task_list=None;self.client_submission_position=None;self.client_playback_position=None
            self.combat_hero_damage = None
            self.last_option_submission=None
            self.game_entity = self.active_entity = None
            self.mode = "unknown"
            self.local_player_id = self.forced_player
            self.generation += 1
            self.recent_option_submissions.clear()
            self.block_stack.clear();self.resolutions.clear()
            self.stats["snapshots"] += 1
        elif self.power_provider and provider != self.power_provider:
            return  # GameState projection and animation TaskList are duplicates.
        elif body=='RESET_GAME':
            self.client_task_list=None;self.client_submission_position=None;self.client_playback_position=None
            self.combat_hero_damage = None
            self.last_option_submission=None
            self.recent_option_submissions.clear()
            self._abandon_blocks()
            self.options.clear();self.choice=None;self.choice_rows.clear()
            self.current_option=self.current_sub_option=self.active_entity=None
            self.projection_invalid_reason='reset_requires_fresh_create_game'
            self.stats['unhandled_state_reset']+=1
        elif body.startswith("BLOCK_START "):
            raw_body=line.split(" - ",1)[-1]
            indent=len(raw_body)-len(raw_body.lstrip())
            while not getattr(self,'balanced_async_blocks',False) and self.block_stack and self.block_stack[-1]["indent"]>=indent:
                self._finish_block(self.block_stack.pop(),False)
            frame=self._block_action(body) if not self.block_stack else None
            self.block_stack.append(dict(indent=indent,action=frame))
            self.active_entity=None
        elif body=="BLOCK_END":
            raw_body=line.split(" - ",1)[-1]
            indent=len(raw_body)-len(raw_body.lstrip())
            while not getattr(self,'balanced_async_blocks',False) and self.block_stack and self.block_stack[-1]["indent"]>indent:
                self._finish_block(self.block_stack.pop(),False)
            if self.block_stack and (getattr(self,'balanced_async_blocks',False) or self.block_stack[-1]["indent"]==indent):
                self._finish_block(self.block_stack.pop(),True)
            else:self.stats["unmatched_block_end"]+=1
            self.active_entity=None
        elif gm := re.match(r"GameEntity EntityID=(\d+)", body):
            self.game_entity = self.active_entity = int(gm[1])
            self.entity(self.active_entity).tags["CARDTYPE"] = "GAME"
        elif pm := re.match(r"Player EntityID=(\d+) PlayerID=(\d+)", body):
            eid, pid = int(pm[1]), int(pm[2])
            self.active_entity = eid
            self.players[pid] = eid
            self.entity(eid).tags.update(CARDTYPE="PLAYER", PLAYER_ID=str(pid), CONTROLLER=str(pid))
        elif fm := re.match(r"FULL_ENTITY - Creating ID=(\d+) CardID=(\w*)", body):
            self.active_entity = int(fm[1])
            # FULL_ENTITY is a complete snapshot, unlike SHOW/CHANGE_ENTITY.
            # Recreated ids must not inherit stats/keywords absent from it.
            self.entities[self.active_entity] = Entity(self.active_entity,fm[2])
        elif body.startswith(("FULL_ENTITY - Updating", "SHOW_ENTITY", "CHANGE_ENTITY")):
            numeric = re.search(r"\bEntity=(\d+)\b",body)
            full=body.startswith('FULL_ENTITY - Updating')
            reference=re.sub(r'^FULL_ENTITY - Updating\s+(?:Entity=)?','',body).split(' CardID=',1)[0] if full else body
            self.active_entity = self.resolve(numeric[1] if numeric else reference)
            if self.active_entity is not None:
                if full:self.entity(self.active_entity).tags.clear()
                cm = re.search(r"CardID=(\w*)", body)
                if cm:
                    entity = self.entity(self.active_entity)
                    if cm[1] != entity.card_id:
                        entity.trinket_granting_power = (entity.card_id if body.startswith('CHANGE_ENTITY')
                            and entity.card_id in ('BG30_HERO_304p', 'BG32_HERO_002p') else None)
                    entity.card_id = cm[1]
        elif tc := re.match(r"(?:TAG_CHANGE|HIDE_ENTITY -) Entity=(.*?) tag=(\w+) value=([^\s]+)", body):
            ref, tag, value = tc.groups()
            eid = self.resolve(ref)
            if eid is not None:
                entity=self.entity(eid);old=entity.tags.get(tag)
                # 磁力可叠加到旧附魔；保留本处理根内的目标关联及附魔增量，不能只找新实体。
                magnetic_progress=(entity.tags.get('MAGNETIC')=='1' and
                    tag in ('TAG_SCRIPT_DATA_NUM_1','TAG_SCRIPT_DATA_NUM_2'))
                # 冻结按钮在空店也可能更新自身状态；保留同源处理内的变化，
                # 外层结束缺失时仍可独立核验“已处理”，不能伪造complete。
                freeze_progress=tag=='TAG_SCRIPT_DATA_NUM_1' and any(
                    f['action'] and f['action']['kind']==Kind.FREEZE and f['action']['source']==eid
                    for f in self.block_stack)
                upgrade_progress=tag=='PLAYER_TECH_LEVEL' and any(
                    f['action'] and f['action']['kind']==Kind.UPGRADE for f in self.block_stack)
                common_change=magnetic_progress or freeze_progress or upgrade_progress or tag in (
                    'ZONE','ZONE_POSITION','CONTROLLER','CARDTYPE','PREMIUM','COPIED_FROM_ENTITY_ID','ATTACHED','CREATOR')
                own_player = eid == self.players.get(self.local_player_id)
                activation_change = tag == 'INTERACTABLE_OBJECT' or (
                    own_player and tag in ('NUM_RESOURCES_SPENT_THIS_GAME', '3148'))
                # An Options boundary can close a hero power before BLOCK_END.
                # Keep the effect on its own PLAY root even without zone changes.
                power_change = tag in ('EXHAUSTED', 'HEROPOWER_ACTIVATIONS_THIS_TURN')
                if old!=value and (common_change or activation_change or power_change or tag in ('CARD_TARGET','TAG_SCRIPT_DATA_NUM_1','ATK','HEALTH')):
                    for frame in self.block_stack:
                        action=frame['action']
                        if action:
                            if not common_change and not (
                                    power_change and action['kind'] == Kind.HERO_POWER and eid == action['source']
                                    or
                                    action['kind'] == Kind.ACTIVATE and (
                                        activation_change and (own_player or eid == action['source'])
                                        or action['target'] is not None and (
                                            eid == action['source'] and tag == 'CARD_TARGET'
                                            or eid == action['target'] and tag in ('TAG_SCRIPT_DATA_NUM_1','ATK','HEALTH')))):
                                continue
                            if tag=='ZONE_POSITION' and action['kind']!=Kind.REORDER:continue
                            changes=action.setdefault('entity_changes',[])
                            if len(changes)<512:changes.append((eid,tag,old or '',value))
                if tag=='ZONE' and old!=value:
                    for frame in self.block_stack:
                        action=frame['action']
                        if action and action['source']==eid:
                            transitions=action.setdefault('zone_transitions',[])
                            if len(transitions)<16:transitions.append((eid,NUM_ZONES.get(integer(old),old or ''),NUM_ZONES.get(integer(value),value)))
                referenced=any(eid==o['entity'] or eid in o['targets'] or any(eid==v['entity'] or eid in v['targets'] for v in o.get('sub_options',())) for o in self.options)
                card=entity.card()
                own=card.controller==self.local_player_id and card.card_type in HAND_TYPES+('HERO_POWER','GAME_MODE_BUTTON')
                resource=tag in ('RESOURCES','RESOURCES_USED','TEMP_RESOURCES') and eid==self.players.get(self.local_player_id)
                exhausted_power=(tag=='EXHAUSTED' and value=='1' and own and card.card_type=='HERO_POWER'
                                 and any(o['entity']==eid and o.get('error')=='NONE' for o in self.options))
                relevant=(tag in ('ZONE','CONTROLLER') and (referenced or own)) or resource or exhausted_power or (tag=='BACON_IN_COMBAT_PHASE' and eid==self.game_entity)
                entity.tags[tag] = value
                self._infer_local(entity)
                if tag == "DAMAGE_DEALT_TO_HERO_LAST_TURN" and eid == self.players.get(self.local_player_id):
                    game = self.entities.get(self.game_entity)
                    turn, damage = integer(entity.tags.get("TURN")), integer(value)
                    if game is not None and game.tags.get("BACON_IN_COMBAT_PHASE") == "1" and turn is not None:
                        self.combat_hero_damage = (eid, turn, damage)
                if old!=value and relevant:
                    self.options_pending=True
                    self.options.clear()
                    self.current_option = None
                    self.current_sub_option = None
            else:
                self.pending_alias_tags.setdefault(ref, {})[tag] = value
                self.stats["unresolved_alias_updates"] += 1
            self.active_entity = None
        elif tm := TAG.fullmatch(body):
            if self.active_entity is not None:
                e = self.entity(self.active_entity)
                tag, value = tm.groups()
                old = e.tags.get(tag, '')
                if tag in ('ATTACHED', 'CREATOR') and value != old and self.block_stack:
                    action = self.block_stack[0]['action']
                    if action and action['kind'] == Kind.PLAY:
                        changes = action.setdefault('entity_changes', [])
                        if len(changes) < 512:
                            changes.append((e.id, tag, old, value))
                e.tags[tag] = value
                self._infer_local(e)
        else:
            self.active_entity = None
        self.revision += 1

    def _options(self, body: str):
        if re.fullmatch(r"id=\d+", body):
            self.options_pending=False
            self.options.clear()
            self.current_option = None
            self.current_sub_option = None
        elif om := re.match(r"option (\d+) type=(\w+) mainEntity=(.*?) error=(\w+)", body):
            self.current_option = {"id": int(om[1]), "type": om[2], "entity": self.resolve(om[3]),
                                   "error": om[4], "targets": [], "has_targets": False}
            self.options.append(self.current_option)
            self.current_sub_option = None
        elif sm := re.match(r"subOption (\d+) entity=(.*?) error=(\w+)", body):
            if self.current_option:
                self.current_sub_option = {"id":int(sm[1]), "entity":self.resolve(sm[2]),
                                           "error":sm[3], "targets":[], "has_targets":False}
                self.current_option.setdefault("sub_options",[]).append(self.current_sub_option)
        elif tm := re.match(r"target \d+ entity=(.*?) error=(\w+)", body):
            recipient = self.current_sub_option if self.current_sub_option is not None else self.current_option
            if recipient:
                recipient["has_targets"] = True
            if recipient and tm[2] == "NONE":
                eid = self.resolve(tm[1])
                if eid is not None:
                    recipient["targets"].append(eid)

    def _choices(self, body: str):
        cm = re.match(r"id=(\d+) (?:Player=(.*?) TaskList=\d* |PlayerId=(\d+) )ChoiceType=(\w+) CountMin=(\d+) CountMax=(\d+)", body)
        if cm:
            self.choice = {"id": int(cm[1]), "type": cm[4], "min": int(cm[5]), "max": int(cm[6]), "owner": None}
            task=re.search(r'TaskList=(\d+)',body)
            self.choice.update(source_entity=None,task_list=int(task[1]) if task else None)
            if cm[3]:
                self.choice["owner"] = int(cm[3])
            elif (eid := self.resolve(cm[2])) in self.entities:
                self.choice["owner"] = integer(self.entities[eid].tags.get("PLAYER_ID"))
            self.choice_rows.clear()
        elif body.startswith('Source=') and self.choice:
            self.choice['source_entity']=self.resolve(body.split('=',1)[1])
        elif em := re.match(r"Entities\[(\d+)\]=(.*)", body):
            eid = self.resolve(em[2])
            if self.choice and eid is not None:
                self.choice_rows[int(em[1])] = eid
                if (self.local_player_id is None and self.mode == "GT_BATTLEGROUNDS" and
                    self.choice["type"] == "MULLIGAN" and self.choice["owner"] is not None and
                    integer(self.entities[eid].tags.get("CONTROLLER")) == self.choice["owner"]):
                    self.local_player_id = self.choice["owner"]

    def observe(self, *, source_updated_at=None) -> Observation:
        pid = self.local_player_id
        player = self.entities.get(self.players.get(pid))
        ptags = player.tags if player else {}
        gt = self.entities[self.game_entity].tags if self.game_entity in self.entities else {}
        needed=set(self.choice_rows.values())|{integer(ptags.get('HERO_ENTITY'))}
        reward_ids={integer(self.entities[eid].tags.get('TAG_SCRIPT_DATA_ENT_1')) for eid in self.choice_rows.values()
                    if eid in self.entities and self.entities[eid].tags.get('QUEST')=='1'}
        needed.update(reward_ids)
        for option in self.options:
            for row in (option,*option.get('sub_options',())):
                needed.add(row['entity']);needed.update(row['targets'])
        # Keep archived entities for future log references without rebuilding
        # every dead/combat copy into a Card on each action/receipt snapshot.
        cards = {eid:e.card() for eid,e in self.entities.items() if eid in needed or
            NUM_ZONES.get(integer(e.tags.get('ZONE')),e.tags.get('ZONE')) in ('PLAY','HAND')}
        # Dark Gift identity: the server links minion -> effect entity with
        # DARK_GIFT_ENTITY, and that entity keeps its card id after it leaves
        # PLAY. Publish the linked id on the visible card so a reconstructor
        # can apply the real gift instead of guessing from ATTACHED/name
        # suffixes. No hidden entity is exposed: only the id of a gift that
        # the client already displayed on this owned minion.
        from dataclasses import replace as _replace
        for eid,card in tuple(cards.items()):
            if card.card_type!='MINION' or card.tags.get('HAS_DARK_GIFT')!='1':continue
            gift=self.entities.get(integer(card.tags.get('DARK_GIFT_ENTITY')))
            if gift is None or not gift.card_id or gift.card_id==card.card_id:continue
            cards[eid]=_replace(card,tags=FrozenTags({**card.tags,'DARK_GIFT_CARD_ID':gift.card_id}))
        hero = cards.get(integer(ptags.get("HERO_ENTITY")))
        bob_ids = {integer(e.tags.get('CONTROLLER')) for e in self.entities.values() if 'baconshopbob' in e.card_id.lower()}
        sort = lambda cs: tuple(sorted(cs, key=lambda c: (c.position, c.entity_id)))
        hand = sort(c for c in cards.values() if c.controller == pid and pid is not None and c.zone == "HAND" and c.card_type in HAND_TYPES)
        board = sort(c for c in cards.values() if c.controller == pid and pid is not None and c.zone == "PLAY" and c.card_type == "MINION")
        shop = sort(c for c in cards.values() if c.controller in bob_ids and c.controller != pid and c.zone == "PLAY" and c.card_type in HAND_TYPES)
        is_bg = self.mode == "GT_BATTLEGROUNDS"
        phase = Phase.UNKNOWN
        if is_bg and pid is not None and player:
            # A newly created lobby can have a player/hero while still waiting
            # for the other players. Absence of combat is not recruit evidence.
            phase = Phase.COMBAT if gt.get("BACON_IN_COMBAT_PHASE") == "1" else Phase.RECRUIT if 'RESOURCES' in ptags else Phase.UNKNOWN
        if gt.get("STATE") in ("COMPLETE", "3") or ptags.get("PLAYSTATE") in ("WON", "LOST", "TIED", "CONCEDED", "4", "5", "6", "8"):
            phase = Phase.GAME_OVER
        if self.scene and self.scene not in ("GAMEPLAY", "INVALID"):
            phase = Phase.MENU
        warnings = []
        if self.projection_invalid_reason:warnings.append('state_health:'+self.projection_invalid_reason)
        if self.chosen_count is not None and len(self.chosen_rows)<self.chosen_count:
            warnings.append('state_health:choice_receipt_incomplete')
        if not is_bg:
            warnings.append("solo_battlegrounds_mode_not_confirmed")
        if pid is None:
            warnings.append("local_player_unknown: supply --player-id or wait for friendly control entities")
        gold = None
        if "RESOURCES" in ptags:
            gold = max(0, integer(ptags.get("RESOURCES"), 0) + integer(ptags.get("TEMP_RESOURCES"), 0) - integer(ptags.get("RESOURCES_USED"), 0))
        elif (is_bg and pid is not None and phase == Phase.UNKNOWN and ptags.get("TURN") == "1"
              and self.choice and self.choice.get("owner") == pid and self.choice.get("type") == "GENERAL"
              and self.choice.get("min") == self.choice.get("max") == 1 and self.choice_rows
              and (power := cards.get(self.choice.get("source_entity"))) is not None
              and power.card_id == "BG22_HERO_201p" and power.controller == pid
              and power.zone == "PLAY" and power.card_type == "HERO_POWER"
              and not integer(ptags.get("TEMP_RESOURCES")) and not integer(ptags.get("RESOURCES_USED"))):
            # Faelin skips turn one. His three discoveries precede the first
            # RESOURCES tag. Do not grant an ordinary recruit phase or mutate tags.
            gold = 0
        if gold is None:
            warnings.append("gold_unknown")
        actions = []
        choices = ()
        interaction = None
        if self.choice and self.choice["owner"] == pid and self.choice_rows and is_bg and phase not in (Phase.GAME_OVER,Phase.MENU):
            phase = Phase.CHOICE
            from dataclasses import replace
            # EntityChoices order is authoritative even when SETASIDE entities
            # have ZONE_POSITION=0 or belong to a different zone's old slots.
            choices = tuple(replace(cards[eid],position=i+1) for i,(_,eid) in enumerate(sorted(self.choice_rows.items())))
            interaction = InteractionContext('choice',self.choice['id'],self.choice['min'],self.choice['max'],
                protocol='server_single' if self.choice['min']==self.choice['max']==1 else 'unknown',
                source_entity=self.choice.get('source_entity'),task_list=self.choice.get('task_list'),
                owner=self.choice.get('owner'),choice_type=self.choice['type'],
                display_state=self.choice_display.get(self.choice['id'],'unknown'))
            if interaction.display_state in ('waiting','hidden'):warnings.append('choice_client_'+interaction.display_state)
            if self.choice['max']==1:
                actions = [Action(Kind.CHOOSE, c.entity_id, choice_id=self.choice["id"], evidence="server_choices") for c in choices]
            else:
                actions=[Action(Kind.SELECT,c.entity_id,choice_id=self.choice['id'],evidence='server_choices') for c in choices]
                warnings.append("multi_select_choice_requires_adapter")
        elif phase == Phase.RECRUIT:
            actions = self._actions(cards, pid, hand, board, shop)
        if self.projection_invalid_reason:actions=[]
        upgrade = next((c.cost for c in cards.values() if c.controller == pid and c.zone == "PLAY" and "techup" in c.card_id.lower()), None)
        if phase==Phase.RECRUIT and self.client_objects.combat_pending():
            warnings.append('client_combat_playback_pending')
        return Observation(revision=self.revision, game_id=f"power-{self.generation}", mode=self.mode,
                           phase=phase, local_player_id=pid, turn=integer(ptags.get("TURN")), gold=gold,
                           tavern_tier=integer(ptags.get("PLAYER_TECH_LEVEL")), upgrade_cost=upgrade,
                           hero=hero, hand=hand, board=board, shop=shop, choices=choices,
                           branches=tuple(cards[eid] for eid in dict.fromkeys(v['entity'] for opt in self.options for v in opt.get('sub_options',())) if eid in cards),
                           choice_rewards=tuple(cards[eid] for eid in sorted(e for e in reward_ids if e is not None) if eid in cards and cards[eid].card_type=='BATTLEGROUND_QUEST_REWARD'),
                           actions=tuple(actions), warnings=tuple(warnings), captured_at=time.time(),
                           source_updated_at=source_updated_at, build=self.build, scene=self.scene,resolutions=tuple(self.resolutions),interaction=interaction,
                           controls=tuple(c for c in cards.values() if c.controller==pid and c.zone=='PLAY' and c.card_type!='MINION'),log_position=self.power_lines,
                           client_task_list=self.client_task_list,client_submission_position=self.client_submission_position,
                           client_playback_position=self.client_playback_position,
                           options_pending=self.options_pending,
                           ready=not any(w.startswith(('state_health:','choice_client_','client_combat_')) for w in warnings))

    def _actions(self, cards, pid, hand, board, shop):
        # Recruit authorizations are converted once, by live.actions.bind_actions.
        return []
