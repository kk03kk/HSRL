"""独立的客户端对象布局投影；绝不向服务器观测或策略伪造实体。"""
import re

REF=re.compile(r'\[entityName=.*? id=(\d+) zone=(\w+) zonePos=(\d+) cardId=(\w*) player=(\d+)\]')
TYPES={'4':'MINION','5':'SPELL','42':'BATTLEGROUND_SPELL'}


class ClientObjects:
    def __init__(self):
        self.entities={};self.active=None;self.seen=False;self.position=0;self.version=0
        self.combat_values={'server':None,'client':None}
        self.combat_starts={'server':0,'client':0}

    def combat_pending(self):
        # A gap between EndCurrentTaskList and PrepareHistory is not the end
        # of combat. The server can already be an entire combat ahead of UI.
        return (self.combat_values['client']=='1'
                or self.combat_starts['server']!=self.combat_starts['client'])

    def snapshot(self):
        copy=ClientObjects();copy.entities={eid:dict(e) for eid,e in self.entities.items()}
        copy.seen=self.seen;copy.position=self.position;copy.version=self.version
        copy.combat_values=dict(self.combat_values);copy.combat_starts=dict(self.combat_starts)
        return copy

    def proofs(self, obs):
        desired = {zone: tuple((card.entity_id, card.position, card.card_id)
                               for card in getattr(obs, zone)) for zone in ('hand', 'shop', 'board')}
        return self._proofs(obs.local_player_id, {card.controller for card in obs.shop}, desired)

    def proofs_from_public(self, data):
        """Use the already decoded server frame, without rebuilding its entities."""
        desired = {zone: tuple((card['entity_id'], card['position'], card['card_id'])
                               for card in data[zone]) for zone in ('hand', 'shop', 'board')}
        return self._proofs(data['local_player_id'], {card['controller'] for card in data['shop']}, desired)

    def _proofs(self, owner, shop_owners, desired):
        actual = {zone: [] for zone in desired}
        for entity, entry in self.entities.items():
            zone = entry.get('ZONE')
            if zone not in ('HAND', '3', 'PLAY', '1'):
                continue
            kind = TYPES.get(entry.get('CARDTYPE'), entry.get('CARDTYPE'))
            if kind not in ('MINION', 'SPELL', 'BATTLEGROUND_SPELL'):
                continue
            try:
                controller = int(entry.get('CONTROLLER', ''))
                position = int(entry.get('ZONE_POSITION', '0'))
            except ValueError:
                continue
            if position <= 0:
                continue
            card = (entity, position, entry.get('card_id', ''))
            if zone in ('HAND', '3'):
                if controller == owner:
                    actual['hand'].append(card)
                continue
            if controller == owner and kind == 'MINION':
                actual['board'].append(card)
            if controller in shop_owners:
                actual['shop'].append(card)
        proofs = {}
        for zone, rows in actual.items():
            observed, expected = tuple(sorted(rows)), tuple(sorted(desired[zone]))
            ready = self.seen and observed == expected
            proofs[zone] = dict(ready=ready, zone=zone, expected=expected, observed=observed,
                                cursor=self.position, reason=None if ready else 'client_object_pending:'+zone)
        return proofs

    def feed(self,method,body,position):
        if method=='GameState.DebugPrintPower' and body in ('CREATE_GAME','RESET_GAME'):
            self.entities.clear();self.active=None;self.seen=False;self.version+=1
            self.combat_values={'server':None,'client':None};self.combat_starts={'server':0,'client':0}
        if method in ('GameState.DebugPrintPower','PowerTaskList.DebugPrintPower'):
            combat=re.fullmatch(r'TAG_CHANGE Entity=GameEntity tag=BACON_IN_COMBAT_PHASE value=([01])',body.strip())
            if combat:
                side='server' if method=='GameState.DebugPrintPower' else 'client'
                value=combat[1]
                if value=='1' and self.combat_values[side]!='1':self.combat_starts[side]+=1
                self.combat_values[side]=value
        if method!='PowerTaskList.DebugPrintPower':return
        self.position=position;self.seen=True;self.version+=1
        if body in ('CREATE_GAME','RESET_GAME'):
            self.entities.clear();self.active=None
            return
        # 引用通常保留旧值，只填空缺，显式TAG_CHANGE才覆盖。
        refs=list(REF.finditer(body))
        for ref in refs:
            eid,zone,pos,cid,controller=ref.groups();entry=self.entities.setdefault(int(eid),{})
            for key,value in dict(ZONE=zone,ZONE_POSITION=pos,card_id=cid,CONTROLLER=controller).items():
                entry.setdefault(key,value)
        created=re.match(r'FULL_ENTITY - Creating ID=(\d+) CardID=(\w*)',body)
        updated=body.startswith(('SHOW_ENTITY','CHANGE_ENTITY','FULL_ENTITY - Updating'))
        if created:
            self.active=int(created[1]);self.entities[self.active]={'card_id':created[2]}
            return
        if updated:
            numeric=re.search(r'Entity=(\d+)\b',body)
            self.active=int(numeric[1]) if numeric else int(refs[0][1]) if refs else None
            if self.active is not None:
                if body.startswith('FULL_ENTITY - Updating'):self.entities[self.active]={}
                cid=re.search(r'CardID=(\w*)',body)
                if cid:self.entities.setdefault(self.active,{})['card_id']=cid[1]
            return
        changed=re.match(r'(?:TAG_CHANGE|HIDE_ENTITY -) Entity=(.*?) tag=(\w+) value=(\S+)',body)
        if changed:
            ref,tag,value=changed.groups();match=REF.search(ref)
            eid=int(match[1]) if match else int(ref) if ref.isdigit() else None
            if eid is not None and tag in ('ZONE','ZONE_POSITION','CONTROLLER','CARDTYPE'):
                self.entities.setdefault(eid,{})[tag]=value
            self.active=None
            return
        tag=re.fullmatch(r'tag=(\w+) value=(\S+)',body)
        if tag and self.active is not None and tag[1] in ('ZONE','ZONE_POSITION','CONTROLLER','CARDTYPE'):
            self.entities[self.active][tag[1]]=tag[2]
        elif not tag:self.active=None

    def inspect(self,obs,zone):
        """只比较布局相关字段；数值动画及不相关行不阻塞当前动作。"""
        return self.proofs(obs)[zone]


def bind_capture(before,after):
    """每个区域独立绑定截图前后客户端布局，不用截图之后的对象续命。"""
    if before is None or after is None:return None
    return {zone:{**proof,'capture_consistent':proof['observed']==after[zone]['observed']}
            for zone,proof in before.items()}
