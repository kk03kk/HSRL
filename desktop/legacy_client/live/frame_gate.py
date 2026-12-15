"""Bounded, action-local two-frame evidence. All backends are injected."""
import time
from functools import cached_property
import numpy as np
from .contracts import is_hero_draft,Blocked,HandGripUnavailable,digest,state_stamp
from .vision import crop_box,pixel_motion
from .practical import PracticalGeometry,interpret_frame


def patch_correlation(first,second):
    """Brightness-normalised similarity of two same-size patches.

    Card art is unchanged while a choice panel dims the non-hovered cards or
    adds a gold rim, so a correlation is the right continuity signal; absolute
    colour thresholds are not. Different cards score far below 0.5.
    """
    a=np.asarray(first.convert('L'),dtype=np.float32);b=np.asarray(second.convert('L'),dtype=np.float32)
    if a.shape!=b.shape or a.size==0:return 0.
    a=a-a.mean();b=b-b.mean()
    denominator=float(np.sqrt((a*a).sum())*np.sqrt((b*b).sum()))
    if denominator<1e-6:return 0.
    return float((a*b).sum()/denominator)


def inside_hit(point,box):
    x,y=point
    left,top,width,height=box
    return (width>0 and height>0 and left+.18*width<=x<=left+.82*width
            and top+.18*height<=y<=top+.82*height)


def layout_key(snapshot):
    data=snapshot['client']
    synthetic=(data.get('interaction') or {}).get('authority') in ('pinned_server_option','pinned_server_subOptions')
    return digest(dict(game=snapshot['game_id'],turn=data.get('turn'),phase=data['phase'],pending=0 if synthetic else snapshot['view']['pending'],
        interaction=None if synthetic else data.get('interaction'),market_row=data.get('market_row_entities'),
        zones={z:[tuple(c.get(k) for k in ('entity_id','card_id','position','controller'))
                  for c in ([] if synthetic and z=='choices' else data.get(z,[]))]
               for z in ('hand','board','shop','choices','branches')}))


def minion_insertion(data,binding):
    return bool(binding and binding.kind=='play' and binding.target is None
                and isinstance(binding.position,int) and any(
                    c.get('entity_id')==binding.source and c.get('card_type')=='MINION'
                    for c in data.get('hand',())))


def dependency_regions(profile,snapshot,binding=None,*,action_local=False,geometry=None,board_anchored=False,
                       hand_anchored=False):
    data=snapshot['client']
    regions={'board':[.20,.46,.63,.23],'hand':[.20,.78,.61,.21],'shop':[.20,.27,.49,.20]}
    kind=binding.kind if binding else None
    if data.get('choices') and snapshot['view']['pending']!=4:
        points,_=(geometry or PracticalGeometry(profile)).locations(snapshot);result=[]
        for c in data['choices']:
            x,y=points['entity:'+str(c['entity_id'])]
            x0=max(0,x-.08);y0=max(0,y-.18)
            result.append([x0,y0,min(.16,1-x0),min(.36,1-y0)])
        result.append([.43,.74,.14,.10])
        return result
    # 旧执行器按动作对象准入。HUD按键不依赖整排随从的持续光效；
    # 仍核验真实Options、按钮局部双帧、遮罩及悬停后状态。
    controls=kind in ('refresh','freeze','upgrade','hero_power','dark_gift') or (kind=='activate' and binding.source in {c['entity_id'] for c in data.get('controls',[])})
    zones=() if controls else {'buy':('shop','hand'),'play':('hand','board'),'sell':('board','hand'),
        'move':(),'magnetize':('hand','board'),'refresh':('shop',),'freeze':('shop',),
        'upgrade':('shop',),'target':('hand','board','shop')}.get(kind,('hand','board','shop'))
    # A minion insertion only depends on the two neighbours that define the
    # destination slot. Requiring the *whole* board strip to be pixel-idle
    # charged ~2 s after every play (battlecry/effect animations anywhere in the
    # row). The neighbours' own boxes still catch a real reflow, which is the
    # hazard this guard exists for.
    insertion=minion_insertion(data,binding)
    if insertion:zones=('hand',)
    normal_buy=False
    if action_local and binding:
        if (kind=='buy' and len(data.get('hand',()))<7 and not data.get('interaction')
                and any(card['entity_id']==binding.source for card in data.get('shop',()))):
            # Ordinary purchases select the shop entity at mouse-down. The
            # hand is a common drop zone and needs no stationary card under its hit point.
            normal_buy=True
            zones=('shop',)
        elif kind=='sell':
            zones=('board',)
        elif kind=='play' and not binding.target and not binding.targets and not binding.branches:
            # An untargeted spell uses the container, not a minion in the row.
            zones=('hand',)
        elif kind=='target' and (data.get('interaction') or {}).get('authority')=='pinned_server_option' and any(
                c['entity_id']==binding.target for c in data.get('board',[])):
            # The pinned action cannot target the shop or hand. Still compare
            # the selected board slot and verify the pending UI before pressing.
            zones=()
    if board_anchored:zones=tuple(z for z in zones if z!='board')
    if hand_anchored:zones=tuple(z for z in zones if z!='hand')
    result=[regions[z] for z in zones]
    # Source/target controls and insertion points must also remain still.
    if binding and kind!='end':
        from .contracts import Decision,state_stamp
        geometry=geometry or PracticalGeometry(profile)
        plan=geometry.plan(Decision(snapshot['game_id'],snapshot['revision'],state_stamp(snapshot),
            binding.action,binding,'',''),snapshot)
        # A targeted spell dropped on an existing minion animates exactly at its
        # destination (blood gems: the +1/+1 sparkle). Requiring that small box
        # to be pixel-idle blocked every second gem for ~1.9 s. The destination
        # identity/order is pinned by the exact semantic stamp re-checked around
        # this capture, and the broad board region below still catches a real
        # row reflow, so only the animated destination box is exempt.
        animated_destination=bool(kind=='play' and binding.target is not None and any(
            c.get('entity_id')==binding.source and c.get('card_type') in ('SPELL','BATTLEGROUND_SPELL')
            for c in data.get('hand',[])))
        for row in plan:
            if row[0]=='move_pointer':continue
            points=list(row[1:])
            if animated_destination and row[0]=='drag':points=points[:1]
            if normal_buy and row[0]=='drag':points=points[:1]
            # The slot is pinned by the adjacent physical cards plus the server order.
            # A buff or summon animation on the empty drop area cannot move that slot.
            if insertion and board_anchored and row[0]=='drag':points=points[:1]
            if board_anchored and kind=='sell' and row[0]=='drag':points=points[1:]
            if hand_anchored and row[0]=='drag':points=points[1:]
            for x,y in points:
                x0=max(0,x-.04);y0=max(0,y-.06)
                result.append([x0,y0,min(.08,1-x0),min(.12,1-y0)])
        # A reorder depends on its source, the drop slot and the neighbouring
        # cards defining that slot. The log stamp still pins the whole order.
        if insertion or kind=='move':
            located,_=geometry.locations(snapshot)
            board=data.get('board',[])
            for index in {binding.position-1,binding.position}:
                if not 0<=index<len(board):continue
                point=located.get('entity:'+str(board[index]['entity_id']))
                if point is None:continue
                x,y=point;x0=max(0,x-.03);y0=max(0,y-.05)
                result.append([x0,y0,min(.06,1-x0),min(.10,1-y0)])
    return result


class FrameGate:
    def __init__(self,backend,profile,*,clock=time.monotonic,sleep=time.sleep,min_interval=.06,max_age=.45,out=None):
        self.backend=backend;self.profile=profile;self.clock=clock
        self.min_interval=min_interval;self.max_age=max_age;self.previous=None;self.captures=0
        self.admitted=None;self.sleep=sleep
        self.interruptions=None
        self.out=out;self.saved_blocks=set();self.last_frame=None
        self.saved_dispatch_layouts=set()
        self.branch_press_frame=None
        self.last_branch_wait_saved=-float('inf')
        self.last_hero_probe=None;self.last_branch_probe=None;self.last_hero_wait_saved=-float('inf')
        self.last_choice_probe=None
        self.last_discovery=None
        self.choice_wait_key=None
        self.last_choice_wait_saved=-float('inf')
        self.branch_occlusion=None;self.admitted_binding=None;self.last_motion=None
        self.dispatch_saves=0;self.dispatch_saved_key=None
        # A hovered card lifts for a moment. The press recheck used to inspect
        # that mid-animation frame, cancel, re-admit and hover again, which
        # produced dozens of cancelled presses per discovery panel (the hover
        # animation re-starts identically, so the same phase failed every time).
        self.recheck_settle=.14;self.recheck_attempts=3
        # Rail-support bar for the bounded continuity fallback used when a
        # hover/animation artefact hides one rail of an already authorized row.
        self.recheck_min_support=.42
        # Timestamp of the newest capture that passed local visual checks. The
        # press deadline is measured from this, not from the earlier admission
        # frame: semantic/OCR rechecks themselves take real time.
        self.evidence_at=None
        # Optional asynchronous frame writer (GameTrace).  Encoding a
        # 2560x1600 JPEG costs tens of milliseconds and used to sit directly
        # before the press; the image is evidence, not an input precondition.
        self.frame_writer=None
        self.end_ocr=None
        self.hand_ocr=None
        self.hand_offsets={}
        self.hand_hover_retry=None
        self.discover_wait=None
        self.direct_frame=None
        self.action_local=getattr(getattr(backend,'timing',None),'name',None) in ('fast-v1','rapid-v1')
    @cached_property
    def geometry(self):
        return PracticalGeometry(self.profile)

    def board_action_pose(self,image,snapshot,binding):
        from .target_ui import board_body
        data=snapshot['client']
        if minion_insertion(data,binding) and not data.get('interaction'):
            board=data.get('board',())
            if not 0 <= binding.position <= len(board):
                return None
            adjacent=board[max(0,binding.position-1):binding.position+1]
            if not adjacent:
                return None
            entities=tuple(card['entity_id'] for card in adjacent)
            points=self.geometry.locations(snapshot)[0]
            locations=tuple(points.get('entity:'+str(entity)) for entity in entities)
            if any(point is None for point in locations):
                return None
            centers=tuple(board_body(image,point) for point in locations)
            return (entities,*centers) if all(center is not None for center in centers) else None
        if binding.kind=='sell':
            entity=binding.source
        elif binding.kind=='play' and binding.target is not None and len(data.get('hand',()))<7 and any(
                c['entity_id']==binding.source and c['card_type'] in ('SPELL','BATTLEGROUND_SPELL')
                for c in data.get('hand',())):
            entity=binding.target
        else:
            return None
        if data.get('interaction') or not any(c['entity_id']==entity for c in data.get('board',())):
            return None
        point=self.geometry.locations(snapshot)[0].get('entity:'+str(entity))
        center=board_body(image,point) if point else None
        return (entity,center) if center is not None else None
    def save_dispatch(self,snapshot,binding):
        """Two rotating diagnostic frames, separate from input authorization."""
        if self.out is None or self.last_frame is None or binding is None:return None
        from pathlib import Path
        from dataclasses import asdict
        from .runtime import save
        key=(snapshot['game_id'],snapshot['client'].get('turn'),state_stamp(snapshot),digest(asdict(binding)))
        if key==self.dispatch_saved_key:return self.dispatch_saved_path
        folder=Path(self.out)/'dispatch';folder.mkdir(parents=True,exist_ok=True)
        self.dispatch_saves+=1;name=str(self.dispatch_saves%2)
        path=folder/(name+'.jpg')
        metadata=dict(sequence=self.dispatch_saves,game_id=key[0],turn=key[1],binding=asdict(binding),
            log_position=snapshot['client'].get('log_position'),evidence='compressed final admission frame before hover')
        if minion_insertion(snapshot['client'],binding):
            metadata['adjacent_board_cards_confirmed']=snapshot.get('visual',{}).get('anchored_board_pose') is not None
        def archive(frame_path):
            if self.frame_writer is not None:
                self.frame_writer(frame_path,self.last_frame,metadata,quality=85)
            else:
                self.last_frame.convert('RGB').save(frame_path,quality=85)
                save(frame_path.with_suffix('.json'),metadata)
        archive(path)
        hand=snapshot['client']['hand']
        hand_slot=next((i for i,card in enumerate(hand,1) if card['entity_id']==binding.source),None)
        sample='branch' if binding.kind=='branch' else (
            f'hand-{len(hand)}' if binding.kind in ('play','magnetize') and hand_slot and 7<=len(hand)<=12 else None)
        if sample and sample not in self.saved_dispatch_layouts:
            metadata.update(hand_count=len(hand),hand_slot=hand_slot)
            archive(folder/(sample+'.jpg'))
            self.saved_dispatch_layouts.add(sample)
        if self.frame_writer and binding.kind=='choose' and snapshot['view'].get('pending') in (2,5) and type(binding.choice_id) is int:
            request=binding.choice_id
            sample=('discover',request)
            if sample not in self.saved_dispatch_layouts:
                proof=dict(metadata,request_id=request,observed_at=snapshot['visual'].get('observed_at'),
                           choice=snapshot['visual'].get('choice_ui'),entrance=snapshot['visual'].get('discover_entrance',False))
                self.frame_writer(folder/f'discover-{request}-ready.jpg',self.last_frame,proof,quality=85)
                if self.discover_wait and self.discover_wait[0]==(snapshot['game_id'],request):
                    _, at, image, measured=self.discover_wait
                    self.frame_writer(folder/f'discover-{request}-waiting.jpg',image,
                                      dict(metadata,request_id=request,observed_at=at,choice=measured),quality=85)
                self.saved_dispatch_layouts.add(sample)
        self.dispatch_saved_key=key;self.dispatch_saved_path=str(path)
        return str(path)
    def direct_window(self):
        window=self.backend.window()
        if list(window.rect[2:])!=self.profile['client_size'] or window.dpi!=self.profile['dpi']:
            raise Blocked('client geometry differs from autoplay profile')
        return window

    def direct_candidate(self,snapshot,pending):
        from .choice_ui import plain_discovery
        data=snapshot['client']
        if data.get('timewarp_menu'):
            return self.direct_market_frame(snapshot)
        if (pending and pending[0].binding.targets and pending[0].binding.target is None
                and pending[0].binding.kind=='play' and not pending[0].binding.branches
                and (not data.get('interaction') and not data.get('choices')
                     or (data.get('interaction') or {}).get('mode')=='target')):
            # The source gesture has already been sent. Use its bound target
            # list and the current board, including the battlecry insertion.
            window=self.direct_window()
            return dict(window_token=window.token(),phase=data['phase'],target_open=True,
                        observed_at=self.clock()),None
        if pending and pending[0].binding.targets and not data.get('interaction') and not data.get('choices'):
            # Activation can also pick up a minion. Never infer a targeting
            # cursor just because the server option contains targets.
            image,window,now=self.capture_direct(snapshot)
            visual=interpret_frame(image,window,self.profile,data,pending)
            arrow=visual.get('local_targeting_arrow')
            if arrow is None:
                from .target_ui import targeting_arrow
                arrow=targeting_arrow(image)
            visual.update(local_targeting_arrow=arrow,target_open=arrow,observed_at=now)
            return visual,image
        if (plain_discovery(data) or (not pending and snapshot['view']['pending']==0
                and data['phase']=='recruit' and not data.get('interaction') and not data.get('choices'))):
            window=self.direct_window()
            return dict(window_token=window.token(),phase=data['phase'],observed_at=self.clock()),None
        return None

    def direct_market_frame(self,snapshot):
        from .choice_ui import market_row
        data=snapshot['client']
        image,window,now=self.capture_direct(snapshot)
        proof=market_row(image,data)
        self.last_choice_probe=proof
        if not proof.get('visible'):
            self.save_choice_wait(snapshot,'waiting for the visible Timewarp row',image)
            if proof.get('chronum_visible') and hasattr(self.backend,'leave_choice_hover'):
                self.backend.leave_choice_hover(window)
            raise Blocked('waiting for the visible Timewarp row')
        return dict(window_token=window.token(),phase='discover',choice_ui=proof,
                    confirm_enabled=False,observed_at=now),image

    def capture_direct(self,snapshot):
        image,window=self.backend.capture()
        self.captures+=1
        if list(image.size)!=self.profile['client_size'] or window.dpi!=self.profile['dpi']:
            raise Blocked('client geometry differs from autoplay profile')
        now=self.clock()
        self.last_frame=image
        self.direct_frame=(layout_key(snapshot),image,window,now)
        return image,window,now

    def supports_direct(self,snapshot,pending,binding):
        from .choice_ui import plain_discovery
        if not binding:
            return False
        data=snapshot['client']
        if binding.kind=='choose':
            return bool(data.get('timewarp_menu') or plain_discovery(data))
        if binding.kind=='target':
            request=data.get('interaction') or {}
            return bool(pending and binding.target==binding.source and binding.target in pending[0].binding.targets
                        and request.get('mode')=='target' and request.get('owner')==data.get('local_player_id')
                        and request.get('request_id')==binding.choice_id
                        and any(c['entity_id']==binding.target for c in data.get('choices',())))
        if snapshot['view']['pending'] or data['phase']!='recruit':
            return False
        if binding.branches and not (minion_insertion(data,binding) and not binding.targets):
            return False
        if binding.kind=='buy':
            return len(data['shop'])<=7
        if (binding.kind=='play' and len(data['hand'])>=7 and len(data['hand']) not in (11,12)
                and any(c['entity_id']==binding.target for c in data['hand'])):
            return False
        return binding.kind in ('sell','play','magnetize','activate','refresh','freeze','upgrade','hero_power','dark_gift')

    def expanded_hand_evidence(self,image,snapshot,binding):
        from .hand_hover import calibrated_fan
        hand=snapshot['client']['hand']
        entities=[card['entity_id'] for card in hand]
        if (not binding or (len(hand) not in (11,12) and not (len(hand)==10 and binding.kind=='target'))
                or (binding.source not in entities and binding.target not in entities)):
            return None
        if len(set(entities))!=len(hand) or [c['position'] for c in hand]!=list(range(1,len(hand)+1)):
            raise HandGripUnavailable('expanded hand entity order is incomplete')
        hand_drag=binding.kind=='play' and binding.target in entities
        if hand_drag:
            source=next((c for c in hand if c['entity_id']==binding.source),{})
            options=[o for o in snapshot.get('options',()) if o.get('entity')==binding.source
                     and o.get('error')=='NONE']
            authorized=(all(o.get('has_targets') is True for o in options)
                        and any(o.get('id')==binding.option_id and binding.target in o.get('targets',())
                                for o in options))
            if (source.get('card_type') not in ('SPELL','BATTLEGROUND_SPELL') or binding.source==binding.target
                    or binding.target not in binding.targets or not authorized or binding.branches
                    or binding.sub_option_id is not None):
                raise HandGripUnavailable('expanded hand spell target lacks exact server authorization')
        if preview:=snapshot.get('target_preview'):
            # The previewed battlecry minion already occupies its board slot
            # while the server hand still contains its uncommitted source.
            source=preview['source']['entity_id']
            entities=[eid for eid in entities if eid!=source]
        count=len(entities)
        badges=calibrated_fan(image,self.profile,count)
        grips=self.profile.get('crowded_hand_grips',{}).get(str(count)) if badges else None
        sample=('expanded-hand',count,bool(grips))
        if self.out and self.frame_writer and sample not in self.saved_dispatch_layouts:
            from pathlib import Path
            path=Path(self.out)/'dispatch'/f'expanded-hand-{count}-{"measured" if grips else "unresolved"}.jpg'
            self.frame_writer(path,image,dict(entities=entities,grips=grips,source=binding.source,
                target=binding.target,turn=snapshot['client'].get('turn')),quality=95)
            self.saved_dispatch_layouts.add(sample)
        if not grips:
            raise HandGripUnavailable('visible expanded hand does not match the complete client row')
        proof=dict(entities=entities,grips=grips)
        if hand_drag:
            proof['drag']=dict(source=binding.source,target=binding.target,badges=badges)
        return proof

    def held_hand_target(self,snapshot,*,targeting_witness=False):
        """Identify the authorized target in the fan actually rendered while held."""
        from .hand_hover import calibrated_fan
        from .target_ui import targeting_arrow
        row=snapshot['visual']['expanded_hand']
        source,target=(row['drag'][k] for k in ('source','target'))
        entities=row['entities']
        if entities!=[c['entity_id'] for c in snapshot['client']['hand']]:
            raise HandGripUnavailable('expanded hand changed during drag')
        image,window=self.backend.capture(park_pointer=False)
        if (window.token()!=snapshot['visual']['window_token'] or window.dpi!=self.profile['dpi']
                or list(image.size)!=self.profile['client_size']):
            raise HandGripUnavailable('window changed while locating the held hand target')
        # A client may close the gap, or retain the held card's original slot.
        # In the latter case an unchanged resting frame cannot witness pickup.
        for remove_source in (True,False):
            surviving=[(e,b) for e,b in zip(entities,row['drag']['badges']) if not remove_source or e!=source]
            ids,expected=zip(*surviving)
            n=len(ids)
            if (calibrated_fan(image,self.profile,n)==expected
                    and (remove_source or targeting_witness or targeting_arrow(image))):
                x,y=self.profile['crowded_hand_grips'][str(n)][ids.index(target)]
                return dict(entity=target,position=ids.index(target)+1,count=n,point=(x/image.width,y/image.height))
        raise HandGripUnavailable('held spell has no uniquely witnessed hand target')

    def discovery_changed(self,image,data,now):
        """The next server choice can arrive while the preceding offer is still painted."""
        # Keep a small crop of the card faces, independent of hover/border colour.
        w,h=image.size
        faces=image.crop((int(.14*w),int(.31*h),int(.86*w),int(.53*h))).convert('L').resize((144,32))
        key=(data['game_id'],data.get('turn'))
        request=(data['interaction']['request_id'],tuple(c['card_id'] for c in data['choices']))
        if self.last_discovery:
            old_key,old,then,previous=self.last_discovery
            if (key==old_key and request[0]!=old[0] and now-then<2 and request[1]!=old[1]
                    and patch_correlation(previous,faces)>.985):
                return False
        self.last_discovery=(key,request,now,faces)
        return True

    def direct_admit(self,snapshot,pending,binding):
        from .choice_ui import inspect,discovery_hit
        from .lifecycle import server_single_request
        from .hand_hover import calibrated_fan,visible_hand_grip

        old=snapshot['visual']
        data=snapshot['client']
        hand=data['hand']
        kind=binding.kind
        choice=kind=='choose'
        if choice and data.get('timewarp_menu'):
            request=server_single_request(data)
            if not request or request[1]!=binding.choice_id or binding.source not in {e for e,_ in request[3]}:
                raise Blocked('Timewarp purchase is not in the current server request')
            prior=self.direct_frame
            if (prior and prior[0]==layout_key(snapshot) and old.get('observed_at')==prior[3]
                    and self.clock()-prior[3]<self.max_age and (old.get('choice_ui') or {}).get('visible')):
                visual=old
            else:
                visual,_=self.direct_market_frame(snapshot)
            proof=visual['choice_ui']
            if binding.source not in proof['entities']:
                raise Blocked('authorized Timewarp purchase is absent from the visible row')
            index=proof['entities'].index(binding.source)
            x,y,w,h=proof['boxes'][index]
            hit=(x+w/2,y+h/2)
            if [i for i,box in enumerate(proof['boxes']) if inside_hit(hit,box)]!=[index]:
                raise Blocked('Timewarp purchase does not have a unique visible slot')
            return dict(visual,direct_dispatch=True,admitted=True,market_drag_source=hit)
        target=kind=='target'
        dense=kind in ('play','magnetize') and len(hand)>=7
        landing=snapshot.get('new_hand_source')==binding.source and kind in ('play','magnetize')
        visual=dict(old,direct_dispatch=True,admitted=True,evidence='current client authorization and calibrated hit',
                    phase='discover' if choice else data['phase'])
        visual.pop('expanded_hand',None)
        visual.pop('hand_source_proof',None)
        hand_ids={c['entity_id'] for c in hand}
        expanded=(len(hand) in (11,12) or (len(hand)==10 and target)) and (binding.source in hand_ids or binding.target in hand_ids)
        if target:
            activation=pending and pending[0].binding.kind=='activate'
            if activation:
                if (not old.get('local_targeting_arrow') or not old.get('target_open')
                        or self.clock()-old.get('observed_at',float('-inf'))>self.max_age):
                    raise Blocked('waiting for a fresh activation arrow')
                visual['activation_arrow_at']=old['observed_at']
            if expanded:
                image,window,_=self.capture_direct(snapshot)
                visual['expanded_hand']=self.expanded_hand_evidence(image,snapshot,binding)
            else:
                window=self.direct_window()
            if activation and old.get('window_token')!=window.token():
                raise Blocked('activation window changed after arrow capture')
            points,_=self.geometry.locations(dict(snapshot,visual=visual))
            hit=points.get('entity:'+str(binding.target))
            if hit is None:
                raise Blocked('selected target has no slot in the current client layout')
            visual.update(activation_target_hit=hit,model_target_click=True,window_token=window.token(),
                          observed_at=self.clock())
            return visual
        if choice or dense or landing or expanded:
            image,window,now=self.capture_direct(snapshot)
            if expanded:
                visual['expanded_hand']=self.expanded_hand_evidence(image,snapshot,binding)
            if choice:
                proof=inspect(image,self.profile,data,selected_entity=binding.source)
                self.last_choice_probe=proof
                hit=discovery_hit(data,proof,binding.source)
                if hit is None or not self.discovery_changed(image,data,now):
                    reason=('waiting for visible model-selected discovery' if hit is None
                            else 'waiting for previous discovery row to leave')
                    self.discover_wait=((snapshot['game_id'],binding.choice_id),now,image,proof)
                    self.save_choice_wait(snapshot,reason,image)
                    if hasattr(self.backend,'leave_choice_hover'):
                        self.backend.leave_choice_hover(window)
                    raise Blocked(reason)
                visual.update(choice_ui=proof,discover_direct_hit=hit,confirm_enabled=False)
            else:
                points,_=self.geometry.locations(dict(snapshot,visual=visual))
                source=points.get('entity:'+str(binding.source))
                if dense:
                    if ((binding.target in hand_ids and not (visual.get('expanded_hand') or {}).get('drag'))
                            or not (expanded or calibrated_fan(image,self.profile,len(hand)))):
                        # A board tooltip left by the preceding drag can hide the
                        # badge row indefinitely. Move only, then demand a new frame.
                        if not pending and hasattr(self.backend,'leave_choice_hover'):
                            self.backend.leave_choice_hover(window)
                        raise HandGripUnavailable('waiting for calibrated hand grip')
                    card=next(c for c in hand if c['entity_id']==binding.source)
                    visual['hand_source_proof']=dict(entity=binding.source,position=card['position'],
                        count=len(hand),point=source,method='measured_expanded_fan' if expanded else 'calibrated_fan')
                elif landing and not visible_hand_grip(image,source):
                    raise Blocked('waiting for the new hand card at its drag slot')
                if landing:
                    visual['new_hand_slot_visible']=binding.source
            visual.update(window_token=window.token(),observed_at=now)
        else:
            window=self.direct_window()
            visual.update(window_token=window.token(),observed_at=self.clock())
        if kind=='activate' and binding.target is not None and binding.target in binding.targets:
            visual['activation_source_only']=True
        return visual

    def observe(self,snapshot,pending=None,binding=None,*,revalidate=False):
        self.last_frame=None;self.last_hero_probe=None;self.last_branch_probe=None;self.last_choice_probe=None
        try:return self._observe(snapshot,pending,binding,revalidate=revalidate)
        except Blocked as exc:
            if snapshot['client'].get('choices') and not is_hero_draft(snapshot['client']):
                self.save_choice_wait(snapshot,str(exc),self.last_frame)
            if self.out is not None and self.last_frame is not None and len(self.saved_blocks)<12:
                key=(snapshot['game_id'],snapshot['client'].get('turn'),str(exc))
                if key not in self.saved_blocks:
                    from pathlib import Path
                    from .runtime import save
                    self.saved_blocks.add(key);folder=Path(self.out);folder.mkdir(parents=True,exist_ok=True)
                    name=f'{len(self.saved_blocks):02d}'
                    data=snapshot['client']
                    metadata=dict(reason=str(exc),game_id=snapshot['game_id'],
                        turn=data.get('turn'),phase=data.get('phase'),interaction=data.get('interaction'),
                        choices=[{k:c.get(k) for k in ('entity_id','card_id','card_type')} for c in data.get('choices',[])],
                        interruption_probe=getattr(self.interruptions,'last_probe',None),hero_probe=self.last_hero_probe,
                        branch_probe=self.last_branch_probe,choice_probe=self.last_choice_probe,
                        motion=self.last_motion)
                    if self.frame_writer is not None:
                        self.frame_writer(folder/(name+'.jpg'),self.last_frame,metadata,quality=90)
                    else:
                        self.last_frame.convert('RGB').save(folder/(name+'.jpg'),quality=90)
                        save(folder/(name+'.json'),metadata)
                if str(exc).startswith('waiting for visible hero') and self.clock()-self.last_hero_wait_saved>=2:
                    from pathlib import Path
                    from .runtime import save
                    folder=Path(self.out);folder.mkdir(parents=True,exist_ok=True)
                    # Keep the first evidence above and refresh this explicitly
                    # named latest sample while loading. It is never a source
                    # artifact or an authorization frame for a pending input.
                    latest=dict(reason=str(exc),game_id=snapshot['game_id'],
                        interaction=snapshot['client'].get('interaction'),hero_probe=self.last_hero_probe)
                    if self.frame_writer is not None:
                        self.frame_writer(folder/'hero-wait-last.jpg',self.last_frame,latest,quality=90)
                    else:
                        self.last_frame.convert('RGB').save(folder/'hero-wait-last.jpg',quality=90)
                        save(folder/'hero-wait-last.json',latest)
                    self.last_hero_wait_saved=self.clock()
            raise
    def _observe(self,snapshot,pending=None,binding=None,*,revalidate=False):
        from .choice_ui import plain_discovery
        ordinary=self.action_local and snapshot['view'].get('pending') in (2,5) and plain_discovery(snapshot['client'])
        if revalidate and self.previous and not ordinary and snapshot['view'].get('pending')!=1:
            # Model computation overlaps this minimum frame interval. There is
            # only one bounded residual wait, rather than two full settle loops.
            self.sleep(max(0,self.min_interval-(self.clock()-self.previous[3])))
        image,window=self.backend.capture();self.captures+=1;now=self.clock();self.last_frame=image
        if list(image.size)!=self.profile['client_size'] or window.dpi!=self.profile['dpi']:
            raise Blocked('client geometry differs from autoplay profile')
        choice_regions=[];data=snapshot['client'];interaction=data.get('interaction') or {}
        if data.get('choices') and interaction.get('mode')=='choice' and interaction.get('owner')==data.get('local_player_id'):
            points,_=self.geometry.locations(snapshot)
            for c in data['choices']:
                x,y=points['entity:'+str(c['entity_id'])]
                choice_regions.append([max(0,x-.025),max(0,y-.065),.05,.13])
        def interpret(frame,current_window):
            visual=interpret_frame(frame,current_window,self.profile,snapshot['client'],pending)
            self.last_hero_probe=visual.get('hero_ui')
            self.last_branch_probe=visual.get('branch_ui')
            if visual['phase']=='hero' and not visual.get('hero_ui',{}).get('visible'):
                self.previous=None;self.admitted=None
                raise Blocked('waiting for visible hero row; no hero input sent')
            data=snapshot['client'];interaction=data.get('interaction') or {}
            if data.get('choices') and interaction.get('mode')=='choice' and visual['phase']!='hero':
                from .choice_ui import inspect
                if binding and binding.kind=='choose' and snapshot['view'].get('pending') in (2,5):
                    visual['choice_ui']=inspect(frame,self.profile,data,selected_entity=binding.source)
                else:
                    visual['choice_ui']=inspect(frame,self.profile,data)
                self.last_choice_probe=visual['choice_ui']
                if ordinary and not self.last_choice_probe['visible'] and type(interaction.get('request_id')) is int:
                    self.discover_wait=((snapshot['game_id'],interaction['request_id']),self.clock(),frame,self.last_choice_probe)
                if not visual['choice_ui']['visible'] and not (ordinary and binding is None and not revalidate):
                    self.previous=None;self.admitted=None
                    # Warm the interruption scan during the unavoidable card
                    # entrance, rather than adding full-screen OCR after the
                    # row is ready. This frame never authorizes any input.
                    if self.interruptions:self.interruptions.check(frame,data,pending,choice_regions=choice_regions,
                                                                   choice_visible=False)
                    raise Blocked('waiting for complete visible choice row; no choice input sent')
            return visual
        visual=interpret(image,window)
        if pending and pending[0].binding.branches:
            d=pending[0];key=(d.game_id,d.binding.source,d.stamp)
            if self.branch_occlusion and self.branch_occlusion[0]!=key:self.branch_occlusion=None
            proof=visual.get('branch_ui') or {}
            if (not proof.get('visible') and d.binding.sub_option_id is None and not data.get('choices')
                    and data.get('game_id')==d.game_id and data.get('turn')==pending[1]['client']['turn']):
                self.previous=None;self.admitted=None
                if self.clock()-pending[2]>=1.2:
                    self.save_choice_wait(snapshot,'incomplete branch row',image,branch=d)
                if self.interruptions and self.clock()-pending[2]>=1.2:self.interruptions.check(image,data,pending,choice_regions=choice_regions,
                    choice_visible=bool((visual.get('choice_ui') or {}).get('visible') or (visual.get('hero_ui') or {}).get('visible')))
                raise Blocked('waiting for complete visible branch row; no branch input sent')
            if proof.get('visible') and not self.branch_occlusion:
                from .branch_ui import Occlusion
                self.branch_occlusion=(key,[Occlusion(image,box) for box in proof['boxes']])
            if binding and binding.kind=='branch' and not proof.get('visible'):
                raise Blocked('waiting for complete visible branch row; no branch input sent')
            if binding and binding.kind=='branch' and binding.source not in proof.get('entities',[]):
                raise Blocked('model-selected branch is absent from the visible row')
            if binding and binding.kind=='branch' and not proof['selectable'][proof['entities'].index(binding.source)]:
                raise Blocked('model-selected branch is not visibly enabled')
            self.check_branch_occlusion(image,snapshot,pending,binding)
        else:self.branch_occlusion=None
        def check(frame,branch=None):
            # The pinned two-card row checks both rails, both hits and the
            # original card/owner. A changed frame must establish that again.
            # While these controls are visibly available, running full-screen
            # OCR can take longer than the entire lifetime of the admission.
            if (branch and pending and branch.get('visible') and
                    len(branch.get('entities',()))==2 and not getattr(self.interruptions,'blocked',None)):
                return
            if self.interruptions:self.interruptions.check(frame,data,pending,choice_regions=choice_regions,
                choice_visible=bool((visual.get('choice_ui') or {}).get('visible') or (visual.get('hero_ui') or {}).get('visible')))
            if binding and binding.kind=='end':
                # A visible countdown means the server has already accepted
                # the end of recruiting; there is no button to press until it
                # reaches zero. Treat that as an explicit wait, not as an OCR
                # failure that burns the whole admission interval.
                probe=self.end_control_probe(frame,snapshot)
                visual['end_control']=probe
                if probe.get('countdown') and not probe.get('ready'):
                    raise Blocked('recruiting timer still running; no end-turn input sent')
        check(image,visual.get('branch_ui'))
        # OCR can be slower than the evidence age budget. Refresh afterwards;
        # never timestamp an old pre-OCR frame as a fresh mouse admission.
        if self.clock()-now>self.max_age:
            token=window.token();image,window=self.backend.capture();self.captures+=1;now=self.clock();self.last_frame=image
            if window.token()!=token:raise Blocked('window changed during interruption recognition')
            if list(image.size)!=self.profile['client_size'] or window.dpi!=self.profile['dpi']:
                raise Blocked('client geometry changed during interruption recognition')
            check(image)
            if self.clock()-now>self.max_age:raise Blocked('interruption recognition exceeded fresh-frame budget')
            visual=interpret(image,window)
            if binding and binding.kind=='branch' and not visual.get('branch_ui',{}).get('visible'):
                raise Blocked('branch row changed during interruption recognition')
            self.check_branch_occlusion(image,snapshot,pending,binding)
        key=layout_key(snapshot);old=self.previous
        # The synthetic branch layout differs from its parent on every reopen.
        # The second visual check runs on hover, just before mouse-down.
        row=visual.get('branch_ui') or {}
        if (binding and binding.kind=='branch' and pending and interaction.get('mode')=='branch'
                and interaction.get('owner')==data.get('local_player_id')
                and pending[0].game_id==data.get('game_id')
                and interaction.get('source_entity')==pending[0].binding.source
                and interaction.get('authority')=='pinned_server_subOptions'
                and interaction.get('request_id')=='branch:'+pending[0].stamp
                and row.get('visible') and len(row.get('entities',()))==2
                and row['entities']==[b[0] for b in pending[0].binding.branches]
                and binding.source in row['entities'] and row['selectable'][row['entities'].index(binding.source)]):
            from .branch_ui import Occlusion
            d=pending[0]
            self.branch_occlusion=((d.game_id,d.binding.source,d.stamp),
                                   [Occlusion(image,box) for box in row['boxes']])
            self.branch_press_frame=(key,image)
            self.admitted=(key,window.token(),now)
            self.evidence_at=now
            visual.update(admitted=True,observed_at=now,region_count=0,evidence='owned branch row; recheck on hover')
            return visual,image
        if visual['phase']=='hero' and binding and binding.kind=='choose':
            choices=data['choices']
            if (interaction.get('mode')!='choice' or interaction.get('owner')!=data.get('local_player_id')
                    or interaction.get('request_id')!=binding.choice_id
                    or binding.source not in {card['entity_id'] for card in choices}
                    or str(binding.choice_id) in data.get('choice_sends',{})):
                raise Blocked('hero offer is no longer authorized')
            # The four fixed slots are mapped on the undisturbed hero screen.
            # Hover enlarges the portrait and hides the adjacent rails.
            name='control:confirm' if visual['confirm_enabled'] else 'entity:'+str(binding.source)
            visual.update(hero_choice_hit=self.geometry.locations(snapshot)[0][name],
                          admitted=True,observed_at=now,evidence='owned hero offer and visible calibrated row')
            self.admitted=(key,window.token(),now)
            self.evidence_at=now
            return visual,image
        proof=visual.get('choice_ui') or {}
        if (ordinary and binding and binding.kind=='choose'
                and binding.choice_id==data['interaction']['request_id'] and not visual.get('confirm_enabled')):
            from .choice_ui import discovery_hit
            hit=discovery_hit(data,proof,binding.source)
            if hit is not None:
                # This is the first visible proof. The direct click obtains its
                # second frame at pre-press, before the pointer moves onto a card.
                self.previous=(key,image,window.token(),now,proof)
                self.admitted=(key,window.token(),now)
                self.evidence_at=now
                visual.update(observed_at=now,admitted=True,region_count=0,discover_direct_hit=hit,
                              discover_entrance=True,evidence='owned visible discovery; second frame required before press')
                return visual,image
        if binding is None and not revalidate:
            # Read-only speculation can precede physical readiness. Native input
            # is forbidden until check_action obtains two-frame local admission.
            if old is None or old[0]!=key or old[2]!=window.token() or now-old[3]>self.max_age:
                self.previous=(key,image,window.token(),now,visual.get('choice_ui'));self.admitted=None
            visual.update(observed_at=now,admitted=False,evidence='model candidate only; input admission pending')
            return visual,image
        self.previous=(key,image,window.token(),now,visual.get('choice_ui'))
        if old is None or old[0]!=key or old[2]!=window.token() or now-old[3]>self.max_age:
            self.admitted=None;raise Blocked('collecting fresh layout stability evidence')
        reuse=bool(revalidate and self.admitted and self.admitted[:2]==(key,window.token()) and now-self.admitted[2]<=self.max_age)
        if now-old[3]<self.min_interval and not reuse:
            # Keep the older baseline until enough real frame time elapsed.
            self.previous=old
            raise Blocked('waiting for second stability frame')
        from .interactions import branch_snapshot,target_snapshot
        stage=target_snapshot(branch_snapshot(snapshot,pending,visual),pending,visual,allow_public_hero=True)
        measured_hand=self.expanded_hand_evidence(image,stage,binding)
        if measured_hand:
            visual['expanded_hand']=measured_hand
            stage=dict(stage,visual=visual)
        current_choice=visual.get('choice_ui') or {};old_choice=old[4] if len(old)>4 else None
        measured_choice=bool(binding and binding.kind=='choose' and current_choice.get('visible') and old_choice
            and old_choice.get('visible') and current_choice['entities']==old_choice['entities']
            and len(current_choice['boxes'])==len(old_choice['boxes']))
        early_choice=False
        preview_pose=None
        board_pose=None
        if binding and stage.get('target_preview') and visual.get('local_targeting_arrow'):
            from .target_ui import stable_preview_pose
            preview_pose=stable_preview_pose(old[1],image,stage,binding,self.geometry)
            if preview_pose is not None:
                self.check_branch_occlusion(image,stage,pending,binding)
        if measured_choice:
            # The old executor checks measured card geometry instead of waiting
            # for all art/particles to stop. Keep two fresh complete rows, stable
            # physical boxes and a quiet calibrated hit patch for this source.
            # Rail maxima can move inside a thick glowing rim while the hit
            # and artwork stay still. Allow a small resolution-scaled rim band;
            # the source hit patch below must still pass the pixel comparison.
            x,y=self.geometry.locations(stage)[0]['entity:'+str(binding.source)]
            interaction=stage['client'].get('interaction') or {}
            if (self.action_local and stage['view'].get('pending')==2 and len(current_choice['entities'])==3
                    and interaction.get('mode')=='choice' and interaction.get('display_state') not in ('hidden','waiting')
                    and not visual.get('confirm_enabled')):
                # The same server-owned row is visible in both frames. A
                # click safely inside the selected card in both measured
                # rectangles need not wait for artwork or adjacent cards.
                index=current_choice['entities'].index(binding.source)
                left,top,width,height=current_choice['boxes'][index]
                hit=(left+width/2,top+height/2)
                early_choice=all(proof.get('dim_entity')!=binding.source and
                                 [i for i,box in enumerate(proof['boxes']) if inside_hit(hit,box)]==[index]
                                 for proof in (old_choice,current_choice))
                if early_choice:x,y=hit
            market_choice=(current_choice.get('kind')==8 and old_choice.get('kind')==8
                           and current_choice.get('row_entities')==old_choice.get('row_entities')
                           and current_choice.get('badges')==old_choice.get('badges'))
            if not early_choice and not market_choice:
                for previous_box,current_box in zip(old_choice['boxes'],current_choice['boxes']):
                    limit=(max(4,image.width*.008) if
                        current_choice.get('evidence')=='paired_straight_discovery_rails_at_every_calibrated_hit'
                        and old_choice.get('evidence')==current_choice.get('evidence') else 4)
                    if max(abs(a-b)*scale for a,b,scale in zip(previous_box,current_box,
                            (image.width,image.height,image.width,image.height)))>limit:
                        self.admitted=None;raise Blocked('choice row geometry is still moving')
            boxes=[] if early_choice or market_choice else [[x-.02,y-.03,.04,.06]]
            if visual.get('confirm_enabled'):
                from .practical import confirm_control_rect
                boxes.append(confirm_control_rect(self.profile,data) or [.43,.74,.14,.10])
            if (self.action_local and current_choice.get('kind')==old_choice.get('kind')==6
                    and len(current_choice['entities'])==4 and interaction.get('owner')==data.get('local_player_id')
                    and interaction.get('request_id')==binding.choice_id):
                # Check the untouched panel before moving. No hover dwell for
                # either stage. Keep the normal semantic and frame rechecks.
                if visual.get('confirm_enabled'):
                    visual['trinket_hit']=self.geometry.locations(stage)[0].get('control:confirm')
                elif all([i for i,box in enumerate(row['boxes']) if inside_hit((x,y),box)]
                         ==[current_choice['entities'].index(binding.source)] for row in (old_choice,current_choice)):
                    visual['trinket_hit']=(x,y)
        elif preview_pose is not None:
            boxes=[]
        else:
            if self.action_local and binding and binding.kind in ('sell','play'):
                from .target_ui import matching_centers
                prior=self.board_action_pose(old[1],stage,binding)
                current=self.board_action_pose(image,stage,binding) if prior else None
                if current and current[0]==prior[0] and matching_centers(prior[1:],current[1:],image.width):
                    board_pose=current
            hand_anchored=False
            hand=stage['client'].get('hand',())
            if (self.action_local and len(hand)>=7 and binding and binding.kind in ('play','magnetize')
                    and any(c['entity_id']==binding.source for c in hand)):
                from .hand_hover import calibrated_fan
                fan=calibrated_fan(image,self.profile,len(hand))
                hand_anchored=bool(fan and fan==calibrated_fan(old[1],self.profile,len(hand)))
            boxes=dependency_regions(self.profile,stage,binding,action_local=self.action_local,
                                     geometry=self.geometry,board_anchored=board_pose is not None,
                                     hand_anchored=hand_anchored)
        motion=[pixel_motion(old[1],image,crop_box(box,image.size)) for box in boxes]
        if any(value>10. for value in motion):
            # Name the boxes that moved: the next run can then say whether it
            # was the source card, a neighbour or a whole-zone animation.
            failed=[dict(box=index,mean=round(value,1),rect=[round(v,3) for v in box])
                    for index,(box,value) in enumerate(zip(boxes,motion)) if value>10.]
            self.admitted=None;self.last_motion=dict(failed=failed,boxes=len(boxes))
            detail=','.join('box%d=%s'%(row['box'],row['mean']) for row in failed[:3])
            raise Blocked('action-dependent card layout is still moving ('+detail+')')
        self.admitted=(key,window.token(),now)
        self.evidence_at=now
        if binding and binding.kind=='branch':
            from .branch_ui import Occlusion
            # 用最终准入帧刷新模板，避免保留抉择入场时较小的卡图。
            d=pending[0];self.branch_occlusion=((d.game_id,d.binding.source,d.stamp),
                [Occlusion(image,box) for box in visual['branch_ui']['boxes']])
            self.branch_press_frame=(key,image)
        visual.update(observed_at=now,admitted=True,region_count=len(boxes),evidence='two fresh frames; exact window/layout; action dependencies')
        if (measured_choice and current_choice.get('kind')==2 and len(current_choice['entities'])==3
                and not visual.get('confirm_enabled') and binding.source in current_choice['entities']):
            selected=current_choice['entities'].index(binding.source)
            left,top,width,height=current_choice['boxes'][selected]
            hit=(left+width/2,top+height/2)
            if all(row.get('dim_entity')!=binding.source and
                   [i for i,box in enumerate(row['boxes']) if inside_hit(hit,box)]==[selected]
                   for row in (old_choice,current_choice)):
                visual['discover_direct_hit']=hit
        if early_choice:
            visual['early_choice_hit']=[x,y]
            visual['evidence']='two complete owned rows; selected hit inside both card rectangles'
        if preview_pose is not None:
            visual['target_preview_hit'],visual['target_preview_centers']=preview_pose
            visual['evidence']='two owned target frames with the target in its measured post-insertion slot'
        if (pending and pending[0].binding.kind=='activate' and binding and binding.kind=='target'
                and visual.get('local_targeting_arrow')
                and (stage['client'].get('interaction') or {}).get('authority')=='pinned_server_option'):
            # Hovering the target can shorten the arrow below the detector's
            # range. Recheck it while the pointer is still away from the target.
            point=self.geometry.locations(stage)[0].get('entity:'+str(binding.target))
            if point is not None:
                visual['activation_target_hit']=point
        if board_pose is not None:
            visual['anchored_board_pose']=board_pose
        return visual,image
    def end_control_probe(self,image,snapshot):
        """Classify the calibrated end-turn neighbourhood without blind clicks.

        Returns either ``ready`` with the exact phrase proof, or a countdown
        observation. The caller must keep waiting in either case until the
        server exposes the start-combat control.
        """
        from .lobby import normalized
        from .vision import OCR
        data=snapshot['client'];interaction=data.get('interaction') or {}
        if data.get('phase')!='recruit' or interaction or not data.get('ready'):
            raise Blocked('end-turn control is not available in a ready recruit phase')
        points,_=self.geometry.locations(snapshot)
        point=points.get('control:end')
        if point is None:raise Blocked('end-turn control is not calibrated')
        x,y=point
        left=max(0,min(x-.055,.78));top=max(0,min(y-.045,.405))
        right=min(1,max(x+.055,.90));bottom=min(1,max(y+.05,.51))
        box=crop_box([left,top,right-left,bottom-top],image.size)
        crop=image.crop(box)
        if self.end_ocr is None:
            self.end_ocr=getattr(self.interruptions,'ocr',None)
            if self.end_ocr is None:
                self.end_ocr=OCR(max_width=1024)
                if self.interruptions is not None:self.interruptions.ocr=self.end_ocr
        rows=self.end_ocr.read(crop)
        found=[text for text,score in rows if score>=.9 and normalized(text)=='开始战斗']
        countdown=[text for text,score in rows if score>=.9 and
                   ('秒' in text or any(ch.isdigit() for ch in text))]
        roi=[round(v,6) for v in (box[0]/image.width,box[1]/image.height,
            (box[2]-box[0])/image.width,(box[3]-box[1])/image.height)]
        if len(found)==1:
            return dict(visible=True,ready=True,text='开始战斗',point=list(point),roi=roi,
                evidence='OCR exact phrase in calibrated end-turn neighbourhood')
        if countdown:
            return dict(visible=True,ready=False,countdown=True,text=countdown[0],point=list(point),
                roi=roi,evidence='OCR recruiting countdown; waiting for start-combat')
        return dict(visible=True,ready=False,countdown=False,point=list(point),roi=roi,
            evidence='end-turn control not yet ready')

    def start_combat_proof(self,image,snapshot):
        """Require the real '开始战斗' control before dispatching EndTurn.

        BG exposes EndTurn as a right-side client button, not a server option.
        The calibrated point alone is insufficient: when the button is absent
        or replaced by a countdown, a blind click could hit unrelated UI. OCR
        only the calibrated control neighbourhood and require one high-
        confidence exact phrase. This is local evidence, not a model estimate.
        """
        probe=self.end_control_probe(image,snapshot)
        if not probe.get('ready'):
            raise Blocked('waiting for real start-combat button; no end-turn input sent')
        return probe
    def _recheck_capture(self,snapshot,reason):
        """One fresh press-time frame, still bound to the admitted window."""
        image,window=self.backend.capture();self.captures+=1;self.evidence_at=self.clock()
        if (list(image.size)!=self.profile['client_size'] or window.dpi!=self.profile['dpi']
                or window.token()!=snapshot['visual']['window_token']):
            raise Blocked(reason)
        return image,window
    @staticmethod
    def hand_hover_key(snapshot, binding, hand):
        return (snapshot.get('game_id'),snapshot['client'].get('turn'),binding.source,
                tuple(c['entity_id'] for c in hand))

    def locate_hand_grip(self, snapshot, point):
        """Prove a fixed source grip on two untouched frames before any hover."""
        from .hand_hover import calibrated_fan

        binding=self.admitted_binding
        data=snapshot['client'];hand=data.get('hand',())
        if (not self.action_local or not binding or binding.kind not in ('play','magnetize')
                or len(hand)<7 or not self.last_frame):
            return None
        key=self.hand_hover_key(snapshot,binding,hand)
        positions=[c['position'] for c in hand]
        grips=self.profile.get('crowded_hand_grips',{}).get(str(len(hand)),())
        card=next((c for c in hand if c['entity_id']==binding.source),None)
        ordinal=(card is not None and len(set(key[-1]))==len(hand)
                 and positions==list(range(1,len(hand)+1)))
        hand_target=binding.kind=='play' and binding.target in key[-1]
        if ordinal and not hand_target and len(grips)==len(hand):
            width,height=self.last_frame.size
            x,y=grips[card['position']-1]
            candidate=(x/width,y/height)
            if tuple(point)==candidate and (before:=calibrated_fan(self.last_frame,self.profile,len(hand))):
                fresh,_=self._recheck_capture(snapshot,'window changed before dense hand drag')
                if calibrated_fan(fresh,self.profile,len(hand))!=before:
                    raise Blocked('calibrated hand fan moved before press; no mouse down sent')
                if pixel_motion(self.last_frame,fresh,(x-10,y-10,x+11,y+11))>10:
                    raise Blocked('selected hand card art moved before press; no mouse down sent')
                snapshot['visual']['hand_source_proof']=dict(entity=card['entity_id'],position=card['position'],
                    count=len(hand),point=candidate,ordinal_verified=True,method='two_calibrated_fan_frames')
                self.hand_hover_retry=None
                return candidate
        if self.hand_hover_retry and self.hand_hover_retry[0]==key and self.clock()<self.hand_hover_retry[1]:
            raise Blocked('waiting for new dense hand evidence after an unverified hover')
        return None

    def locate_hand_press(self, snapshot, point, hover):
        """Verify the lifted card before authorizing a physical press on a dense fan."""
        from .hand_hover import badge_row_present, hovered_title
        from .lobby import normalized
        from .vision import OCR
        hand = snapshot['client'].get('hand') or []
        binding = self.admitted_binding
        if len(hand) < 7 or not binding or binding.kind not in ('play', 'magnetize', 'target', 'activate'):
            return None
        card = next((c for c in hand if c['entity_id'] == binding.source), None)
        if card is None:
            if binding.kind in ('play', 'magnetize'):
                raise Blocked('hand source disappeared before hover')
            return None
        title = normalized(card.get('name') or '').casefold()
        if not title or self.last_frame is None or len({c['entity_id'] for c in hand}) != len(hand):
            raise Blocked('missing dense-hand identity or admitted frame')
        if [c['position'] for c in hand] != list(range(1, len(hand) + 1)):
            raise Blocked('hand slot order changed before hover')
        # A hand-to-hand spell changes the target fan while the button is down.
        # The admitted resting row alone cannot identify its release slot.
        if binding.kind == 'play' and card.get('card_type') in ('SPELL', 'BATTLEGROUND_SPELL'):
            if any(c['entity_id'] == getattr(binding, 'target', None) for c in hand):
                raise Blocked('dense hand spell release target has no measured drag-time row')
        other_names = [normalized(c.get('name') or '').casefold()
                       for c in hand if c['entity_id'] != card['entity_id']]
        multiple = title in other_names or '' in other_names
        if multiple:
            count = str(len(hand))
            badges = self.profile.get('crowded_hand_badges', {}).get(count, [])
            grips = self.profile.get('crowded_hand_grips', {}).get(count, [])
            if len(grips) != len(hand) or len(badges) != len(hand) or not badge_row_present(self.last_frame, badges):
                raise Blocked('same-name cards require all ordinal hand badges')
            width, height = self.last_frame.size
            x, y = grips[card['position'] - 1]
            if abs(point[0]*width - x) > 2 or abs(point[1]*height - y) > 2:
                raise Blocked('same-name source is outside its measured artwork slice')
        if self.hand_ocr is None:
            self.hand_ocr = OCR(title_strip=True)
        key = (len(hand), card['position'])
        # In the verified 258741 seven-card captures these artwork slices
        # lifted the requested title. The offset only orders search candidates.
        first = self.hand_offsets.get(key, -.014 if key in ((7,1),(7,3),(7,4),(7,7)) else 0)
        offsets = (0,) if multiple else tuple(dict.fromkeys((first, 0, -.014, .014)))
        previous = 0
        for offset in offsets:
            candidate = (point[0] + offset, point[1])
            if offset != previous:
                hover(candidate)
            previous = offset
            frame, _ = self._recheck_capture(snapshot, 'window changed during hand hover')
            box = hovered_title(self.last_frame, frame, candidate, title, self.hand_ocr, strip=True)
            proof_method = 'title_strip'
            if box is None:
                self.sleep(.055)
                frame, _ = self._recheck_capture(snapshot, 'window changed while the hand card lifted')
                box = hovered_title(self.last_frame, frame, candidate, title, self.hand_ocr, strip=True)
            if box is None:
                # Slow lift, unusually long title, or a title outside the
                # calibrated strip. Preserve the full exact-name verifier.
                self.sleep(.07)
                frame, _ = self._recheck_capture(snapshot, 'window changed during hand hover')
                self.end_ocr = self.end_ocr or getattr(self.interruptions, 'ocr', None) or OCR(max_width=1024)
                box = hovered_title(self.last_frame, frame, candidate, title, self.end_ocr)
                proof_method = 'full_title_region'
            if box is None:
                continue
            fresh, _ = self._recheck_capture(snapshot, 'window changed after hand title recognition')
            if pixel_motion(frame, fresh, box) <= 7:
                if not multiple:self.hand_offsets[key] = offset
                self.hand_hover_retry=None
                self.last_hand_proof = dict(entity=card['entity_id'], position=card['position'], count=len(hand),
                                            title=title, point=candidate, ordinal_verified=multiple, method=proof_method)
                snapshot.setdefault('visual', {})['hand_source_proof'] = self.last_hand_proof
                if self.out and self.frame_writer:
                    from pathlib import Path
                    key = ('verified-hand', len(hand), multiple)
                    if key not in self.saved_dispatch_layouts:
                        path = Path(self.out) / 'dispatch' / f'hover-{len(hand)}-{int(multiple)}.jpg'
                        self.frame_writer(path, fresh, self.last_hand_proof, quality=90)
                        self.saved_dispatch_layouts.add(key)
                return candidate
        retry_key=self.hand_hover_key(snapshot,binding,hand)
        self.hand_hover_retry=(retry_key,self.clock()+1.5)
        if self.out and self.frame_writer:
            from pathlib import Path
            sample=('unverified-hand',len(hand),card['position'])
            if sample not in self.saved_dispatch_layouts:
                path=Path(self.out)/'dispatch'/f'hover-unverified-{len(hand)}-{card["position"]}.jpg'
                self.frame_writer(path,frame,dict(entity=card['entity_id'],title=title,point=candidate),quality=90)
                self.saved_dispatch_layouts.add(sample)
        raise Blocked('lifted hand card title or ordinal unverified; no mouse down sent')

    def highlight_moved(self,snapshot,image,proof=None):
        """True when a slot that was *not* gold-only at admission is gold-only now.

        Gold frames are legitimate (golden cards), so the detector accepts them.
        A card turning gold after admission is the client highlighting something
        else (stale hover); the only slot allowed to change is the authorized
        one. This keeps the 10/28 "gold elsewhere is not a row" guard without
        rejecting legitimate golden cards.
        """
        from .choice_ui import measured_slot_colors,slot_colors
        binding=self.admitted_binding
        if not (self.previous and self.admitted and binding and binding.kind=='choose'):return False
        if self.previous[0]!=layout_key(snapshot):return False
        try:
            admitted=self.previous[4] if len(self.previous)>4 else None
            if (proof and admitted and proof.get('kind') in (2,5,8) and proof.get('visible')
                    and admitted.get('visible') and admitted['entities']==proof['entities']):
                before=measured_slot_colors(self.previous[1],admitted)
                now=measured_slot_colors(image,proof)
            else:
                before=slot_colors(self.previous[1],self.profile,snapshot['client'])
                now=slot_colors(image,self.profile,snapshot['client'])
        except Blocked:return False
        if len(before)!=len(now) or not before:return False
        def gold_only(row):
            # A "gold highlight" is a slot whose frame was *already* mostly
            # gold at admission, then remains gold on both sides. Green
            # discover rails legitimately change brightness during the hover
            # animation; only a material gold-vs-green transition is a real
            # stale-highlight signal.
            return min(row['gold'])>self.recheck_min_support
        # Only a slot that was NOT gold-only at admission and is gold-only now
        # is evidence that some other object became highlighted. Trinket
        # panels legitimately have all four cards gold; comparing set
        # differences there made every retry fail with the exact same fixed
        # golden set. The admitted frame is the baseline, so a card that was
        # already gold never looks like a new highlight.
        changed={row['entity'] for old,row in zip(before,now)
                 if not gold_only(old) and gold_only(row)
                 and min(row['gold'])>max(self.recheck_min_support,min(row['base'])+.15)}
        return bool(changed-{binding.source})

    def recheck_choice(self,snapshot):
        if not snapshot['visual'].get('choice_ui'):return
        from .choice_ui import inspect,discovery_hit
        binding=self.admitted_binding
        hovered=binding.source if binding and binding.kind=='choose' else None
        admitted=snapshot['visual']['choice_ui']
        expected=admitted['entities']
        cards=snapshot['client'].get('choices',())
        # The source identifies this discover even if Unity has printed the
        # gift tag for only a subset of its options.
        dark_gift=(snapshot.get('action_profile')=='v24-native'
                   and snapshot.get('view',{}).get('pending_source')=='BG36_MidGameEffect_010'
                   and len(cards)==3 and all(card.get('card_type')=='MINION' for card in cards))
        press_point=snapshot['visual'].get('early_choice_hit')
        direct=snapshot['visual'].get('discover_direct_hit')
        if direct is not None:
            # Verify the undisturbed row BEFORE moving the cursor. Hovering a
            # discovery can replace the middle of the row with an enlarged card.
            if snapshot['visual'].get('discover_entrance'):
                self.sleep(max(0,.025-(self.clock()-snapshot['visual']['observed_at'])))
            image,_=self._recheck_capture(snapshot,'discover window changed before press')
            proof=inspect(image,self.profile,snapshot['client'],selected_entity=hovered)
            self.last_choice_probe=proof
            if (hovered in expected and proof.get('visible') and proof['entities']==expected
                    and proof.get('dim_entity')!=hovered
                    and (not snapshot['visual'].get('discover_entrance')
                         or discovery_hit(snapshot['client'],proof,hovered) is not None)
                    and [eid for eid,box in zip(expected,proof['boxes']) if inside_hit(direct,box)]==[hovered]
                    and not self.highlight_moved(snapshot,image,proof)):
                return
            raise Blocked('discover row or target changed before direct click')
        if snapshot['visual'].get('trinket_hit') is not None:
            image,_=self._recheck_capture(snapshot,'trinket window changed before press')
            proof=inspect(image,self.profile,snapshot['client'])
            self.last_choice_probe=proof
            if not proof.get('visible') or proof.get('kind')!=6 or proof['entities']!=expected:
                raise Blocked('trinket row changed before press')
            if self.highlight_moved(snapshot,image,proof):
                raise Blocked('another trinket was highlighted after admission')
            if snapshot['visual'].get('confirm_enabled'):
                from .practical import confirm_button_stats
                prior=snapshot['visual'].get('confirm_button')
                current=confirm_button_stats(image,self.profile,snapshot['client'])
                if not prior or not current or abs(prior['mean']-current['mean'])>12:
                    raise Blocked('trinket confirm control changed before press')
            elif [eid for eid,box in zip(expected,proof['boxes'])
                  if inside_hit(snapshot['visual']['trinket_hit'],box)]!=[hovered]:
                raise Blocked('trinket moved away from selected hit')
            return
        if hovered in expected and not snapshot['visual'].get('confirm_enabled'):
            if press_point is None and len(admitted.get('boxes',()))==len(expected):
                left,top,width,height=admitted['boxes'][expected.index(hovered)]
                press_point=(left+width/2,top+height/2)
        rejected=None
        image=None;proof=None
        for attempt in range(self.recheck_attempts):
            image,window=self._recheck_capture(snapshot,'choice window changed during hover')
            proof=inspect(image,self.profile,snapshot['client'],hovered_entity=hovered)
            self.last_choice_probe=proof
            if admitted.get('kind') == 8:
                from .choice_ui import market_hover_hit
                if market_hover_hit(admitted, proof, hovered, press_point):
                    return
            if proof['visible'] and proof['entities']==expected:
                if press_point is not None and not inside_hit(press_point,proof['boxes'][expected.index(hovered)]):
                    rejected='selected choice moved away from the admitted hit; no button down sent'
                elif not dark_gift and self.highlight_moved(snapshot,image,proof):
                    rejected='another slot was highlighted after admission; no button down sent'
                elif dark_gift and (press_point is None or any(
                        inside_hit(press_point,box) for eid,box in zip(expected,proof['boxes']) if eid!=hovered)):
                    rejected='dark gift hit is not unique in the visible row; no button down sent'
                else:
                    if attempt:print('Press: choice row confirmed after hover settle retry %d.'%(attempt+1),flush=True)
                    return
            if attempt+1<self.recheck_attempts:self.sleep(self.recheck_settle)
        if rejected:
            self.save_choice_wait(snapshot,rejected,image)
            raise Blocked(rejected)
        if (admitted.get('kind') == 8 or dark_gift or admitted.get('dim_entity') is not None
                or snapshot['visual'].get('early_choice_hit') is not None):
            self.save_choice_wait(snapshot,'selected choice no longer has a visible hit',image)
            raise Blocked('selected choice no longer has a visible hit; no button down sent')
        # Bounded continuity fallback. The row identity is pinned by the server
        # choice and the exact semantic stamp was re-checked around this capture,
        # so only the rail-support bar is relaxed to tolerate hover shading,
        # card lift or a partial frame glitch. A different panel still fails the
        # four calibrated slots and the candidate identity comparison.
        image,window=self._recheck_capture(snapshot,'choice window changed during hover')
        relaxed=inspect(image,self.profile,snapshot['client'],hovered_entity=hovered,
                        min_support=self.recheck_min_support)
        self.last_choice_probe=relaxed
        if relaxed['visible'] and relaxed['entities']==expected:
            if press_point is not None and not inside_hit(press_point,relaxed['boxes'][expected.index(hovered)]):
                raise Blocked('selected choice moved away from the admitted hit; no button down sent')
            if self.highlight_moved(snapshot,image,relaxed):
                raise Blocked('another slot was highlighted after admission; no button down sent')
            print('Press: choice row confirmed by relaxed frame continuity (support %s).'
                  %([[round(x,2) for x in pair] for pair in relaxed.get('rails',[])]),flush=True)
            return
        # Last resort: the panel can dim its non-hovered cards or lift the
        # hovered one, which defeats every absolute colour threshold while the
        # very same art is still displayed at the calibrated slots. Compare with
        # the admitted frame's patches; a different card/panel cannot correlate.
        if self.previous and self.admitted and self.previous[0]==layout_key(snapshot):
            admitted=self.previous[1];points,_=self.geometry.locations(snapshot)
            scores=[]
            for index,row in enumerate(snapshot['client'].get('choices',[])):
                point=points.get('entity:'+str(row['entity_id']))
                if point is None:scores.append(1.);continue
                x,y=point;box=crop_box([x-.05,y-.10,.10,.20],image.size)
                scores.append(round(patch_correlation(admitted.crop(box),image.crop(box)),2))
            chosen=next((i for i,row in enumerate(snapshot['client'].get('choices',[]))
                         if row['entity_id']==hovered),None)
            if (chosen is not None and scores
                    and all(score>=.5 for i,score in enumerate(scores) if i!=chosen)
                    and scores[chosen]>=.4):
                if self.highlight_moved(snapshot,image):
                    raise Blocked('another slot was highlighted after admission; no button down sent')
                print('Press: choice row confirmed by admitted-frame continuity (correlation %s).'%scores,flush=True)
                return
        self.save_choice_wait(snapshot,'choice row disappeared during hover; no button down sent',image)
        raise Blocked('choice row disappeared during hover; no button down sent')
    def save_choice_wait(self,snapshot,reason,image,*,branch=None):
        """Keep a recent failed panel, rather than only its entrance animation."""
        if self.out is None or image is None:return
        request=(snapshot['client'].get('interaction') or {}).get('request_id')
        if branch:request=branch.binding.source
        key=(snapshot['game_id'],request,bool(branch))
        if self.choice_wait_key==key and self.clock()-self.last_choice_wait_saved<2:return
        from pathlib import Path
        from .runtime import save
        folder=Path(self.out);folder.mkdir(parents=True,exist_ok=True)
        metadata=dict(reason=reason,game_id=snapshot['game_id'],
            turn=snapshot['client'].get('turn'),client={k:v for k,v in snapshot['client'].items()
                if k!='resolutions'},choice_probe=self.last_choice_probe)
        name=f'choice-wait-{request}' if isinstance(request,int) else 'choice-wait-last'
        if branch:
            name=f'branch-wait-{request}'
            metadata.update(choice_probe=None,branches=branch.binding.branches)
        frame=folder/(name+'.jpg')
        if self.frame_writer is not None:
            self.frame_writer(frame,image,metadata,quality=85)
        else:
            image.convert('RGB').save(frame,quality=85)
            save(frame.with_suffix('.json'),metadata)
        self.last_choice_wait_saved=self.clock()
        self.choice_wait_key=key
    def check_branch_occlusion(self,image,snapshot,pending,binding):
        if not binding or binding.kind!='target' or not pending or not pending[0].binding.branches:return
        d=pending[0];key=(d.game_id,d.binding.source,d.stamp)
        if self.branch_occlusion and self.branch_occlusion[0]==key:
            point=self.geometry.locations(snapshot)[0]['entity:'+str(binding.target)]
            if any(guard.blocks(image,point) for guard in self.branch_occlusion[1]):
                raise Blocked('target is covered by the previous branch card; input paused')
    def recheck_interaction(self,snapshot,pending):
        """与旧执行器相同：悬停后还需确认当前分支/目标未被遮挡。"""
        anchored=snapshot['visual'].get('anchored_board_pose')
        if anchored is not None:
            from .target_ui import matching_centers
            image,_=self._recheck_capture(snapshot,'board window changed before press')
            current=self.board_action_pose(image,snapshot,self.admitted_binding)
            if not current or current[0]!=anchored[0] or not matching_centers(anchored[1:],current[1:],image.width):
                raise Blocked('model-selected board position changed before press')
        if self.admitted_binding and self.admitted_binding.kind=='freeze' and self.profile.get('freeze_glyph'):
            from PIL import Image
            glyph=self.profile['freeze_glyph']
            frame,_=self._recheck_capture(snapshot,'window changed before freezing the shop')
            point=self.geometry.locations(snapshot)[0]['control:freeze']
            x,y=(round(v*s) for v,s in zip(point,frame.size))
            rx,ry=glyph['radius_px']
            grid=tuple(glyph['grid'])
            patch=frame.crop((x-rx,y-ry,x+rx,y+ry)).convert('L').resize(grid)
            template=Image.frombytes('L',grid,bytes.fromhex(glyph['gray_hex']))
            if patch_correlation(template,patch)<glyph['minimum_correlation']:
                raise Blocked('freeze snowflake is not visible at the authorized button; no press sent')
            return
        mode=(snapshot['client'].get('interaction') or {}).get('mode')
        if mode not in ('branch','target'):return
        if mode=='branch':
            binding=self.admitted_binding
            admitted=snapshot['visual'].get('branch_ui') or {}
            from .branch_ui import matches_admitted_row
            frame=self.branch_press_frame
            baseline=frame[1] if frame and frame[0]==layout_key(snapshot) else None
            for attempt in range(self.recheck_attempts):
                image,window=self._recheck_capture(snapshot,'interaction window changed during hover')
                visual=interpret_frame(image,window,self.profile,snapshot['client'],pending)
                proof=visual.get('branch_ui') or {}
                if (proof.get('visible') and binding is not None and binding.source in proof.get('entities',[])
                        and proof['entities']==admitted.get('entities')
                        and proof['selectable'][proof['entities'].index(binding.source)]):
                    index=proof['entities'].index(binding.source)
                    x,y,w,h=proof['boxes'][index]
                    px,py=self.geometry.locations(snapshot)[0]['entity:'+str(binding.source)]
                    if x+w*.15<px<x+w*.85 and y+h*.12<py<y+h*.88:return
                    raise Blocked('branch moved away from the planned hit during hover')
                if (binding is not None and baseline is not None
                        and admitted.get('visible') and binding.source in admitted['entities']
                        and admitted['selectable'][admitted['entities'].index(binding.source)]):
                    point=self.geometry.locations(snapshot)[0]['entity:'+str(binding.source)]
                    if matches_admitted_row(baseline,image,admitted['boxes'],point):
                        print('Press: both admitted branch card faces confirmed after hover.',flush=True)
                        return
                if attempt+1<self.recheck_attempts:self.sleep(self.recheck_settle)
            if self.out is not None and self.clock()-self.last_branch_wait_saved>=2:
                from pathlib import Path
                from .runtime import save
                path=Path(self.out)/'branch-hover-last.jpg'
                metadata=dict(game_id=snapshot['game_id'],turn=snapshot['client'].get('turn'),
                    admitted=admitted,hover=proof,matched_layout=baseline is not None,
                    source=binding.source if binding else None)
                if self.frame_writer:self.frame_writer(path,image,metadata,quality=85)
                else:
                    image.convert('RGB').save(path,quality=85)
                    save(path.with_suffix('.json'),metadata)
                self.last_branch_wait_saved=self.clock()
            raise Blocked('branch row disappeared or disabled during hover; no button down sent')
        image,window=self._recheck_capture(snapshot,'interaction window changed during hover')
        if (pending and pending[0].binding.kind=='activate'
                and (snapshot['client'].get('interaction') or {}).get('authority')=='pinned_server_option'):
            from .target_ui import targeting_arrow
            binding=self.admitted_binding
            hit=snapshot['visual'].get('activation_target_hit')
            point=self.geometry.locations(snapshot)[0].get('entity:'+str(binding.target)) if binding else None
            if hit is None or point is None or tuple(hit)!=tuple(point) or not targeting_arrow(image):
                raise Blocked('activation targeting arrow disappeared before the target press')
        hit=snapshot['visual'].get('target_preview_hit')
        if hit is not None:
            from .target_ui import matching_centers,preview_pose,targeting_arrow
            proof=preview_pose(image,snapshot,self.admitted_binding,self.geometry)
            if (not proof or tuple(hit)!=proof[0] or not targeting_arrow(image)
                    or not matching_centers(snapshot['visual']['target_preview_centers'],proof[1],image.width)):
                raise Blocked('target preview changed before direct click')
        if self.admitted_binding:self.check_branch_occlusion(image,snapshot,pending,self.admitted_binding)
