"""Projection, bounded visual evidence and semantic pre-dispatch validation."""
import time
from collections import defaultdict,deque
from contextlib import contextmanager
from .contracts import Blocked,execution_stamp,state_stamp
from .frame_gate import FrameGate, minion_insertion
from .interactions import branch_snapshot,target_snapshot


PLAYBACK_DEPENDENCIES={
    'buy':('hand','shop'), 'sell':('hand','board'), 'play':('hand','board'),
    'magnetize':('hand','board'), 'refresh':('shop',), 'freeze':('shop',), 'upgrade':('shop',),
}


def direct_layout_zones(snapshot,binding):
    data=snapshot['client']
    if binding.kind=='choose':
        from .choice_ui import plain_discovery
        from .lifecycle import server_single_request
        if data.get('timewarp_menu') or (plain_discovery(data) and server_single_request(data)):
            return ()  # The independently authorized offer has its own measured layout.
    if binding.kind=='target':
        return tuple(zone for zone in ('board','shop','hand') if any(
            c['entity_id']==binding.target for c in data.get(zone,())))
    if binding.kind=='hero_power' and binding.target is not None:
        return tuple(zone for zone in ('board','shop','hand') if any(
            c['entity_id']==binding.target for c in data.get(zone,())))
    if binding.kind=='play':
        if minion_insertion(data,binding):
            return ('hand','board')
        return ('hand',)+tuple(zone for zone in ('board','shop')
                              if any(c['entity_id']==binding.target for c in data[zone]))
    return {'buy':('shop',),'sell':('board',),'activate':('board',),
            'magnetize':('hand','board'),'refresh':(),'freeze':(),'upgrade':(),
            'hero_power':(),'dark_gift':()}.get(binding.kind)


def require_playback_objects(snapshot,binding,*,direct=False):
    proof=snapshot.get('playback_objects')
    if proof is None:return
    if direct and binding:
        zones=direct_layout_zones(snapshot,binding)
    else:
        zones=PLAYBACK_DEPENDENCIES.get(binding.kind) if binding else None
    if (zones is None or (binding.branches and not direct) or (binding.targets and not direct)
            or any(not proof[zone]['ready'] for zone in zones)):
        raise Blocked('waiting for action-local client objects to match the server options')
    if direct or snapshot.get('fast_playback_retry') and binding.kind in ('refresh','play'):
        return
    data=snapshot.get('client', {})
    own_action=snapshot.get('playback_previous_action') or {}
    if binding.kind=='refresh':
        if own_action.get('kind')=='refresh' and own_action.get('source')==binding.source:
            # The new shop can match while its refresh control is still unable
            # to submit another click. Witnessed during the actual T10 reroll.
            raise Blocked('waiting for the previous refresh playback to release the control')
    if binding.kind in ('play','magnetize'):
        source=next((c for c in data.get('hand', ()) if c['entity_id']==binding.source), {})
        if source.get('tags', {}).get('PREMIUM')=='1':
            # In the T10 triple the client described the golden hand object
            # before its drag target could be grabbed. The buy root carried no
            # submission link, so it cannot clear this gate.
            raise Blocked('waiting for golden hand card playback before dragging')


class Measurements:
    def __init__(self):
        self.values=defaultdict(lambda:deque(maxlen=256));self.counts=defaultdict(int)
        self.totals=defaultdict(float);self.maxima=defaultdict(float)
    @contextmanager
    def measure(self,name):
        started=time.perf_counter()
        try:yield
        finally:
            ms=(time.perf_counter()-started)*1000
            self.values[name].append(ms);self.counts[name]+=1;self.totals[name]+=ms;self.maxima[name]=max(self.maxima[name],ms)
    def report(self):
        import numpy as np
        return {k:dict(count=self.counts[k],retained=len(v),p50_ms=float(np.median(v)),p90_ms=float(np.quantile(v,.9)),
                       mean_ms=self.totals[k]/self.counts[k],total_ms=self.totals[k],max_ms=self.maxima[k])
                for k,v in self.values.items() if v}


def bind_unknown_cards(view,policy,approximation):
    if isinstance(view,dict):
        for key,value in view.items():
            if key in ('card_id','hero','power0','power1','deity','pending_source') and isinstance(value,str):
                if value not in policy.vocabulary:
                    policy.vocabulary[value]=0
                if policy.vocabulary[value]==0:approximation['fields']['oov.'+value]=dict(value=0,reason='unknown observation identity mapped to padding; actual entity retained')
            elif isinstance(value,(dict,list)):bind_unknown_cards(value,policy,approximation)
    elif isinstance(view,list):
        for value in view:
            if isinstance(value,str):bind_unknown_cards(dict(card_id=value),policy,approximation)
            else:bind_unknown_cards(value,policy,approximation)


class LivePipeline:
    FIRST_RECRUIT_PRESS_GRACE = .85
    FIRST_RECRUIT_BUTTON_GRACE = 1.00
    FIRST_ACTIVATION_GRACE = 1.65
    OPENING_SHOP_GRACE = .35
    BOARD_ACTIVATION_GRACE = .80
    HAND_SPREAD_GRACE = .75
    OUTER_HAND_GRACE = 1.15
    TRIPLE_HAND_GRACE = 1.15
    AFTER_REFRESH_GRACE = {'refresh': .66, 'buy': .72}
    NEW_HAND_VISUAL_WINDOW = 1.25

    def __init__(self,reader,projector,backend,profile,policy,pending,out,*,gate=None,archive_run_root=None):
        self.reader=reader;self.projector=projector;self.backend=backend;self.profile=profile
        self.policy=policy;self.pending=pending;self.out=out;self.gate=gate or FrameGate(backend,profile,out=out/'visual-evidence')
        if gate is None and getattr(getattr(backend,'timing',None),'name',None)=='rapid-v1':
            self.gate.recheck_settle=.065
            self.gate.recheck_attempts=4
        self.direct_dispatch=getattr(policy,"direct_dispatch",False)
        self.last_pressed_layout=None
        self.unsettled_rows={}
        self.opening_shop_wait=None
        self.recruit_key=None
        self.first_press_at=None
        self.first_press_due=False
        self.refresh_settle=None
        self.hand_entities=set()
        self.board_layout=None
        self.board_changed_at=None
        self.new_hand_since={}
        self.metrics=Measurements();self.saved_key=None
        self.admission=None
        self.choice_hover_failure=None
        self.choice_retry_at=0.
        self.projected_data=None
        self.projected_lobby=None
        self.projected_public=None
        self.diagnostics_at=0.
        self.lobby_ocr=None
        self.next_banner_read = 0.0
        self.hero_banner = None
        self.tooltip_turn = None
        self.tooltip_attempts = 0
        self.hero_ocr = None
        self.hero_ocr_ready = None
        self.overdue_evidence=deque(maxlen=2);self.overdue_saves=0
        self.archive_run_root=archive_run_root
        self.lobby_lookup_game=None
        self.live_lobby=None

    def recover_archived_lobby(self,data):
        game=data.get('game_id')
        lookup=(game,data.get('network_match'),data.get('local_player_id'))
        if (self.archive_run_root is None or data.get('phase')!='recruit' or not game
                or self.lobby_lookup_game==lookup or self.projector.lobby_game==game):
            return
        self.lobby_lookup_game=lookup
        from .runtime import load,save
        from .vision import races_from_hero_banner,races_from_recruit_tooltip
        for path in sorted(self.archive_run_root.glob('20*/match-*/lobby-observation.json'),reverse=True)[:16]:
            if path.parent==self.out:
                continue
            try:
                receipt=load(path)
            except (ValueError,OSError):
                continue
            if not isinstance(receipt.get('rows'),list):
                continue
            if receipt.get('game_id')!=game:
                match=data.get('network_match')
                seat=data.get('local_player_id')
                if not match or seat is None:
                    continue
                identity=receipt
                if not identity.get('network_match'):
                    try:identity=load(path.with_name('status.json')).get('client') or {}
                    except (ValueError,OSError):continue
                    if identity.get('game_id')!=receipt.get('game_id'):continue
                if (identity.get('network_match'),identity.get('local_player_id'))!=(match,seat):continue
            source=receipt.get('source')
            if source=='verified_hero_banner_crop':
                races=races_from_hero_banner(receipt['rows'])
            elif source=='reviewed_recruit_tavern_tooltip':
                races=races_from_recruit_tooltip(receipt['rows'])
            else:
                continue
            if races and set(races)==set(receipt.get('races',())):
                self.projector.observe_lobby(game,races)
                save(self.out/'lobby-observation.json',{**receipt,'game_id':game,'network_match':data.get('network_match'),
                     'local_player_id':data.get('local_player_id'),'restored_from':str(path)})
                return
    def record_overdue(self,data):
        """Passive diagnostics once per uncertain stage, never input admission."""
        from dataclasses import asdict
        from .contracts import digest
        from .runtime import save
        pending=self.pending()
        if not pending:return
        key=digest(asdict(pending[0]))
        if key in self.overdue_evidence:return
        self.overdue_evidence.append(key);self.overdue_saves+=1
        folder=self.out/'overdue';folder.mkdir(parents=True,exist_ok=True);name=str(self.overdue_saves%2)
        evidence=dict(decision=asdict(pending[0]),client=data,diagnostic_only=True,automatic_resend=False,image=None)
        # A rotated slot must never pair a new blocked-capture JSON with an
        # older stage's photo. The files belong to this new run only.
        from .contracts import remove_file
        try:remove_file(folder/(name+'.jpg'))
        except OSError as exc:evidence['stale_image_cleanup_error']=str(exc)
        try:
            frame,window=self.backend.capture();frame.convert('RGB').save(folder/(name+'.jpg'),quality=90)
            evidence['window_token']=window.token()
            evidence['image']=str(folder/(name+'.jpg'))
        except (Blocked,OSError) as exc:evidence['capture_blocked']=str(exc)
        save(folder/(name+'.json'),evidence)
    def project(self,data):
        if self.reader.connection!='connected':raise Blocked('client connection is not confirmed connected')
        match=data.get('network_match')
        seat=data.get('local_player_id')
        if match and seat is not None and data.get('build'):
            identity=(match,seat,data['build'])
            saved=getattr(self,'live_lobby',None)
            if self.projector.lobby_game==data['game_id'] and self.projector.lobby_races:
                self.live_lobby=(identity,self.projector.lobby_races)
            elif data.get('reconnected_setup') and saved and saved[0]==identity:
                self.projector.observe_lobby(data['game_id'],saved[1])
        self.recover_archived_lobby(data)
        lobby=(getattr(self.projector,'lobby_game',None),getattr(self.projector,'lobby_races',None))
        shareable=(getattr(self.reader,'_observation',None) is data
                   and self.reader.live_tail_current())
        if shareable and data is self.projected_data and lobby==self.projected_lobby:
            return self.copy_projection(self.projected_public)
        original=data
        proof=None
        state=self.reader.state
        if ((self.direct_dispatch or getattr(self.policy,'recover_manual_input',False)) and data.get('phase')=='recruit'
                and data.get('client_task_list') is not None and not data.get('options_pending')
                and not data.get('warnings') and not state.block_stack
                and not state.client_objects.combat_pending()
                and (state.options_position or 0)>(data.get('client_submission_position') or 0)):
            proof=state.client_objects.proofs_from_public(data)
            if any(item['ready'] for item in proof.values()):
                data={**data,'client_task_list':None}
            else:proof=None
        with self.metrics.measure('projection'):s=self.projector.build_public(self.reader,data)
        if proof is not None:
            s['playback_objects']=proof
            s['playback_task_list']=original['client_task_list']
            s['fast_playback_retry']=getattr(self.policy,'fast_playback_retry',False)
            latest=original.get('client_submission_position')
            own_action=next((r for r in reversed(original.get('resolutions', ()))
                             if latest and (r.get('submission') or {}).get('log_position')==latest), None)
            if own_action:
                s['playback_previous_action']={k:own_action.get(k) for k in ('kind','source')}
        if getattr(self.policy, 'peer_round', False):
            s['action_profile'] = getattr(self.policy,'action_profile','peer-r1')
        enrich=getattr(self.policy,'enrich_snapshot',None)
        if enrich is not None:
            s['action_profile']=self.policy.action_profile
            enrich(s,self.reader,data)
        if shareable:
            self.projected_data=original
            self.projected_lobby=(getattr(self.projector,'lobby_game',None),getattr(self.projector,'lobby_races',None))
            self.projected_public=s
            return self.copy_projection(s)
        return s
    @staticmethod
    def copy_projection(snapshot):
        # The log snapshot and its model view are read-only. The transaction
        # stages add visual evidence and may annotate vocabulary misses.
        approximation=snapshot['approximation']
        return {**snapshot,'approximation':{**approximation,'fields':dict(approximation['fields'])}}
    def finish(self,s,visual,*,pinned=None,use_current=True):
        pending=self.pending() if use_current else pinned
        s=branch_snapshot(s,pending,visual)
        s=target_snapshot(s,pending,visual,allow_public_hero=True)
        # Unknown identities are rejected by the release encoder before dispatch.
        s['visual']=visual
        return s
    def recover_lobby(self, data, visual):
        from .vision import OCR, crop_box, races_from_recruit_tooltip
        tooltip = self.profile.get('lobby_tooltip')
        deferred = getattr(self.policy, 'fast_hero_banner', False)
        turn_key = data.get('game_id'), data.get('turn')
        if (not tooltip or not getattr(self.backend, 'enabled', False) or self.pending()
                or not (deferred or getattr(self.policy, 'peer_round', False)) or self.projector.lobby_races
                or self.profile.get('review_state') != 'reviewed' or data.get('phase') != 'recruit'
                or visual.get('phase') != 'recruit' or data.get('interaction') or data.get('choices')
                or deferred and (self.tooltip_turn == turn_key or self.tooltip_attempts >= 2
                                 or data.get('client_task_list') is not None)
                or time.monotonic() < self.next_banner_read):
            return None
        self.tooltip_turn = turn_key
        self.tooltip_attempts += 1
        self.next_banner_read = time.monotonic() + 2.0
        self.lobby_ocr = self.lobby_ocr or OCR(max_width=1280)
        snapshot = {'visual': visual}
        self.backend.execute([('move_pointer', tooltip['hover'])], snapshot)
        try:
            time.sleep(.35)
            image, window = self.backend.capture()
            if window.token() != visual['window_token']:
                raise Blocked('window changed while reading the Tavern tooltip')
            crop = image.crop(crop_box(tooltip['crop'], image.size))
            rows = self.lobby_ocr.locate(crop)
            races = races_from_recruit_tooltip(rows)
        finally:
            self.backend.execute([('move_pointer', (.96, .91))], snapshot)
            self.gate.previous = None
            self.gate.admitted = None
        current = self.reader.poll()
        if (not self.reader.caught_up or self.reader.connection != 'connected'
                or any(data.get(k) != current.get(k) for k in ('game_id', 'turn', 'phase'))
                or current.get('interaction') or current.get('choices')):
            raise Blocked('recruit context changed while reading the Tavern tooltip')
        import hashlib
        from .runtime import save
        if not races:
            if not deferred:
                raise Blocked('waiting for a readable available-type Tavern tooltip')
            save(self.out/'lobby-tooltip-unresolved.json', dict(game_id=current['game_id'],
                 turn=current['turn'], rows=rows, frame_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
            return current
        self.projector.observe_lobby(current['game_id'], races)
        evidence = dict(game_id=current['game_id'],network_match=current.get('network_match'),local_player_id=current.get('local_player_id'),
                        turn=current['turn'], revision=current['revision'], races=races,
                        source='reviewed_recruit_tavern_tooltip', rows=rows,
                        frame_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        save(self.out/'lobby-observation.json', evidence)
        if self.gate.frame_writer:
            self.gate.frame_writer(self.out/'lobby-tooltip.jpg', image, evidence, quality=90)
        return current
    def read_hero_banner(self,data,visual,image):
        """Recognize the banner off the input path, independently of popup OCR."""
        from hashlib import sha256
        from threading import Thread
        from .vision import OCR, crop_box, races_from_hero_banner
        from .runtime import save
        game=data['game_id']
        if self.hero_banner and self.hero_banner['game']!=game:self.hero_banner=None
        previous_attempt = self.hero_banner
        can_retry = (previous_attempt and previous_attempt['done'] and not previous_attempt.get('races')
                     and time.monotonic() >= previous_attempt.get('retry_at',0))
        row=visual.get('hero_ui') or {}
        banner_visible=row.get('visible') or row.get('banner_rendered')
        if ((self.hero_banner is None or can_retry) and visual.get('phase')=='hero'
                and banner_visible and image is not None):
            attempt = previous_attempt['attempt'] + 1 if can_retry else 1
            box=crop_box((.25,.055,.50,.235) if attempt % 2 == 0 else (.31,.075,.38,.16),image.size)
            x0,y0,x1,y1=box
            crop=image.crop(box)
            started = previous_attempt['started'] if previous_attempt else time.monotonic()
            job=dict(game=game,started=started,done=False,attempt=attempt)
            self.hero_banner=job
            def read():
                try:
                    with self.metrics.measure('hero_banner_ocr'):
                        if self.hero_ocr is None:
                            self.hero_ocr = self.hero_ocr_ready.get() if self.hero_ocr_ready else OCR()
                        rows=self.hero_ocr.locate(crop)
                        rows=[{**row,'point':[(x0+row['point'][0]*(x1-x0))/image.width,
                                             (y0+row['point'][1]*(y1-y0))/image.height]} for row in rows]
                        job['races']=races_from_hero_banner(rows)
                        job['candidate']=races_from_hero_banner(rows, minimum=.80)
                        if (not job['races'] and job['candidate'] and previous_attempt
                                and previous_attempt.get('candidate') == job['candidate']):
                            job['races']=job['candidate']
                        job['rows']=rows
                        job['sha256']=sha256(crop.tobytes()).hexdigest()
                except Exception as exc:
                    job['error']=str(exc)
                finally:
                    job['retry_at']=time.monotonic()+.20
                    job['done']=True
            Thread(target=read,daemon=True,name='v24-hero-banner').start()
        job=self.hero_banner
        if not job:return False
        if not job['done'] and visual.get('phase')=='hero' and time.monotonic()-job['started']<1.25:
            raise Blocked('reading lobby tribes while hero layout settles')
        if job.get('races') and not self.projector.lobby_races:
            self.projector.observe_lobby(game,job['races'])
            save(self.out/'lobby-observation.json',dict(game_id=game,revision=data['revision'],
                 network_match=data.get('network_match'),local_player_id=data.get('local_player_id'),
                 races=job['races'],source='verified_hero_banner_crop',crop_sha256=job['sha256'], rows=job['rows']))
            return True
        if job['done'] and job['attempt'] >= 2 and not job.get('recorded') and not job.get('races'):
            save(self.out/'hero-banner-unresolved.json',dict(game_id=game,revision=data['revision'],
                 rows=job.get('rows',()), error=job.get('error'),crop_sha256=job.get('sha256')))
            job['recorded']=True
        return False

    def prepare(self,data):
        observed_at = time.monotonic()
        self.observe_recruit(data,observed_at)
        s=self.project(data)
        with self.metrics.measure('visual_evidence'):
            try:
                if self.direct_dispatch and self.projector.lobby_races:
                    prepared=self.gate.direct_candidate(s,self.pending())
                else:
                    prepared=None
                visual,image=prepared if prepared is not None else self.gate.observe(s,self.pending())
            except Blocked as exc:
                if (getattr(self.policy,'fast_hero_banner',False) and s['view']['pending']==1
                        and str(exc).startswith('waiting for visible hero row')):
                    # The title can already be readable while the four target
                    # regions are still settling. This frame grants no input.
                    self.read_hero_banner(data,{'phase':'hero','hero_ui':self.gate.last_hero_probe},self.gate.last_frame)
                raise
        if getattr(self.policy,'fast_hero_banner',False):
            if self.read_hero_banner(data,visual,image):s=self.project(data)
        elif (visual.get('phase') == 'hero' and not self.projector.lobby_races
                and image is not None and time.monotonic() >= self.next_banner_read):
            from .vision import OCR, races_from_text, races_from_hero_banner, crop_box
            from .runtime import save
            self.next_banner_read = time.monotonic() + 1.0
            races = None
            if visual.get('available_races_shown') and self.profile.get('available_races_roi'):
                self.lobby_ocr = self.lobby_ocr or OCR()
                crop = image.crop(crop_box(self.profile['available_races_roi'], image.size))
                races = races_from_text(self.lobby_ocr.read(crop))
                source = 'reviewed_available_races_roi'
            elif image.size == (2560, 1600) and self.profile.get('review_state') == 'reviewed':
                self.lobby_ocr = self.lobby_ocr or OCR(max_width=1280)
                races = races_from_hero_banner(self.lobby_ocr.locate(image))
                source = 'hero_selection_title_and_five_type_subtitle'
            if races:
                import hashlib
                self.projector.observe_lobby(data['game_id'], races)
                save(self.out/'lobby-observation.json', dict(game_id=data['game_id'], revision=data['revision'],
                     races=races, source=source, frame_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
                s = self.project(data)
        recovered = self.recover_lobby(data, visual)
        if recovered is not None:
            return self.prepare(recovered)
        s=self.finish(s,visual);key=state_stamp(s)
        s['observed_monotonic']=observed_at
        if key!=self.saved_key and observed_at>=self.diagnostics_at:
            from .runtime import save
            save(self.out/'approximation.json',s['approximation'])
            save(self.out/'coverage.json',dict(game_id=s['game_id'],revision=s['revision'],unknown=s['view'].get('unknown',[])))
            self.saved_key=key
            self.diagnostics_at=observed_at+.25
        return s,image
    def observe_recruit(self,data,now):
        if not self.direct_dispatch or data.get('phase')!='recruit':
            return
        key=(data['game_id'],data['turn'])
        same_game=self.recruit_key is not None and self.recruit_key[0]==key[0]
        if self.recruit_key!=key:
            self.first_press_at=None
            self.first_press_due=same_game or key[1]==1 or bool(data.get('reconnected_setup'))
            self.recruit_key=key
        layout=tuple(c['entity_id'] for c in data.get('board',()))
        if self.board_layout!=layout or not same_game:
            self.board_changed_at=now
            self.board_layout=layout
        hand={c['entity_id'] for c in data['hand']}
        self.new_hand_since={eid:since for eid,since in self.new_hand_since.items()
                             if same_game and eid in hand and now-since<self.NEW_HAND_VISUAL_WINDOW}
        if same_game:
            self.new_hand_since.update((eid,now) for eid in hand-self.hand_entities)
        self.hand_entities=hand

    def note_refresh_receipt(self,snapshot):
        if self.direct_dispatch:
            self.refresh_settle=((snapshot['game_id'],snapshot['client']['turn']),time.monotonic())

    def check_recruit_timing(self,snapshot,binding):
        client=snapshot['client']
        if snapshot['view']['pending'] or client['phase']!='recruit':
            return
        key=(snapshot['game_id'],client['turn'])
        now=time.monotonic()
        if self.first_press_due and self.recruit_key==key:
            grace=(self.FIRST_ACTIVATION_GRACE if binding.kind=='activate' else
                   self.FIRST_RECRUIT_BUTTON_GRACE if binding.kind in ('refresh','upgrade')
                   else self.FIRST_RECRUIT_PRESS_GRACE)
            if self.first_press_at is None:
                self.first_press_at=now
            if now-self.first_press_at<grace:
                raise Blocked('waiting briefly for the first recruit action')
            self.first_press_due=False
        # A merge can remove a left slot and deal the golden card and a
        # reward together. Even the NEW, penultimate slot may still show
        # its neighbour. A textured grip alone cannot tell them apart.
        hand=client.get('hand',())
        if (binding.kind in ('play','magnetize') and 2<=len(hand)<7
                and binding.source in self.hand_entities and self.new_hand_since):
            # Reward and minion can arrive in separate log updates.
            merging=any(card['entity_id'] in self.new_hand_since and (
                (card.get('tags') or {}).get('PREMIUM') in ('1',1)
                or (card.get('card_id') or '').startswith('TB_BaconShop_Triples_')
                or (card.get('card_id') or '').endswith('_G')) for card in hand)
            if merging and now-max(self.new_hand_since.values())<self.TRIPLE_HAND_GRACE:
                raise Blocked('waiting briefly for the golden hand layout to settle')
        # On a new deal the log already uses the wider fan. An older card
        # can still be over its left neighbour until the animation settles.
        if (binding.kind in ('play','magnetize') and 4<=len(client.get('hand',()))<7
                and binding.source in self.hand_entities and self.new_hand_since):
            age=now-max(self.new_hand_since.values())
            if binding.source not in self.new_hand_since and age<self.HAND_SPREAD_GRACE:
                raise Blocked('waiting briefly for existing hand cards to spread')
            # A newly bought spell in the outside slot can hit the old last
            # card even when the artwork presence probe already succeeds.
            if (len(client['hand'])>=5 and binding.source==client['hand'][-1]['entity_id']
                    and binding.source in self.new_hand_since and age<self.OUTER_HAND_GRACE):
                raise Blocked('waiting briefly for the outer hand card to land')
        if (binding.kind=='activate' and self.board_changed_at is not None
                and binding.source in self.board_layout and now-self.board_changed_at<self.BOARD_ACTIVATION_GRACE):
            raise Blocked('waiting briefly for the activated minion to settle on board')
        if self.refresh_settle and self.refresh_settle[0]==key:
            if now-self.refresh_settle[1]<self.AFTER_REFRESH_GRACE.get(binding.kind,0):
                raise Blocked('waiting briefly for the refreshed tavern')

    def check_action(self,old,binding=None):
        if (self.direct_dispatch and binding and binding.kind=='target'
                and self.gate.supports_direct(old,self.pending(),binding)):
            visual=self.gate.direct_admit(old,self.pending(),binding)
            return {**old,'visual':visual}
        with self.metrics.measure('pre_dispatch'):
            data=self.reader.poll();new=self.project(data)
            # Synthetic branch/target stages come from the same pinned protocol
            # context. Compare before expensive capture and again afterwards.
            new=self.finish(new,old['visual'])
            # A live public opponent summary can tick while a choice panel is
            # open. It changes the model input but not the identity of the
            # gesture already chosen. Require exact executable identity here;
            # the full model state is still pinned to the decision record.
            old_execution=execution_stamp(old);new_execution=execution_stamp(new)
            if new_execution!=old_execution:raise Blocked('decision input or executable authorization changed')
            if self.direct_dispatch and self.gate.supports_direct(new,self.pending(),binding):
                self.check_direct_authorization(old,new,binding)
                self.check_recruit_timing(new,binding)
                if (binding.kind in ('play','magnetize') and binding.source in self.new_hand_since
                        and time.monotonic()-self.new_hand_since[binding.source]<self.NEW_HAND_VISUAL_WINDOW):
                    new['new_hand_source']=binding.source
                with self.metrics.measure('direct_admission'):
                    visual=self.gate.direct_admit(new,self.pending(),binding)
                if visual['window_token']!=old['visual']['window_token']:
                    raise Blocked('window changed before dispatch')
                self.new_hand_since.pop(new.pop('new_hand_source',None),None)
                visual['admitted_stamp']=old_execution
                new['visual']=visual
                self.admission=(old_execution,self.pending(),visual['observed_at'])
                self.gate.admitted_binding=binding
                self.gate.evidence_at=visual['observed_at']
                if visual.get('discover_direct_hit') and getattr(self.gate,'frame_writer',None):
                    self.gate.save_dispatch(new,binding)
                return new
            require_playback_objects(new,binding)
            if (key:=self.choice_hover_key(old,binding)) is not None and self.choice_hover_failure==(key,2):
                retry_unsent = getattr(self.policy,'recover_manual_input',False) or old.get('action_profile')=='37.2-hsrl'
                if not retry_unsent or time.monotonic()<self.choice_retry_at:
                    raise Blocked('choice hover failed twice; waiting for fresh selection evidence')
                self.choice_hover_failure=None
                self.gate.admitted=None
            with self.metrics.measure('pre_dispatch_capture'):
                visual,_=self.gate.observe(new,self.pending(),binding,revalidate=True)
            # Logs can advance while pixels are captured; verify once more.
            new=self.finish(self.project(self.reader.poll()),visual)
            require_playback_objects(new,binding)
            if execution_stamp(new)!=old_execution:raise Blocked('decision input changed during visual admission')
            if visual['window_token']!=old['visual']['window_token']:raise Blocked('window changed before dispatch')
            self.admission=(execution_stamp(new),self.pending(),visual['observed_at'])
            self.gate.admitted_binding=binding
            if hasattr(self.gate,'save_dispatch'):
                new['visual']['dispatch_evidence']=self.gate.save_dispatch(new,binding)
            # All semantic and visual evidence was just re-confirmed. The press
            # deadline starts here; earlier frame/check time is not charged twice.
            self.gate.evidence_at=self.gate.clock()
            return new
    def __call__(self,old):return self.check_action(old)

    @staticmethod
    def choice_hover_key(snapshot,binding):
        if not binding or binding.kind!='choose':return None
        visual=snapshot['visual']
        return (snapshot['game_id'],snapshot['client'].get('turn'),binding.choice_id,binding.source,
                bool(visual.get('confirm_enabled')))

    def tail_current(self):
        return self.reader.live_tail_current()

    def activation_tail_current(self):
        return self.reader.activation_tail_current()

    @staticmethod
    def pressed_layout(snapshot):
        data=snapshot['client']
        rows={zone:tuple((c['entity_id'],c['position'],c['card_id']) for c in data[zone])
              for zone in ('hand','board','shop')}
        return (snapshot['game_id'],data['turn']),rows

    def check_playback_layout(self,snapshot,binding):
        if not snapshot.get('playback_objects'):
            return
        key,rows=self.pressed_layout(snapshot)
        prior_key,prior_rows=self.last_pressed_layout or (None,{})
        zones=direct_layout_zones(snapshot,binding)
        if binding.kind=='buy' and prior_key==key and 'shop' in prior_rows:
            # A replacement elsewhere can leave the purchased slot untouched.
            # No shortening for a shift, a new source, a different card or a
            # row observed in motion. The client roster must match in full.
            before,after=prior_rows['shop'],rows['shop']
            shop=snapshot['playback_objects'].get('shop',{})
            if (shop.get('ready') and shop.get('observed') and shop['observed']==shop.get('expected')
                    and len(before)==len(after) and 'shop' not in self.unsettled_rows
                    and any(a==b and b[0]==binding.source for a,b in zip(before,after))):
                return
        if zones and (prior_key!=key or any(rows[z]!=prior_rows[z] for z in zones)):
            raise Blocked('action slots changed during client playback')

    def check_direct_authorization(self,old,new,binding):
        data=new['client']
        if new.get('playback_task_list') is None:
            self.unsettled_rows.clear()
        else:
            # Roster convergence can precede the end of the shift animation.
            # Remember only a moving row on which this particular gesture lands.
            for zone in direct_layout_zones(new,binding) or ():
                key=(new['game_id'],data['turn'],tuple(c['entity_id'] for c in data[zone]))
                for snapshot in (old,new):
                    proof=(snapshot.get('playback_objects') or {}).get(zone,{})
                    if proof.get('ready') is False and (zone=='shop' or
                            (proof.get('observed') and proof.get('expected') and proof['observed']!=proof['expected'])):
                        self.unsettled_rows[zone]=key
                if self.unsettled_rows.get(zone)==key:
                    if binding.kind=='buy':
                        if zone=='shop' and data['turn']==1:
                            self.opening_shop_wait=(key,time.monotonic())
                        raise Blocked('waiting for tavern playback to finish before buying')
                    raise Blocked('waiting for moving '+zone+' slots to settle')
        # The opening deal can still be moving just after playback clears.
        # Measure from the last blocked frame, never from each retry.
        if binding.kind=='buy' and data.get('turn')==1 and self.opening_shop_wait:
            key,since=self.opening_shop_wait
            prior=(self.last_pressed_layout or (None,))[0]
            row=(new['game_id'],1,tuple(c['entity_id'] for c in data['shop']))
            if key==row and prior!=row[:2] and time.monotonic()-since<self.OPENING_SHOP_GRACE:
                raise Blocked('waiting briefly for the opening shop to settle')
            self.opening_shop_wait=None
        submission=data.get('client_submission_position')
        if submission!=old['client'].get('client_submission_position'):
            raise Blocked('a client submission arrived before the next press')
        if binding.kind=='choose':
            from .lifecycle import server_single_request
            offer=server_single_request(data)
            if (not offer or offer!=server_single_request(old['client']) or offer[1]!=binding.choice_id
                    or binding.source not in {eid for eid,_ in offer[3]}):
                raise Blocked('choice is not in the current server request')
            request=str(binding.choice_id)
            if request in data.get('choice_sends',{}) or request in data.get('market_debits',{}):
                raise Blocked('this choice request already has a client submission')
        elif not data.get('interaction') and submission is not None and submission>=self.reader.state.options_position:
            raise Blocked('waiting for authorization after the latest client submission')
        require_playback_objects(new,binding,direct=True)
        self.check_playback_layout(new,binding)

    def pre_press(self,old):
        if old['visual'].get('model_target_click'):
            arrow_at=old['visual'].get('activation_arrow_at')
            if arrow_at is not None:
                if not self.activation_tail_current():
                    raise Blocked('activation log changed before target press')
                # Persisting the pending target can outlive the admitted frame.
                # Recheck only the arrow in the same window, never reuse stale
                # evidence or move the pointer during the final check.
                if self.gate.clock()-arrow_at>self.gate.max_age:
                    from .target_ui import targeting_arrow
                    started=self.gate.clock()
                    image,window=self.gate.backend.capture(park_pointer=False)
                    self.gate.captures+=1
                    if (window.token()!=old['visual']['window_token']
                            or list(image.size)!=self.gate.profile['client_size']
                            or window.dpi!=self.gate.profile['dpi'] or not targeting_arrow(image)):
                        raise Blocked('activation arrow missing or window changed before target press')
                    if not self.activation_tail_current():
                        raise Blocked('activation log changed during arrow recheck before target press')
                    if self.gate.clock()-started>self.gate.max_age:
                        raise Blocked('activation arrow recheck expired before target press')
            # Windows checks the foreground window, user input and stop key.
            # The client receipt determines whether the selected target took.
            return
        direct=old['visual'].get('direct_dispatch',False)
        old_stamp=old['visual'].get('admitted_stamp') if direct else execution_stamp(old)
        if not self.admission or self.admission[0]!=old_stamp:raise Blocked('no matching visual admission for mouse down')
        with self.metrics.measure('pre_press_semantic_check'):
            new=self.finish(self.project(self.reader.poll()),old['visual'],pinned=self.admission[1],use_current=False)
            if execution_stamp(new)!=old_stamp:
                raise Blocked('state changed before mouse down')
            if direct:
                self.check_direct_authorization(old,new,self.gate.admitted_binding)
                if not self.tail_current():
                    raise Blocked('Power log advanced or was incomplete before press')
                if self.gate.clock()-self.admission[2]>self.gate.max_age:
                    raise Blocked('direct action evidence expired')
                self.last_pressed_layout=self.pressed_layout(new)
                return
            require_playback_objects(new,self.gate.admitted_binding)
            if old['visual'].get('hero_choice_hit') is not None:
                request=str(self.gate.admitted_binding.choice_id)
                if request in new['client'].get('choice_sends',{}):
                    raise Blocked('this hero choice already has a client submission')
                if self.gate.clock()-self.admission[2]>self.gate.max_age:
                    raise Blocked('hero screen expired before press')
                return
        # Each recheck captures a fresh frame and validates the same admitted
        # decision, so the final budget is measured from that fresh evidence.
        choice_key=self.choice_hover_key(old,self.gate.admitted_binding)
        try:
            self.gate.recheck_choice(old)
        except Blocked:
            if choice_key is not None:
                prior,count=self.choice_hover_failure or (None,0)
                self.choice_hover_failure=(choice_key,min(2,count+1) if prior==choice_key else 1)
                if self.choice_hover_failure[1]==2:self.choice_retry_at=time.monotonic()+.4
            raise
        if choice_key is not None:self.choice_hover_failure=None
        self.gate.recheck_interaction(old,self.admission[1])
        if (choice_key is not None or (old['client'].get('interaction') or {}).get('mode') in ('branch','target')
                or old['visual'].get('anchored_board_pose') is not None):
            latest=self.finish(self.project(self.reader.poll()),old['visual'],pinned=self.admission[1],use_current=False)
            require_playback_objects(latest,self.gate.admitted_binding)
            if execution_stamp(latest)!=self.admission[0]:
                raise Blocked('interaction authorization changed before press; no button down sent')
        if self.gate.evidence_at is None or self.gate.clock()-self.gate.evidence_at>self.gate.max_age:
            raise Blocked('visual admission expired during pre-press checks')
