"""Explicit operator-started activation and bounded matchmaking recovery.

Import is inert. Tests inject windows/OCR/logs and never acquire the real client.
"""
import hashlib
import json
from pathlib import Path
import time
import re
from .contracts import Blocked,InputNotSent,FocusUnavailable,OperatorInputActive
from .lobby import LobbyFlow
from .runtime import load,save


def no_protocol_bytes(power):
    """255790 在客户端启动时就会创建 Power.log；0 字节文件没有任何协议历史。"""
    if not power.exists():return True
    return power.stat().st_size==0


def recent_matchmaking(current,now=None):
    """An active same-session queue update can veto a lobby click, never authorize one."""
    from .logs import line_time
    signature=current.get('signature') or ()
    if not signature or not isinstance(signature[0],(str,Path)):return False
    power=Path(signature[0])
    if power.name!='Power.log':return False
    path=power.with_name('GameNetLogger.log')
    now=time.time() if now is None else now
    try:
        modified=path.stat().st_mtime
        if not -1<=now-modified<=45:return False
        with path.open('rb') as stream:
            size=stream.seek(0,2)
            stream.seek(max(0,size-8192))
            lines=stream.read(8192).split(b'\n')
    except OSError:return False
    for raw in reversed(lines[:-1]):  # A writer may still be appending the final line.
        if b'GameMgr.ChangeFindGameState()' not in raw:continue
        line=raw.decode('utf8',errors='replace')
        status=re.search(r'\bstate: ([A-Z_]+)',line)
        at=line_time(line,modified)
        return bool(status and status[1] in ('CLIENT_STARTED','BNET_QUEUE_DELAYED','BNET_QUEUE_UPDATED',
                                            'SERVER_GAME_CONNECTING','SERVER_GAME_STARTED')
                    and at is not None and -1<=now-at<=45)
    return False


def prior_session_input(root,game_dir,current):
    """Identify an older client's input at a verified idle Battlegrounds lobby."""
    path=Path(root)/'artifacts/runs/live-state/inflight.json'
    if not path.exists() or current['active'] or current['rebuilding']:return None
    raw=path.read_bytes();record=json.loads(raw.decode('utf8'));gid=record['decision']['game_id']
    match=re.match(r'^(Hearthstone_[0-9_]+):game@',gid)
    if not match or any(row['decision']['game_id']!=gid for row in record.get('parents',[])):return None
    session=Path(current['signature'][0]).parent;power=session/'Power.log'
    sessions=[p for p in (Path(game_dir)/'Logs').glob('Hearthstone_*') if p.is_dir()]
    if (not sessions or session!=max(sessions,key=lambda p:p.name) or session.name<=match[1]
            or str(power)!=current['signature'][0]):return None
    status=current.get('power_status')
    if status=='awaiting_first_game' and no_protocol_bytes(power):
        evidence='absent' if not power.exists() else 'empty'
    else:
        closed=current.get('closed_game') or {}
        if status=='spectator_mode_ended':
            evidence='spectator_mode_ended'
        elif status=='present' and current.get('completed') and closed.get('game_id','').startswith(session.name+':game@'):
            evidence='completed_game'
        else:return None
        stat=power.stat()
        if current.get('idle_power_version')!=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns):return None
    loading=session/'LoadingScreen.log'
    if not loading.is_file():return None
    scenes=re.findall(r'LoadingScreen.OnSceneLoaded\(\) - prevMode=\w+ currMode=(\w+)',loading.read_text(encoding='utf-8-sig'))
    if not scenes or scenes[-1]!='BACON':return None
    return dict(sha256=hashlib.sha256(raw).hexdigest(),old_game_id=gid,old_session=match[1],new_session=session.name,
        new_power=evidence)


def retire_prior_session_input(root,game_dir,current,expected,out):
    proof=prior_session_input(root,game_dir,current)
    if proof!=expected:raise Blocked('prior-session input evidence changed; no matchmaking input sent')
    path=Path(root)/'artifacts/runs/live-state/inflight.json'
    target=path.parent/'retired-session-inputs'/(proof['sha256']+'.json')
    target.parent.mkdir(exist_ok=True)
    if target.exists():raise Blocked('prior-session archive already exists; refusing overwrite')
    # 同磁盘原子改名保留完整根动作、父子栈与阶段标记，不重放或记成功。
    path.rename(target)
    save(Path(out)/'startup/retired-input.json',dict(**proof,archive=str(target),
        outcome='abandoned_prior_client_session_unknown_not_applied',basis='new client session, verified idle power context, logged BACON scene and two fresh lobby frames'))
    return target


def completed_session_input(root,current):
    """Exact same-game termination permits archival, never success attribution."""
    path=Path(root)/'artifacts/runs/live-state/inflight.json';closed=current.get('closed_game')
    if not path.exists() or not closed or not current.get('completed') or current.get('active') or current.get('rebuilding'):return None
    raw=path.read_bytes();record=json.loads(raw.decode('utf8'))
    for row in [record]+record.get('parents',[]):
        if (row['decision']['game_id']!=closed['game_id']
                or row['before']['client'].get('local_player_id')!=closed['local_player_id']):return None
    if closed.get('proof') not in ('WON','LOST','TIED','CONCEDED','4','5','6','8','COMPLETE','3'):return None
    return dict(sha256=hashlib.sha256(raw).hexdigest(),closed_game=dict(closed))


def retire_completed_session_input(root,current,expected,out):
    if completed_session_input(root,current)!=expected:raise Blocked('completed-game input evidence changed; no lobby input sent')
    path=Path(root)/'artifacts/runs/live-state/inflight.json'
    target=path.parent/'retired-completed-inputs'/(expected['sha256']+'.json');target.parent.mkdir(exist_ok=True)
    if target.exists():raise Blocked('completed-game archive already exists; refusing overwrite')
    path.rename(target)
    save(Path(out)/'startup/retired-completed-input.json',dict(**expected,archive=str(target),
         outcome='unresolved_at_authoritative_game_end_no_retry_not_applied'))
    return target


def prepare_input(root,args,out):
    from .windows import NativeBackend
    # Reject malformed launch settings before doing any foreground activation.
    LobbyFlow(max_restarts=getattr(args,'queue_retries',3))
    timeout=getattr(args,'queue_timeout',240.)
    if not isinstance(timeout,(float,int)) or not 10<=timeout<=1800:raise Blocked('queue timeout must be 10..1800 seconds')
    profile=load(args.profile);exe=Path(args.game_dir)/'Hearthstone.exe'
    if profile.get('review_state')!='reviewed':raise Blocked('autoplay profile has not been reviewed')
    if hashlib.sha256(exe.read_bytes()).hexdigest()!=profile.get('executable_sha256'):
        raise Blocked('Hearthstone executable differs from calibrated build')
    startup=out/'startup';startup.mkdir(parents=True,exist_ok=True);args.queue_prepared=True
    backend=NativeBackend(exe,getattr(args,'stop_file',out/'STOP'),enable_input=True,timing=getattr(args,'timing','balanced'))
    if getattr(args,'operator_control',None):backend.optional_pointer_park=True
    activation=dict(status='blocked',reason='not attempted')
    started=time.monotonic()
    try:
        if not getattr(args,'no_auto_focus',False):
            window=backend.activate()
            activation=dict(status='activated',hwnd=window.hwnd,pid=window.pid,
                process_created=window.created,executable=window.exe,rect=window.rect,dpi=window.dpi,
                activation_seconds=round(time.monotonic()-started,3))
        else:activation=dict(status='operator_requested_manual_focus',activation_seconds=0.)
        save(startup/'activation.json',activation)
    except FocusUnavailable as exc:
        if not getattr(args,'operator_control',None):
            save(startup/'activation.json',dict(activation,status='blocked',reason=str(exc)));raise
        activation=dict(status='awaiting_foreground',reason=str(exc),activation_seconds=0.)
        save(startup/'activation.json',activation)
        args.operator_control.publish('waiting','foreground')
        print('Lobby: waiting for foreground after Windows declined window activation.',flush=True)
    except Blocked as exc:
        save(startup/'activation.json',dict(activation,status='blocked',reason=str(exc)));raise
    args.preloaded_backend=backend
    # The OCR engine (~1.0 s) and torch/checkpoint (~1.5 s) are independent:
    # build the engine in a background thread so both finish while the operator
    # only waits once. A failure surfaces at first use, exactly as before.
    from .vision import AsyncOCR
    if not getattr(args,'prewarmed_ocr',None):
        args.prewarmed_ocr=AsyncOCR(max_width=1280)
    # Torch and the checkpoint load only after the verified window is foreground.
    # The operator sees the switch at once rather than a silent import pause.
    from .policy import configure_threads
    model_started=time.monotonic()
    configure_threads(getattr(args,'inference_threads',None))
    if getattr(args,'preloaded_policy',None) is None:
        loader=getattr(args,'load_desktop_policy',None)
        if loader is None:raise Blocked('select a verified release model before starting')
        args.preloaded_policy=loader()
    if getattr(args.preloaded_policy,'fast_hero_banner',False) and not getattr(args,'hero_ocr_ready',None):
        args.hero_ocr_ready=AsyncOCR(max_width=1280)
    if getattr(args,'action_profile',None):args.preloaded_policy.use_action_profile(args.action_profile)
    timings=dict(activation_seconds=activation.get('activation_seconds'),
                 model_load_seconds=round(time.monotonic()-model_started,3),
                 preparation_seconds=round(time.monotonic()-started,3))
    save(startup/'timings.json',timings)
    return backend,profile


def lobby_ocr_rows(ocr,image):
    """One calibrated lobby pass at half width; full width only if unclassified.

    The measured cost on this machine is 1.55 s at 1280 px versus 1.10 s at
    1024 px for identical lobby rows. An unrecognisable screen (dialog text is
    small) still gets the full-width pass before any conclusion is drawn.
    """
    from .lobby import screen_hint
    previous=getattr(ocr,'max_width',None)
    try:
        try:ocr.max_width=min(previous or 1024,1024)
        except Exception:pass
        rows=ocr.locate(image)
        if screen_hint(rows):return rows
        try:ocr.max_width=1280
        except Exception:return rows
        return ocr.locate(image)
    finally:
        try:
            if previous is None:del ocr.max_width
            else:ocr.max_width=previous
        except Exception:pass


class MatchReconnect:
    """Recover only from the client's confirmed offline dialog in an active match."""

    def __init__(self, backend, reader, profile, ocr=None, *, clock=time.monotonic, match_identity=None):
        self.backend, self.reader, self.profile, self.ocr = backend, reader, profile, ocr
        self.clock = clock
        self.match_identity = match_identity
        self.reset()

    def reset(self):
        self.attempts = 0
        self.next_probe = 0.
        self.uncertain = False

    def eligible(self, data):
        if self.match_identity is not None:
            game, seat, cursor = self.match_identity()
            position = data.get('log_position')
            if (not game or seat is None or not isinstance(cursor, int) or not isinstance(position, int)
                    or (data.get('game_id'), data.get('local_player_id')) != (game, seat) or position < cursor):
                return False
        return (self.reader.connection == 'disconnected' and self.reader.caught_up
                and self.reader.history_complete and data.get('mode') == 'GT_BATTLEGROUNDS'
                and data.get('phase') in ('choice','recruit','combat')
                and data.get('local_player_id') is not None)

    def poll(self, data):
        from .lobby import LobbyAction, reconnect_dialog
        from .vision import OCR
        if not self.eligible(data) or self.uncertain or self.attempts>=3 or self.clock()<self.next_probe:
            return False
        self.next_probe=self.clock()+2.
        image,window=self.backend.capture()
        if list(image.size)!=self.profile['client_size'] or window.dpi!=self.profile['dpi']:
            raise Blocked('reconnect client geometry differs from reviewed profile')
        self.ocr=self.ocr or OCR(max_width=1280)
        button=reconnect_dialog(self.ocr.locate(image))
        if button is None:return False
        action=LobbyAction('reconnect',tuple(button['point']))
        tokens=(data['game_id'],data['local_player_id'])
        def before_press(_):
            fresh, current_window=self.backend.capture()
            if current_window.token()!=window.token() or reverify_control(fresh,self.ocr,action) is None:
                raise Blocked('reconnect dialog changed before mouse down')
            latest=self.reader.poll()
            if not self.eligible(latest) or (latest['game_id'],latest['local_player_id'])!=tokens:
                raise Blocked('match connection or identity changed before mouse down')
        previous_guard=getattr(self.backend,'pre_press',None)
        previous_hand_probe=getattr(self.backend,'locate_hand_press',None)
        self.backend.locate_hand_press=None
        self.backend.pre_press=before_press
        try:
            self.backend.execute([('click',list(action.point))], {'visual':{'window_token':window.token()}})
        except InputNotSent:
            return False
        except Blocked:
            self.uncertain=True
            raise
        finally:
            self.backend.pre_press=previous_guard
            self.backend.locate_hand_press=previous_hand_probe
        self.next_probe=self.clock()+(10.,30.,60.)[self.attempts]
        self.attempts+=1
        return True


def closed_game_proof(reader,data):
    from .lifecycle import terminal_proof
    return terminal_proof(reader.state,data,history_complete=reader.history_complete)


def lobby_context(reader,game_dir):
    from .logs import latest_game_info
    sessions=[p for p in (Path(game_dir)/'Logs').glob('Hearthstone_*') if p.is_dir()]
    if not sessions:raise Blocked('no Hearthstone log session; enable client logs before testing')
    session=max(sessions,key=lambda p:p.name);power=session/'Power.log'
    if not power.exists():
        if reader.session==session and 'Power.log' in reader.tails:
            raise Blocked('Power.log disappeared from the current session; matchmaking forbidden')
        # A freshly launched client creates Power.log lazily, at its first
        # match. This is permission to inspect the lobby only: LobbyFlow still
        # requires its two-frame button proof, and gameplay cannot start here.
        # Never borrow a prior process/session's Power.log or create an empty
        # replacement to satisfy the strict gameplay reader.
        return dict(active=False,rebuilding=False,completed=False,power_status='awaiting_first_game',
                    signature=(str(power),'absent'))
    info=latest_game_info(power)
    stat=power.stat();signature=(str(power),stat.st_dev,stat.st_ino,info['offset'],info['complete'])
    data=reader.poll()
    if not reader.caught_up or reader.session!=session:
        return dict(active=False,rebuilding=True,completed=False,power_status='present',signature=signature)
    if reader.spectating:
        raise Blocked('正在观战，请退出观战并返回酒馆战棋单人大厅后再点开始')
    version=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
    if reader.spectator_state == 'left':
        # The last game belongs to the observed player. Only lobby OCR is eligible
        # until another CREATE_GAME supplies a new player history.
        return dict(active=False, rebuilding=False, completed=False,
                    power_status='spectator_mode_ended', signature=signature, idle_power_version=version)
    empty=power.stat()
    if empty.st_size==0 and not reader.history_complete:
        # 255790 启动即创建 Power.log，但首局开始前不写入任何协议字节。0 字节
        # 与文件不存在同属“尚未有对局”：只允许大厅检查，LobbyFlow 仍需双帧
        # 大厅开始按钮；任何字节写入都会改变签名并撤销此状态。
        return dict(active=False,rebuilding=False,completed=False,power_status='awaiting_first_game',
                    signature=(str(power),'empty',empty.st_dev,empty.st_ino))
    active=reader.history_complete and reader.connection=='connected' and data['mode']=='GT_BATTLEGROUNDS' and data['phase'] in ('choice','recruit','combat')
    if data['mode'] not in ('GT_BATTLEGROUNDS','unknown') and data['phase'] not in ('menu','unknown'):
        raise Blocked('another game mode is active; matchmaking forbidden')
    closed=closed_game_proof(reader,data)
    return dict(active=active and not closed,rebuilding=False,completed=bool(closed),closed_game=closed,power_status='present',
                signature=signature,idle_power_version=version if closed else None)


def control_texts(kind):
    """OCR texts that identify the control a committed lobby action targets."""
    from .lobby import STARTS
    return {'start':STARTS,
            'enter_lobby':frozenset(('酒馆战棋',)),
            'dismiss_error':frozenset(('确定','确认')),
            # The reconnect button shares its text with the dialog title; the
            # tolerance check below keeps the title from authorising the click.
            'reconnect':frozenset(('重新连接',)),
            'dismiss_result':frozenset(('点击继续','点击以继续','点击屏幕继续','点击任意位置继续','点击任意位置以继续'))}[kind]


def reverify_control(image,ocr,action,tolerance=.01,*,recognized=None):
    """Re-recognise the authorised control on a frame captured just before the click.

    The OCR pass that produced ``action`` is 0.3-2.8 s stale by the time the
    button may be pressed (OCR + JPEG evidence + commit). Without this check a
    message that closed, a queue that started, or a dialog that appeared in that
    window would still receive a blind click. Returns the fresh point, or None
    when the control is gone or has moved outside ``tolerance``.
    """
    from .lobby import normalized,trusted_rows,RESULT_BANNER,quest_popup,queue_error,reconnect_dialog,start_button
    rows=trusted_rows(lobby_ocr_rows(ocr,image) if recognized is None else recognized)
    detectors={'dismiss_error':queue_error,'reconnect':reconnect_dialog,'start':start_button}
    if action.kind in detectors:
        button=detectors[action.kind](rows)
        if not button or max(abs(a-b) for a,b in zip(button['point'],action.point))>tolerance:
            return None
        return tuple(button['point'])
    if action.kind=='dismiss_quests':
        # The quest overlay has no control to re-identify; the invariant is that the
        # overlay is still on this fresh frame. Clicking the same empty point again is
        # harmless, and a frame where it already closed authorises nothing.
        return tuple(action.point) if quest_popup(rows) else None
    wanted=control_texts(action.kind)
    for row in rows:
        text=normalized(row.get('text',''))
        # The end-of-game banner has no 点击继续 label of its own; the banner row
        # is the dismiss anchor, so it is accepted as its own identity.
        if text not in wanted and not (action.kind=='dismiss_result' and RESULT_BANNER.fullmatch(text)):
            continue
        if max(abs(a-b) for a,b in zip(row['point'],action.point))<=tolerance:
            return tuple(row['point'])
    return None


def wait_for_match(root,args,backend,profile,out,*,clock=time.monotonic,sleep=time.sleep,context=None,ocr=None,return_lobby=False):
    from .operator_control import OperatorStop
    from .logs import LogReader
    from .vision import OCR
    reader=getattr(args,'lobby_reader',None) or LogReader(args.game_dir,args.player_id)
    reader.start_latest=True
    context=context or (lambda:lobby_context(reader,args.game_dir))
    flow=LobbyFlow(max_restarts=getattr(args,'queue_retries',3))
    timeout=getattr(args,'queue_timeout',240.)
    if not isinstance(timeout,(float,int)) or not 10<=timeout<=1800:raise Blocked('queue timeout must be 10..1800 seconds')
    started=clock();startup=out/'startup';startup.mkdir(parents=True,exist_ok=True)
    image=None;window=None;rows=[];last_status=None;last_power_status=None;current={}
    focus_paused=False;inputs_sent=0;next_progress=5.
    clicked_at=None;clicked_elapsed=None
    overlay_grace=float(getattr(args,'lobby_overlay_grace',20.))
    idle_since=None;overlay_reported=False
    retirement_flow=LobbyFlow()
    control=getattr(args,'operator_control',None)
    pause_at=None
    def event(kind,**fields):
        # Callers may pass their own ``state`` (e.g. overlay_suspected). Building the
        # payload first and letting ``fields`` win keeps that override from turning
        # into "dict() got multiple values for keyword argument 'state'", which used
        # to abort the whole run ~27 s in, right after the lobby click.
        payload=dict(state=flow.state,restarts=flow.restarts)
        payload.update(fields)
        payload.update(at=time.time(),event=kind)
        with (startup/'events.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(payload,ensure_ascii=False)+'\n')
    def pause_focus(exc):
        nonlocal focus_paused
        flow.proof=None
        retirement_flow.proof=None
        if not focus_paused:
            event('focus_paused',reason=str(exc),details=getattr(exc,'details',{}))
            print('Lobby: foreground unavailable; input paused. Waiting for Hearthstone foreground without re-sending queue input.',flush=True)
        focus_paused=True
    try:
        while clock()-started<(max(timeout,600.) if flow.search_seen else timeout):
            if backend.stopped():
                if control:raise OperatorStop('emergency stop in lobby')
                raise Blocked('autoplay stopped before queue')
            if control:
                requested=control.poll()
                if requested=='stop':raise OperatorStop('safe stop in lobby')
                if requested=='pause':
                    if pause_at is None:
                        pause_at=clock();event('operator_paused')
                    control.publish('paused','matchmaking' if clicked_at is not None else 'lobby')
                    before=clock()
                    sleep(.1)
                    started+=clock()-before
                    continue
                if pause_at is not None:
                    flow.proof=None;retirement_flow.proof=None;idle_since=None
                    pause_at=None;event('operator_resumed')
                control.publish('waiting','return_lobby' if return_lobby else 'matchmaking' if clicked_at is not None else 'lobby')
            current=context()
            power_status=current.get('power_status','unknown')
            if power_status!=last_power_status:
                event('power_status',status=power_status)
                if power_status=='awaiting_first_game':
                    print('Lobby: no gameplay data yet (Power.log absent or empty); verifying lobby before matchmaking.',flush=True)
                last_power_status=power_status
            if current['rebuilding']:
                if clock()-started>=next_progress:
                    event('rebuilding_history',seconds=round(clock()-started,1))
                    next_progress=clock()-started+5.
                sleep(.05);continue
            if current['active']:
                if return_lobby:raise Blocked('an active game appeared while returning to lobby')
                elapsed=round(clock()-started,1)
                save(startup/'queue-report.json',dict(status='game_ready',restarts=flow.restarts,actions=flow.actions,
                    inputs_sent=inputs_sent,match_started_seconds=elapsed,
                    start_clicked_seconds=clicked_elapsed))
                print('Lobby: match running after %.1f s (%d lobby input(s)).'%(elapsed,inputs_sent),flush=True)
                event('game_ready',seconds=elapsed)
                args.lobby_ocr=ocr;return
            if recent_matchmaking(current):
                if not flow.search_seen:event('network_matchmaking_confirmed')
                flow.state='awaiting_match';flow.search_seen=True;flow.proof=None
                sleep(.25);continue
            try:image,window=backend.capture()
            except FocusUnavailable as exc:
                if control:control.publish('waiting','foreground')
                pause_focus(exc);sleep(.25);continue
            if focus_paused:
                focus_paused=False;flow.proof=None
                event('focus_resumed');print('Lobby: foreground restored; rebuilding fresh UI proof.',flush=True)
            if list(image.size)!=profile['client_size'] or window.dpi!=profile['dpi']:raise Blocked('lobby size/DPI changed')
            if ocr is None:
                prewarmed=getattr(args,'prewarmed_ocr',None)
                ocr=prewarmed.get() if prewarmed is not None else OCR()
            scan_started=clock();rows=lobby_ocr_rows(ocr,image)
            event('lobby_ocr',seconds=round(clock()-scan_started,3),rows=len(rows))
            pending=(Path(root)/'artifacts/runs/live-state/inflight.json').exists()
            if pending:
                proof=prior_session_input(root,args.game_dir,current)
                closed=completed_session_input(root,current)
                if proof or closed:
                    proposal=retirement_flow.inspect(rows,window.token(),clock(),pending_gameplay=False,completed_gameplay=bool(closed))
                    if proposal and proposal.kind not in (('start','dismiss_result') if closed else ('start',)):
                        raise Blocked('unresolved prior input requires verified lobby or same-game result; popup input forbidden')
                    if proposal:
                        fresh=context()
                        if fresh!=current:retirement_flow.proof=None;sleep(.05);continue
                        target=retire_completed_session_input(root,current,closed,out) if closed else retire_prior_session_input(root,args.game_dir,current,proof,out)
                        event('completed_game_input_archived' if closed else 'prior_session_input_archived',archive=str(target),applied=False)
                        print('Lobby: ended/prior-session input archived as unresolved; proceeding without replay.',flush=True)
                        pending=False
                    else:sleep(.25);continue
            action=flow.inspect(rows,window.token(),clock(),pending_gameplay=pending,completed_gameplay=current.get('completed',False))
            if return_lobby and action:
                if action.kind=='start':
                    event('lobby_ready',inputs_sent=inputs_sent)
                    save(startup/'queue-report.json',dict(status='lobby_ready',inputs_sent=inputs_sent))
                    return
                if action.kind not in ('dismiss_result','reconnect','dismiss_quests'):
                    raise Blocked('unexpected control while returning to the Battlegrounds lobby')
            # No calibrated lobby control, no popup, no match: the client is on
            # an overlay we cannot name (shop/quest/collection). A live probe on
            # 2026-11-10 showed Escape in this lobby opens 游戏菜单 and a second
            # press opened 商店 — an uncalibrated key is NOT a safe dismissal.
            # Do not guess: record the screen, then fail this match fast as an
            # environment (S3) incident instead of burning the whole timeout.
            if action is None and not pending and not current.get('active') and not current.get('completed'):
                if flow.state in ('idle','waiting_lobby'):
                    if idle_since is None:idle_since=clock()
                    elif clock()-idle_since>overlay_grace and not overlay_reported:
                        overlay_reported=True
                        from .lobby import normalized,trusted_rows
                        screen=[normalized(r['text']) for r in trusted_rows(rows)][:12]
                        event('overlay_suspected',seconds=round(clock()-started,1),state=flow.state,screen=screen)
                        print('Lobby: unclassified screen for %.0f s (no queue control, no popup); '
                              'recording evidence and failing this match as an environment incident.'
                              %(clock()-idle_since),flush=True)
                        raise Blocked('lobby overlay suspected: no calibrated queue control on screen; '
                                      'no uncalibrated key or click is sent')
                else:idle_since=None
            else:idle_since=None
            status=(flow.state,flow.restarts)
            if status!=last_status:
                event('state');print('Lobby:',flow.state,'restarts='+str(flow.restarts),flush=True);last_status=status
            if action:
                # Recognition may take time. A newly created game must win over
                # a stale lobby/error frame, even when no button was sent yet.
                fresh=context()
                if fresh['active'] or fresh['rebuilding'] or fresh['signature']!=current['signature']:
                    flow.proof=None;sleep(.05);continue
                # The authorising OCR pass is 0.3-2.8 s stale (OCR + JPEG evidence +
                # commit). Re-recognise the same control on a frame captured now;
                # if it moved or vanished, drop the proof and re-inspect instead of
                # sending a blind click into whatever replaced it.
                try:check_image,check_window=backend.capture()
                except FocusUnavailable as exc:
                    pause_focus(exc);sleep(.25);continue
                if check_window.token()!=window.token():
                    flow.proof=None;sleep(.05);continue
                from PIL import ImageChops
                identical=(image.size==check_image.size and image.mode==check_image.mode=='RGB'
                           and ImageChops.difference(image,check_image).getbbox() is None)
                fresh_rows=rows if identical else lobby_ocr_rows(ocr,check_image)
                if action.kind=='start' and recent_matchmaking(fresh):
                    flow.proof=None;sleep(.05);continue
                fresh_point=reverify_control(check_image,ocr,action,recognized=fresh_rows)
                if fresh_point is None:
                    event('control_not_reverified',action=action.kind,point=list(action.point))
                    print('Lobby: the lobby control moved or disappeared before the click; re-inspecting without input.',flush=True)
                    flow.proof=None;sleep(.1);continue
                from .lobby import LobbyAction
                action=LobbyAction(action.kind,fresh_point)
                index=flow.actions+1;name=f'{index:03d}-{action.kind}'
                # The fresh OCR pass above is the authorization. Never encode
                # an image on the press path: a trace writer may take the JPEG
                # after the click has been sent.
                evidence=dict(rows=fresh_rows,reused_identical_frame_ocr=identical,action=dict(kind=action.kind,point=action.point),
                    window_token=window.token(),context=current,screenshot=name+'.jpg')
                writer=None if return_lobby else getattr(args,'live_trace',None)
                rollback={k:getattr(flow,k) for k in ('state','restarts','sent_at','needs_restart','reconnects','quest_dismissals','search_seen','lobby_retries','result_clicks')}
                flow.commit(action,clock());event('dispatch_intent',action=action.kind,point=action.point)
                previous_guard=getattr(backend,'pre_press',None)
                previous_hand_probe=getattr(backend,'locate_hand_press',None)
                def before_press(snapshot):
                    latest=context()
                    if latest['active'] or latest['rebuilding'] or latest['signature']!=current['signature']:
                        raise Blocked('game context changed before lobby mouse down')
                    if action.kind=='dismiss_result' and (not latest.get('completed') or latest.get('closed_game')!=current.get('closed_game')):
                        raise Blocked('completed-game context changed before result dismissal')
                    if control:control.require_new_input()
                backend.pre_press=before_press
                backend.locate_hand_press=None
                try:
                    backend.execute([('click',list(action.point)),('move_pointer',[.96,.91])],dict(visual=dict(window_token=window.token())))
                    dispatched_at=clock()
                except InputNotSent as exc:
                    event('cancelled_before_press',reason=str(exc),action=action.kind)
                    cause=exc.__cause__
                    if control and control.command!='run':
                        for key,value in rollback.items():setattr(flow,key,value)
                        flow.proof=None
                        continue
                    if isinstance(cause,FocusUnavailable):
                        # Known unsent: restore logical state but retain the
                        # monotonic attempt index and its evidence files.
                        for key,value in rollback.items():setattr(flow,key,value)
                        pause_focus(cause);sleep(.25);continue
                    if isinstance(cause,OperatorInputActive):
                        # No button went down. Require fresh scene and control
                        # evidence when the operator releases their input.
                        for key,value in rollback.items():setattr(flow,key,value)
                        flow.proof=None;sleep(.25);continue
                    latest=context()
                    if not (latest['active'] or latest['rebuilding'] or latest['signature']!=current['signature']):raise
                    flow.proof=None;sleep(.05);continue
                except FocusUnavailable as exc:
                    # execute() only exposes this directly after a button down.
                    # Its outcome is uncertain, unlike a failed capture.
                    raise Blocked('lobby focus lost after possible button down; outcome unknown, no automatic resend') from exc
                finally:
                    backend.pre_press=previous_guard
                    backend.locate_hand_press=previous_hand_probe
                    if writer is not None:
                        writer.frame(startup/(name+'.jpg'),check_image,evidence,quality=90)
                    else:
                        check_image.convert('RGB').save(startup/(name+'.jpg'),quality=90)
                        save(startup/(name+'.json'),evidence)
                inputs_sent+=1
                if action.kind=='start':
                    clicked_at=dispatched_at
                    clicked_elapsed=round(clicked_at-started,1)
                    print('Lobby: start clicked after %.1f s; the client now owns matchmaking.'
                          %clicked_elapsed,flush=True)
                event('input_sent',action=action.kind,seconds=round(clock()-started,1))
            elapsed=clock()-started
            if elapsed>=next_progress:
                next_progress=elapsed+5.
                if clicked_at is None:
                    print('Lobby: waiting for a usable lobby button (%.0f s, state=%s)'%(elapsed,flow.state),flush=True)
                else:
                    print('Lobby: client matchmaking in progress (%.0f s since start click; no script stall)'
                          %(clock()-clicked_at),flush=True)
                event('queue_wait',seconds=round(elapsed,1),inputs_sent=inputs_sent)
            sleep(.25 if flow.state in ('idle','error_proof','dismiss_pending','waiting_lobby') else .75)
        if focus_paused:raise Blocked('lobby timeout while foreground unavailable; input remained paused, no focus stealing or resend')
        if return_lobby:raise Blocked('return to Battlegrounds lobby was not verified within the bounded wait')
        if current.get('power_status')=='awaiting_first_game':
            if len(current.get('signature',()))>1 and current['signature'][1]=='empty':
                raise Blocked('Power.log stayed empty within bounded queue timeout; gameplay was not started; check the queue click and client logging')
            raise Blocked('Power.log was not created within bounded queue timeout; gameplay was not started; check client logging if a match is visible')
        raise Blocked('match did not start within bounded queue timeout')
    except BaseException as exc:
        if image is not None:
            image.convert('RGB').save(startup/'blocked-last.jpg',quality=90)
            save(startup/'blocked-last.json',dict(rows=rows,reason=str(exc),state=flow.state))
        save(startup/'queue-report.json',dict(status='stopped',reason=str(exc),restarts=flow.restarts,actions=flow.actions,
                                            power_status=current.get('power_status','unknown'),inputs_sent=inputs_sent,focus_paused=focus_paused,
                                            start_clicked_seconds=clicked_elapsed,
                                            elapsed_seconds=round(clock()-started,1)))
        event('stopped',reason=str(exc))
        try:
            from .session_archive import archive
            archive(args.game_dir,startup/'log-archive',include_shared_events=False)
        except Exception as archive_error:save(startup/'archive-error.json',dict(reason=str(archive_error)))
        raise
