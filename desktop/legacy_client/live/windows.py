"""Win32 I/O is acquired only by explicit user run/calibrate commands."""
import ctypes as C
from ctypes import wintypes as W
from dataclasses import dataclass,asdict
from pathlib import Path
import sys
import time
from .contracts import Blocked,InputNotSent,FocusUnavailable,OperatorInputActive,digest
from .timing import FAST,RAPID,timing_for,validate_plan

@dataclass(frozen=True)
class Window:
    hwnd:int
    pid:int
    created:int
    exe:str
    rect:tuple
    dpi:int
    def token(self): return digest(asdict(self))

class NativeBackend:
    def __init__(self,executable,stop_file,*,enable_input=False,timing='balanced'):
        if sys.platform!='win32': raise Blocked('Windows required')
        self.executable=str(Path(executable).resolve()).casefold();self.stop_file=Path(stop_file)
        self.enabled=enable_input;self.held=False
        self.timing=timing_for(timing);self.clock=time.monotonic;self.sleep=time.sleep
        self.pointer_ready_at=0.
        self.deferred_park=None
        self.degraded_gestures=set()
        self.last_gesture=None
        self.u=C.WinDLL('user32',use_last_error=True);self.k=C.WinDLL('kernel32',use_last_error=True)
        self.u.SetThreadDpiAwarenessContext.argtypes=[C.c_void_p]
        self.u.SetThreadDpiAwarenessContext.restype=C.c_void_p
        if not self.u.SetThreadDpiAwarenessContext(C.c_void_p(-4 & ((1<<(C.sizeof(C.c_void_p)*8))-1))):
            raise Blocked('per-monitor physical-coordinate context unavailable')
        self.k.OpenProcess.argtypes=[W.DWORD,W.BOOL,W.DWORD];self.k.OpenProcess.restype=W.HANDLE
        self.k.QueryFullProcessImageNameW.argtypes=[W.HANDLE,W.DWORD,W.LPWSTR,C.POINTER(W.DWORD)]
        self.k.GetProcessTimes.argtypes=[W.HANDLE,*([C.POINTER(W.FILETIME)]*4)]
        self.k.CloseHandle.argtypes=[W.HANDLE]
        self.u.GetForegroundWindow.restype=W.HWND
        self.u.IsIconic.argtypes=[W.HWND];self.u.IsIconic.restype=W.BOOL
        self.u.IsWindowVisible.argtypes=[W.HWND];self.u.IsWindowVisible.restype=W.BOOL
        self.u.GetAsyncKeyState.argtypes=[C.c_int];self.u.GetAsyncKeyState.restype=C.c_short
        self.u.GetSystemMetrics.argtypes=[C.c_int];self.u.GetSystemMetrics.restype=C.c_int
        self.u.GetAncestor.argtypes=[W.HWND,W.UINT];self.u.GetAncestor.restype=W.HWND
        self.u.GetClientRect.argtypes=[W.HWND,C.POINTER(W.RECT)]
        self.u.ClientToScreen.argtypes=[W.HWND,C.POINTER(W.POINT)]
        self.u.GetDpiForWindow.argtypes=[W.HWND];self.u.GetDpiForWindow.restype=W.UINT
        self.u.GetWindowThreadProcessId.argtypes=[W.HWND,C.POINTER(W.DWORD)]
        self.u.WindowFromPoint.argtypes=[W.POINT];self.u.WindowFromPoint.restype=W.HWND
        self.u.SendInput.argtypes=[W.UINT,C.c_void_p,C.c_int];self.u.SendInput.restype=W.UINT
        self.u.GetPhysicalCursorPos.argtypes=[C.POINTER(W.POINT)];self.u.GetPhysicalCursorPos.restype=W.BOOL
        self.enum_callback=C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
        self.u.EnumWindows.argtypes=[self.enum_callback,W.LPARAM];self.u.EnumWindows.restype=W.BOOL
        self.u.ShowWindow.argtypes=[W.HWND,C.c_int];self.u.ShowWindow.restype=W.BOOL
        self.u.BringWindowToTop.argtypes=[W.HWND];self.u.BringWindowToTop.restype=W.BOOL
        self.u.SetForegroundWindow.argtypes=[W.HWND];self.u.SetForegroundWindow.restype=W.BOOL
    def stopped(self): return self.stop_file.exists() or bool(self.u.GetAsyncKeyState(0x77)&0x8000)
    def _identity(self,hwnd):
        pid=W.DWORD();self.u.GetWindowThreadProcessId(hwnd,C.byref(pid))
        handle=self.k.OpenProcess(0x1000,False,pid.value)
        if not handle: raise Blocked('cannot inspect foreground process')
        try:
            buf=C.create_unicode_buffer(32768);size=W.DWORD(len(buf))
            if not self.k.QueryFullProcessImageNameW(handle,0,buf,C.byref(size)): raise Blocked('process path unavailable')
            times=[W.FILETIME() for _ in range(4)]
            if not self.k.GetProcessTimes(handle,*[C.byref(t) for t in times]): raise Blocked('process creation token unavailable')
            created=(times[0].dwHighDateTime<<32)|times[0].dwLowDateTime
        finally: self.k.CloseHandle(handle)
        return buf.value,pid.value,created
    def activate(self):
        """One startup activation of an existing, uniquely path-verified game.

        Never starts a client, synthesizes Alt keys or continuously steals focus.
        """
        if not self.enabled:raise Blocked('automatic activation is disabled for read-only runs')
        if self.stopped():raise Blocked('STOP/F8 requested')
        found=[]
        @self.enum_callback
        def visit(hwnd,_):
            if not self.u.IsWindowVisible(hwnd) and not self.u.IsIconic(hwnd):return True
            try:identity=self._identity(hwnd)
            except Blocked:return True
            if str(Path(identity[0]).resolve()).casefold()==self.executable:found.append((int(hwnd),identity))
            return True
        if not self.u.EnumWindows(visit,0):raise Blocked('cannot enumerate game windows')
        if len(found)!=1:raise Blocked(f'expected one window for verified Hearthstone executable; found {len(found)}')
        hwnd,identity=found[0]
        if self.u.GetForegroundWindow()!=hwnd or self.u.IsIconic(hwnd):
            self.u.ShowWindow(hwnd,9)  # Restore existing geometry, not maximize.
            for _ in range(3):
                if self.stopped():raise Blocked('STOP/F8 requested')
                if self._identity(hwnd)!=identity:raise Blocked('game process changed during startup activation')
                self.u.BringWindowToTop(hwnd);self.u.SetForegroundWindow(hwnd);self.sleep(.05)
                if self.u.GetForegroundWindow()==hwnd:break
            else:raise FocusUnavailable('Windows refused foreground activation of the verified Hearthstone window')
        result=self.window()
        if (result.pid,result.created)!=(identity[1],identity[2]):raise Blocked('activated process identity changed')
        return result
    def window(self):
        if self.stopped(): raise Blocked('STOP/F8 requested')
        hwnd=self.u.GetForegroundWindow()
        if not hwnd or self.u.IsIconic(hwnd) or not self.u.IsWindowVisible(hwnd):
            raise FocusUnavailable('Hearthstone must already be visible and foreground',details=dict(hwnd=int(hwnd or 0)))
        try:executable,pid,created=self._identity(hwnd)
        except Blocked as exc:
            raise FocusUnavailable('foreground process cannot be verified; input paused',
                details=dict(hwnd=int(hwnd),reason=str(exc))) from exc
        if str(Path(executable).resolve()).casefold()!=self.executable:
            raise FocusUnavailable('foreground is not the expected Hearthstone executable',
                details=dict(hwnd=int(hwnd),pid=pid,process_created=created,executable=executable))
        rect=W.RECT();point=W.POINT(0,0)
        if not self.u.GetClientRect(hwnd,C.byref(rect)) or not self.u.ClientToScreen(hwnd,C.byref(point)):
            raise Blocked('client rectangle unavailable')
        return Window(int(hwnd),pid,created,executable,(point.x,point.y,rect.right,rect.bottom),self.u.GetDpiForWindow(hwnd))
    def capture(self, *, park_pointer=True):
        from PIL import ImageGrab
        before=self.window()
        if park_pointer:self._park_pointer(before)
        x,y,w,h=before.rect
        image=ImageGrab.grab(bbox=(x,y,x+w,y+h),all_screens=True)
        after=self.window()
        if before.token()!=after.token(): raise Blocked('window changed during capture')
        self.last_captured_frame=image
        self.last_capture_at=time.time()
        return image,after
    def _check(self,token):
        if self.window().token()!=token: raise Blocked('window identity/geometry/focus changed')
    def _event(self,flags,point=None,token=None,*,check_position=True,record=True):
        if not self.enabled: raise Blocked('input backend is disabled')
        if token is not None:self._check(token)
        class Mouse(C.Structure):
            _fields_=[('dx',C.c_int32),('dy',C.c_int32),('data',C.c_uint32),('flags',C.c_uint32),
                      ('time',C.c_uint32),('extra',C.c_size_t)]
        class Payload(C.Union): _fields_=[('mouse',Mouse)]
        class Input(C.Structure): _fields_=[('type',C.c_uint32),('payload',Payload)]
        expected=40 if C.sizeof(C.c_void_p)==8 else 28
        if C.sizeof(Input)!=expected: raise Blocked('SendInput ABI size mismatch')
        dx=dy=0
        if point is not None:
            sx,sy=point
            vx,vy=self.u.GetSystemMetrics(76),self.u.GetSystemMetrics(77)
            vw,vh=self.u.GetSystemMetrics(78),self.u.GetSystemMetrics(79)
            if not vx<=sx<vx+vw or not vy<=sy<vy+vh: raise Blocked('input outside virtual desktop')
            dx=round((sx-vx)*65535/max(vw-1,1));dy=round((sy-vy)*65535/max(vh-1,1));flags|=0x8001|0x4000
        event=Input(0,Payload(mouse=Mouse(dx,dy,0,flags,0,0x4853524c)))
        C.set_last_error(0)
        inserted=self.u.SendInput(1,C.byref(event),C.sizeof(event))
        trace=getattr(self,'last_input_trace',None)
        if record and trace is not None:
            trace['events'].append(dict(flags=flags,point=list(point) if point else None,inserted=int(inserted),
                win_error=C.get_last_error(),elapsed_ms=(self.clock()-trace['started'])*1000))
        if inserted!=1: raise Blocked('SendInput not accepted; never retry blindly')
        if point is not None and check_position and hasattr(self.u,'GetPhysicalCursorPos'):
            clock=getattr(self,'clock',time.monotonic);pause=getattr(self,'sleep',time.sleep)
            actual=W.POINT();deadline=clock()+.025
            while True:
                if not self.u.GetPhysicalCursorPos(C.byref(actual)):raise Blocked('physical cursor position unavailable')
                if abs(actual.x-point[0])<=3 and abs(actual.y-point[1])<=3:break
                if clock()>=deadline:raise Blocked(f'cursor coordinate mismatch: requested={point}, actual={(actual.x,actual.y)}')
                pause(.002)
    def _park_pointer(self,window):
        pending=self.deferred_park
        self.deferred_park=None
        if pending is None or pending[0]!=window.token() or self.stopped():return
        token,point=pending
        self.sleep(max(0.,self.pointer_ready_at-self.clock()))
        if self.stopped() or any(self.u.GetAsyncKeyState(k)&0x8000 for k in (1,2,0x10,0x11,0x12)):return
        owner=self.u.GetAncestor(self.u.WindowFromPoint(W.POINT(*point)),2)
        if int(owner or 0)!=window.hwnd:
            if getattr(self,'optional_pointer_park',False):return
            raise Blocked('pointer return point occluded')
        self._event(0,point,token,record=False)
    def service_pointer(self):
        """Park during receipt polling, once Unity has consumed button-up."""
        if self.deferred_park is None or self.clock()<self.pointer_ready_at:
            return
        try:self._park_pointer(self.window())
        except FocusUnavailable:
            # No pointer input on another window, including if focus returns.
            self.deferred_park=None

    def leave_choice_hover(self,window):
        """Move off an obscured choice row without pressing or releasing a button."""
        if not self.enabled or self.held or self.stopped():return
        if self.clock()<self.pointer_ready_at:return
        if any(self.u.GetAsyncKeyState(k)&0x8000 for k in (1,2,0x10,0x11,0x12)):return
        cursor=W.POINT()
        if not self.u.GetPhysicalCursorPos(C.byref(cursor)):return
        x,y,w,h=window.rect
        if not (x+.12*w<cursor.x<x+.87*w and y+.19*h<cursor.y<y+.8*h):return
        for px,py in ((.96,.91),(.96,.65),(.95,.42)):
            point=(x+round(px*(w-1)),y+round(py*(h-1)))
            if self.u.GetAncestor(self.u.WindowFromPoint(W.POINT(*point)),2)==window.hwnd:
                self._event(0,point,window.token(),record=False)
                return
    @staticmethod
    def gesture_context(snapshot):
        client=snapshot.get('client',{})
        return snapshot.get('game_id'),client.get('turn'),client.get('log_position')
    def note_unsent(self,snapshot):
        """Restore proven timing for this primitive after a certified no-submit."""
        gesture=self.last_gesture
        if self.timing!=RAPID or not gesture or gesture[1]!=self.gesture_context(snapshot):
            return None
        primitive,_,name=gesture
        if name not in (RAPID.name,FAST.name):
            return None
        self.degraded_gestures.add(primitive)
        return primitive
    def _neutral(self,token,rect):
        """Leave the hovered card after an unsent press; never click anything."""
        try:
            if self.stopped() or any(self.u.GetAsyncKeyState(k)&0x8000 for k in (1,2,0x10,0x11,0x12)):
                return False
            x,y,w,h=rect
            point=(x+round(.96*(w-1)),y+round(.91*(h-1)))
            if getattr(self,'optional_pointer_park',False):
                owner=self.u.GetAncestor(self.u.WindowFromPoint(W.POINT(*point)),2)
                if int(owner or 0)!=self.window().hwnd:return False
            self._event(0,point,token)
            return True
        except Blocked:
            return False

    def _drag_to_hand(self,snapshot,absolute,token):
        # This patch of bare recruit-board background is outside the shop,
        # board, hand, heroes and controls in the calibrated 258741 viewport.
        neutral=(.82,.68)
        self._event(0,absolute(neutral),token)
        def still_held():
            return self.held and bool(self.u.GetAsyncKeyState(1)&0x8000)
        try:
            # Let the fan reflow after lifting. The only valid destinations
            # are those measured while our button is down in this window.
            from .contracts import HandGripUnavailable
            for attempt in range(3):
                self.sleep(.035)
                if self.stopped() or not still_held():raise Blocked('hand-target drag interrupted before measurement')
                try:
                    proof=self.held_hand_target(snapshot)
                    break
                except HandGripUnavailable:
                    if attempt==2:raise
            self._event(0,absolute(proof['point']),token)
            self.sleep(.025)
            confirmed=self.held_hand_target(snapshot,targeting_witness=True)
            if confirmed!=proof:
                raise Blocked('expanded hand reflowed under target before release')
            # A server update during the held gesture can revoke the option.
            self.pre_press(snapshot)
            if self.stopped() or not still_held():raise Blocked('hand-target drag interrupted before release')
            absolute(proof['point'])
            self.last_input_trace['hand_target']=proof
        except Exception:
            # The caller releases its own button in finally. When the window
            # is still ours, release over empty background, never an inferred
            # hand slot. A button-down remains subject to normal reconciliation.
            if still_held():self._event(0,absolute(neutral),token)
            raise

    def execute(self,plan,snapshot):
        self.last_input_trace=dict(started=self.clock(),events=[],completed=False)
        window=token=rect=None
        try:
            validate_plan(plan)
            market_source=snapshot['visual'].get('market_drag_source')
            if market_source is not None and (not plan or plan[0][0]!='drag'
                    or tuple(plan[0][1])!=tuple(market_source)):
                raise Blocked('Timewarp drag source differs from the measured card')
            if any(self.u.GetAsyncKeyState(k)&0x8000 for k in (1,2,0x10,0x11,0x12)):
                raise OperatorInputActive('human mouse button/modifier is held')
            window=self.window();token=snapshot['visual']['window_token']
            self._check(token);x,y,w,h=window.rect;rect=window.rect
            held_target=(snapshot['visual'].get('expanded_hand') or {}).get('drag')
            if held_target and (not getattr(self,'held_hand_target',None) or not getattr(self,'pre_press',None)
                    or not snapshot['visual'].get('direct_dispatch') or not plan or plan[0][0]!='drag'
                    or (snapshot['visual'].get('hand_source_proof') or {}).get('entity')!=held_target['source']):
                raise Blocked('hand-target drag lacks source or held-target verification')
        except Blocked as exc:raise InputNotSent(str(exc)) from exc
        primitive=next((row[0] for row in plan if row[0]!='move_pointer'),None)
        timing=self.timing
        if timing==RAPID and (primitive in getattr(self,'degraded_gestures',())
                              or primitive=='drag' and snapshot['visual'].get('multipart_drag')):
            timing=FAST
        if primitive=='click' and snapshot['visual'].get('activation_retry'):
            from dataclasses import replace
            timing=replace(timing,hover=max(timing.hover,.08),hold=max(timing.hold,.10),
                           release=max(timing.release,.14),name='verified-activation-retry')
        started=self.clock()
        def absolute(p):
            if not all(0<v<1 for v in p): raise Blocked('point outside client')
            pt=(x+round(p[0]*(w-1)),y+round(p[1]*(h-1)))
            owner=self.u.GetAncestor(self.u.WindowFromPoint(W.POINT(*pt)),2)
            if int(owner or 0)!=window.hwnd: raise Blocked('action point occluded')
            return pt
        down_sent=False;hovered=False
        optional_park=getattr(self,'optional_pointer_park',False)
        def park_point(point):
            try:return absolute(point)
            except Blocked:
                if not optional_park:raise
                # A tooltip over the selected hero can hide the other portrait
                # rails until the pointer leaves. Overlays may cover the
                # preferred corner; use an exposed margin of the same client.
                if primitive=='click' and snapshot['visual'].get('phase')=='hero':
                    for margin in ((.04,.91),(.96,.10),(.04,.10)):
                        try:
                            fallback=absolute(margin)
                        except Blocked:
                            continue
                        self.last_input_trace['hero_pointer_return']=list(fallback)
                        return fallback
                self.last_input_trace['pointer_park_skipped']=True
                return None
        try:
            for row in plan:
                if row[0]!='move_pointer' or not optional_park:
                    for point in row[1:]:absolute(point)
            if self.deferred_park:
                corner=(x+round(.96*(w-1)),y+round(.91*(h-1)))
                if primitive and self.deferred_park==(token,corner):
                    self.deferred_park=None
                else:
                    self._park_pointer(window)
            if plan and self.pointer_ready_at:
                remaining=self.pointer_ready_at-self.clock()
                if remaining>0:self.sleep(remaining)
            for index,event in enumerate(plan):
                kind=event[0]
                start=park_point(event[1]) if kind=='move_pointer' else absolute(event[1])
                if start is None:continue
                direct_hit=(snapshot['visual'].get('hero_choice_hit') or snapshot['visual'].get('discover_direct_hit') or snapshot['visual'].get('target_preview_hit')
                            or snapshot['visual'].get('trinket_hit') or snapshot['visual'].get('activation_target_hit'))
                direct=kind=='click' and direct_hit is not None and tuple(event[1])==tuple(direct_hit)
                if kind!='move_pointer' and direct_hit is not None and not direct:
                    raise Blocked('model click differs from the measured target')
                if snapshot['visual'].get('direct_dispatch') and kind!='move_pointer':
                    direct=True
                    if proof:=snapshot['visual'].get('hand_source_proof'):
                        if kind!='drag' or tuple(proof['point'])!=tuple(event[1]):
                            raise Blocked('drag source differs from the calibrated hand grip')
                        self.last_input_trace['hand_source']=proof
                # Source hover can cover the market row or recolour the board
                # target of a spell. Check the untouched geometry before moving
                # to the source. Dense hands never use the board shortcut.
                market=(snapshot.get('client', {}).get('timewarp_menu')
                        and (snapshot['visual'].get('choice_ui') or {}).get('visible'))
                anchored=snapshot['visual'].get('anchored_board_pose') is not None
                if (index == 0 and kind == 'drag' and (market or anchored)
                        and getattr(self, 'pre_press', None) is not None):
                    direct = True
                if not direct and index == 0 and kind == 'drag' and getattr(self,'locate_hand_grip',None):
                    grip=self.locate_hand_grip(snapshot,event[1])
                    if grip is not None:
                        if tuple(grip)!=tuple(event[1]):
                            raise Blocked('calibrated hand grip differs from the planned source')
                        self.last_input_trace['hand_source']=snapshot['visual']['hand_source_proof']
                        direct=True
                prepositioned=(snapshot['visual'].get('direct_dispatch') and kind!='move_pointer'
                               and direct_hit is None and not snapshot['visual'].get('hand_source_proof'))
                if not direct or prepositioned:
                    self._event(0,start,token);hovered=True
                if kind=='move_pointer':continue
                if not direct:self.sleep(timing.hover)
                verified_point = None
                if not direct and getattr(self, 'locate_hand_press', None):
                    def hover_only(candidate):
                        if self.stopped():
                            raise Blocked('stop requested while identifying the hand card')
                        self._event(0, absolute(candidate), token)
                    verified_point = self.locate_hand_press(snapshot, event[1], hover_only)
                    if verified_point is not None:
                        start = absolute(verified_point)
                        self.last_input_trace["hand_source"] = snapshot["visual"]["hand_source_proof"]
                # Opening the activation cursor changes the power log. The
                # second click belongs to the same model-selected gesture.
                followup=snapshot['visual'].get('activation_followup_hit')
                paired_target=(index==1 and down_sent and kind=='click' and plan[0][0]=='click'
                               and followup is not None and tuple(event[1])==tuple(followup))
                if not paired_target and getattr(self,'pre_press',None):self.pre_press(snapshot)
                if self.stopped():raise Blocked('STOP/F8 requested before mouse down')
                if any(self.u.GetAsyncKeyState(k)&0x8000 for k in (1,2,0x10,0x11,0x12)):
                    raise OperatorInputActive('human mouse button/modifier changed before press')
                absolute(verified_point if verified_point is not None else event[1])
                if verified_point is not None:
                    actual = W.POINT()
                    if (not self.u.GetPhysicalCursorPos(C.byref(actual)) or
                            max(abs(actual.x - start[0]), abs(actual.y - start[1])) > 2):
                        raise Blocked('pointer left the verified hand card before press')
                else:
                    self._event(0,start,token)
                if not down_sent and getattr(self,'before_first_down',None):
                    self.before_first_down()
                if kind=='right_click':
                    down_sent=True
                    self.held='right';self._event(0x0008,token=token);self.sleep(timing.hold)
                    self._event(0x0010,token=token);self.held=False
                else:
                    down_sent=True
                    self.held=True;self._event(0x0002,token=token);self.sleep(timing.hold)
                    if kind=='drag' and held_target:
                        self._drag_to_hand(snapshot,absolute,token)
                    elif kind=='drag':
                        end=absolute(event[2])
                        drag_start=self.clock()
                        for i in range(1,timing.steps+1):
                            p=(round(start[0]+(end[0]-start[0])*i/timing.steps),round(start[1]+(end[1]-start[1])*i/timing.steps))
                            self._event(0,p,token,check_position=i==timing.steps)
                            self.sleep(max(0,drag_start+timing.drag*i/timing.steps-self.clock()))
                        # Recheck endpoint ownership immediately before release.
                        absolute(event[2])
                    self._event(0x0004,token=token);self.held=False
                    if kind=='double_click':
                        self.sleep(timing.double_gap)
                        if getattr(self,'pre_press',None):self.pre_press(snapshot)
                        if self.stopped():raise Blocked('STOP/F8 requested before second mouse down')
                        absolute(event[1]);self._event(0,start,token)
                        self.held=True;self._event(0x0002,token=token)
                        self.sleep(timing.hold);self._event(0x0004,token=token);self.held=False
                # Let Unity consume button-up while the pointer is still on
                # the control. Moving away in the same frame loses clicks.
                if timing.overlap_release:
                    self.pointer_ready_at=self.clock()+timing.release
                    if index+2==len(plan) and plan[-1][0]=='move_pointer':
                        point=park_point(plan[-1][1])
                        if point is not None:
                            self.deferred_park=(token,point)
                            self.last_input_trace['deferred_pointer_return']=True
                        break
                if not timing.overlap_release or index+1<len(plan):
                    # Keep the pointer on the source until Unity consumes
                    # button-up. Only the first half of a targeted activation
                    # gets the longer pause, including on rapid timing.
                    paired_source = index == 0 and kind == 'click' and followup is not None
                    self.sleep(max(.16, timing.release) if paired_source else timing.release)
            self.last_input_trace['completed']=True
            if primitive is not None:
                self.last_gesture=(primitive,self.gesture_context(snapshot),timing.name)
                if self.timing==RAPID and primitive in getattr(self,'degraded_gestures',()):
                    self.degraded_gestures.discard(primitive)
        except Blocked as exc:
            if not down_sent:
                # A cancelled pre-press check has already moved the real pointer
                # onto the card. Leaving it there mutates hover/tooltips and can
                # hide hero rows or choice rails from every retry. A move-only
                # neutralization is safe; no button is ever pressed here. It is
                # skipped when we never moved (e.g. a human-held button), so a
                # human drag is never pulled to another coordinate.
                if hovered and token is not None and rect is not None and not snapshot['visual'].get('local_targeting_arrow'):
                    self._neutral(token,rect)
                raise InputNotSent(str(exc)) from exc
            raise
        finally:
            if self.held:
                # Release our own held button even after focus changes. Never
                # click another card/escape as a recovery policy.
                self._event(0x0010 if self.held=='right' else 0x0004);self.held=False
            self.last_timing=dict(profile=timing.name,elapsed_ms=(self.clock()-started)*1000)
