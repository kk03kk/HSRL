"""Archive observable live failures with evidence from the verified game client."""

from datetime import datetime
from pathlib import Path
import sys
import time

from .contracts import replace_file
from .execution_status import wait_code
from .runtime import save


class IncidentCapture:
    def __init__(self, out, backend, *, checkpoint=None, clock=time.monotonic):
        self.out = Path(out) / 'incidents'
        self.backend = backend
        self.checkpoint = checkpoint
        self.clock = clock
        self.recorded = set()
        self.block_since = None
        self.block_state = None

    def observe(self, reason, data, controller, *, blocked=False):
        """Known unsafe conditions are immediate. Normal waits get no captures."""
        if (controller.halted or reason in ('expired_unresolved_move', 'waiting_receipt_overdue_no_resend')
                or reason.startswith(('run time limit reached', 'game completed; unresolved input'))):
            kind = 'incomplete'
            if controller.halted:
                kind = 'halted'
            elif reason.startswith(('waiting_receipt', 'expired_unresolved')):
                kind = 'receipt'
            return self.record(kind, reason, data, controller)
        if reason=='choice_unsent_attempts_exhausted' or reason.startswith('37.2 public view: Unknown model card '):
            return self.record('blocked_choice' if reason=='choice_unsent_attempts_exhausted' else 'model_identity',
                               reason,data,controller)

        data = data or {}
        code = wait_code(reason)
        if (not blocked or data.get('phase') not in ('hero', 'recruit', 'choice')
                or code in ('focus_or_operator', 'not_decision_phase')
                or (not controller.pending and reason=='client combat playback has not reached server recruit; input paused')):
            self.block_state = self.block_since = None
            return None
        # A future choice may already be logged during combat. Keep the
        # evidence, but start a separate stall timer once it can be shown.
        interaction = data.get('interaction') or {}
        waiting = (data.get('phase') == 'choice' and not controller.pending
                   and interaction.get('display_state') == 'waiting'
                   and reason == 'server snapshot or visual playback is pending')
        state = (data.get('game_id'), data.get('turn'), data.get('phase'),
                 interaction.get('request_id'), waiting)
        now = self.clock()
        if state != self.block_state:
            self.block_state, self.block_since = state, now
        if now - self.block_since >= 12.0:
            return self.record('choice_playback_wait' if waiting else 'stalled',
                               reason, data, controller, dedupe_reason=False)
        return None

    def record(self, kind, reason, data=None, controller=None, *, error=None, dedupe_reason=True):
        data = data or {}
        decision = controller.pending[0] if controller and controller.pending else None
        request=(data.get('interaction') or {}).get('request_id')
        key = (kind, reason if dedupe_reason else None, data.get('game_id'), data.get('turn'),
               request if dedupe_reason or data.get('phase') == 'choice' else None,
               decision.action if decision else None, decision.stamp if decision else None)
        if key in self.recorded:
            return None
        self.recorded.add(key)
        timestamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        prefix = self.out / f'{timestamp}-{len(self.recorded):03d}-{kind}'
        info = dict(format='hsai.live-incident/v1', at=time.time(), kind=kind, reason=reason,
                    checkpoint_sha256=self.checkpoint, frame_source=None, screenshot=None,
                    client={field: data.get(field) for field in ('game_id', 'turn', 'phase', 'gold', 'log_position')},
                    request=dict(id=request,interaction=data.get('interaction'),
                        candidates=[{k:c.get(k) for k in ('entity_id','card_id','position')} for c in data.get('choices',())]),
                    pending=None if decision is None else dict(action=decision.action, stamp=decision.stamp,
                        kind=decision.binding.kind, source=decision.binding.source, target=decision.binding.target,
                        position=decision.binding.position), error=error)
        try:
            self.out.mkdir(parents=True, exist_ok=True)
            try:
                if self.backend is None:
                    raise RuntimeError('verified game window is not available')
                frame, window = self.backend.capture(park_pointer=False)
                info['window_token'] = window.token()
                source = 'verified_client'
            except Exception as exc:
                info['capture_error'] = f'{type(exc).__name__}: {exc}'
                frame = getattr(self.backend, 'last_captured_frame', None)
                captured_at = getattr(self.backend, 'last_capture_at', None)
                if frame is not None and captured_at is not None:
                    info['frame_age_seconds'] = max(0, time.time() - captured_at)
                source = 'last_verified_client_frame'
            if frame is not None:
                try:
                    image = prefix.with_suffix('.png')
                    temporary = image.with_suffix('.png.tmp')
                    frame.save(temporary, format='PNG')
                    replace_file(temporary, image)
                    info.update(screenshot=image.name, frame_source=source)
                except Exception as exc:
                    info['image_write_error'] = f'{type(exc).__name__}: {exc}'
            record = prefix.with_suffix('.json')
            save(record, info)
            return record
        except Exception as exc:
            print(f'Incident evidence could not be stored: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
            return None
