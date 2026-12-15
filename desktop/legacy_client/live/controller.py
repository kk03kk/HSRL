"""Single-flight model -> input -> causal receipt. No retry of uncertain input."""
from dataclasses import asdict,replace
from itertools import combinations
import copy
import os
import json
from pathlib import Path
import time
from .actions import bind_actions
from .action_profiles import PLAYER150, hsrl_can_freeze, shop_freeze_state
from .contracts import is_hero_draft,Blocked,HandGripUnavailable,InputNotSent,Binding,Decision,state_stamp,execution_stamp,replace_file,remove_file,compact_snapshot,digest
from .lifecycle import server_single_request
from .choice_ui import plain_discovery
from .verification import verify


DIRECT_MISS_GRACE = .40
DISCOVERY_MISS_GRACE = .25
DIRECT_IDLE_CONFIRM = .08
ACTION_RETRY_INTERVAL = .20


def board_order(snapshot):
    return tuple(card['entity_id'] for card in snapshot['client'].get('board', ()))


def activation_context(binding,snapshot):
    if binding.kind!='activate' or not binding.targets:
        return None
    return (snapshot['game_id'],snapshot['client'].get('turn'),binding.source,
            tuple(sorted(binding.targets)),board_order(snapshot))


def moved_order(order, source, position):
    if source not in order or type(position) is not int or not 0 <= position < len(order):
        return None
    changed = list(order)
    changed.pop(changed.index(source))
    changed.insert(position, source)
    return tuple(changed)


def crossed_pairs(before, after):
    ranks = {entity: index for index, entity in enumerate(after)}
    return {frozenset((left, right)) for left, right in combinations(before, 2) if ranks[left] > ranks[right]}


class Controller:
    def __init__(self,policy,geometry,backend,out,*,enable_input=False,clock=time.monotonic,timeout=12.,practical=False,recovery_timeout=120.,trace=None):
        self.policy=policy;self.geometry=geometry;self.backend=backend;self.out=Path(out)
        self.out.mkdir(parents=True,exist_ok=True);self.enable_input=enable_input
        self.clock=clock;self.timeout=timeout;self.pending=None;self.ended=None;self.halted=None
        self.practical=practical;self.turn_counts={}
        from .action_profiles import PEER_R1,PROFILES
        self.peer_round=getattr(policy, 'peer_round', False)
        self.action_profile=getattr(policy,'action_profile',PEER_R1 if self.peer_round else None)
        self.rules=PROFILES[self.action_profile]
        self.player150=self.action_profile in (PLAYER150, '37.2-hsrl')
        self.recurrent_policy=bool(getattr(policy,'fresh_match_only',False))
        self.recovery_timeout=max(timeout,recovery_timeout) if practical else timeout
        self.overdue=False
        self.target_sent=False
        self.confirm_sent=False
        self.branch_sent=False
        self.hero_reselected=False
        self.parents=[]
        self.unsent_retries=set()
        self.last_unsent_authorization=None
        self.same_unsent_count=0
        self.activation_misses={}
        self.candidate=None
        self.stage_candidate=None
        self.direct_dispatch=getattr(policy,'direct_dispatch',False)
        self.direct_released=None
        self.direct_idle=None
        self.direct_target=None
        self.action_retries={}
        self.trace=trace
        self.current_decision_id=None
        self.current_trace_stages=[]
        self.playback_release=None
        self.playback_retry_proof=None
        self.preview_idle=None
        # LockAll is an animated toggle.  In the archived 255790 game the
        # second press 1.39 s after the first reached the server, while a third
        # press only 0.94 s after the second was swallowed by the button
        # animation (no SendOption/Power root).  Keep a short local cooldown
        # after a Freeze dispatch instead of shortening every wait or blindly
        # resending uncertain input.
        self.freeze_cooldown_until=0.
        self.freeze_cooldown_key=None
        self.freeze_cooldown_noted=False
        self.freeze_cooldown_seconds=1.35
        # A gesture the client never submitted needs no 120 s of silence: the
        # client's own SendOption cursor proves it. Grace is deliberately far
        # above one frame/animation tick so a late submit can never be mistaken
        # for a swallowed click.
        self.unsent_grace=2.5
        # Check rejected submissions only when a later Options block repeats
        # the same authorization without an applicable root.
        self.rejected_grace=6.0
        # Identical gesture repeats: only a *confirmed applied* repeat is
        # suppressed (see _gesture_allowed), so a swallowed first click can
        # always be retried.
        self.repeat_window=3.0
        self.repeat_sensitive=frozenset(('move','choose','branch','target','end','freeze'))
        self.gesture_state={}
        self.pending_gesture_key=None
        # Match the frozen training/eval decode contract exactly:
        # max 80 actions per turn, at most 5 moves, repeat limit 2 and no
        # immediate inverse move.  Only applied actions are counted; a
        # cancelled pre-press gesture never consumes a slot.
        self.move_history={}
        self.charged_transactions={}
        state_file=self.out/'controller-state.json'
        if enable_input and practical and state_file.exists():
            state=json.loads(state_file.read_text(encoding='utf8'))
            self.ended=tuple(state['ended']) if state.get('ended') else None
            self.turn_counts={tuple(row['turn']):row['counts'] for row in state.get('turn_counts',[])}
            self.move_history={tuple(row['turn']):row for row in state.get('move_history',[])}
            self.charged_transactions={tuple(row['turn']):set(row['keys']) for row in state.get('charged_transactions',[])}
        if enable_input and (self.out/'inflight.json').exists():
            raw=json.loads((self.out/'inflight.json').read_text(encoding='utf-8'))
            decision=raw['decision'];b=decision['binding'];b['targets']=tuple(b.get('targets',()))
            b['branches']=tuple((r[0],r[1],r[2],tuple(r[3])) for r in b.get('branches',()))
            decision['binding']=Binding(**b)
            self.pending=(Decision(**decision),raw['before'],clock())
            self.target_sent=raw.get('target_sent',False)
            self.confirm_sent=raw.get('confirm_sent',False)
            self.branch_sent=raw.get('branch_sent',False)
            self.hero_reselected=raw.get('hero_reselected',False)
            if raw.get('delivery_unknown'):self.halted='input interrupted; delivery unknown'
            self.parents=raw.get('parents',[])
            for parent in self.parents:
                parent.pop('trace_id', None)
                parent.pop('trace_stages', None)
            if hasattr(policy,'sha') and any(row.get('checkpoint_sha256')!=policy.sha
                    for row in [decision]+[parent['decision'] for parent in self.parents]):
                raise Blocked('unresolved input belongs to a different policy; resume its pinned checkpoint before continuation')
    #: 需要进对局记录（trace/events.jsonl）的桥接事件。
    #: 只收"重试/阻断/分支/回执"这类低频率、对还原因果必需的事件；
    #: ``status`` / ``model_decision`` / ``decision_reused`` / ``input_stage`` /
    #: ``native_input_trace`` 等高频诊断留在 live-state/events.jsonl，不进本局记录。
    TRACE_EVENTS=frozenset((
        'suspend_for_server_choice','confirm_model_choice','model_target','model_branch',
        'model_prospective_target','cancelled_before_press','retried_unsent_input',
        'expired_unsent_input','expired_unresolved_move','expired_unverified_purchase','retired_externally_resolved_play',
        'retired_externally_resolved_activation','retired_activation_swap',
        'expired_closed_turn_input',
        'retired_externally_resolved_choice','reselect_unsubmitted_hero',
        'duplicate_gesture_suppressed','waiting_control_settle','activation_temporarily_unavailable','halted'))
    def event(self,kind,**data):
        with (self.out/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(at=time.time(),event=kind,**data),ensure_ascii=False)+'\n')
            # Inflight state is independently fsynced before any gesture.
            # Diagnostic records need process-visible ordering, not a disk
            # barrier per mouse stage, model inference or status update.
            if kind not in ('status','model_decision','decision_reused','input_stage',
                            'native_input_trace','input_timing','model_prospective_target'):
                f.flush();os.fsync(f.fileno())
        if self.trace is not None and kind in self.TRACE_EVENTS:
            try:self.trace.note(kind,**data)
            except Exception:self.trace=None
    def persist(self):
        if not self.enable_input:return
        d,before,_=self.pending
        path=self.out/'inflight.json';tmp=path.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8') as f:
            json.dump(dict(decision=asdict(d),before=before,target_sent=self.target_sent,confirm_sent=self.confirm_sent,branch_sent=self.branch_sent,
                           hero_reselected=self.hero_reselected,parents=self.parents,
                           delivery_unknown=self.halted=='input interrupted; delivery unknown'),f,ensure_ascii=False)
            f.flush();os.fsync(f.fileno())
        replace_file(tmp,path)
    def clear(self):
        self.overdue=False
        if self.recurrent_policy:self.candidate=None
        self.playback_release=None
        self.playback_retry_proof=None
        self.preview_idle=None
        self.direct_released=None
        self.direct_idle=None
        self.direct_target=None
        self.stage_candidate=None
        self.pending_gesture_key=None
        self.pending=None;self.target_sent=False;self.confirm_sent=False;self.branch_sent=False
        self.hero_reselected=False
        if self.parents:
            raw=self.parents.pop();decision=raw['decision'];b=decision['binding']
            self.current_decision_id=raw.get('trace_id')
            self.current_trace_stages=raw.get('trace_stages',[])
            b['targets']=tuple(b.get('targets',()))
            b['branches']=tuple((r[0],r[1],r[2],tuple(r[3])) for r in b.get('branches',()))
            decision['binding']=Binding(**b)
            self.pending=(Decision(**decision),raw['before'],self.clock())
            if self.recurrent_policy:
                self.policy.restore_parent(self.pending[0])
            self.target_sent=raw['target_sent'];self.branch_sent=raw['branch_sent'];self.confirm_sent=raw['confirm_sent']
            self.hero_reselected=raw.get('hero_reselected',False)
            self.persist();return
        if self.enable_input:remove_file(self.out/'inflight.json')
    def _save_state(self):
        if not self.enable_input or not self.practical:return
        from .runtime import save
        self.turn_counts=dict(list(self.turn_counts.items())[-4:])
        self.move_history=dict(list(self.move_history.items())[-4:])
        self.charged_transactions={k:v for k,v in self.charged_transactions.items() if k in self.turn_counts}
        save(self.out/'controller-state.json',dict(ended=self.ended,
            turn_counts=[dict(turn=list(k),counts=v) for k,v in self.turn_counts.items()],
            move_history=[dict(v,turn=list(k)) for k,v in self.move_history.items()],
            charged_transactions=[dict(turn=list(k),keys=sorted(v)) for k,v in self.charged_transactions.items()]))
    def _history(self,turn):
        return self.move_history.setdefault(turn,dict(last_action=None,counts={}))
    def _note_action(self,turn,action,*,steps=1):
        history=self._history(turn)
        history['last_action']=int(action)
        if 286<=int(action)<335:
            action=int(action)
            history['counts'][str(action)]=history['counts'].get(str(action),0)+1
        counts=self.turn_counts.setdefault(turn,dict(actions=0,moves=0))
        counts['actions']+=steps
        if action == 2: counts['freezes'] = counts.get('freezes', 0) + 1
        if 286<=int(action)<335:counts['moves']+=1
    def _guarded_bindings(self,snapshot,bindings,*,turn_key=None):
        """Match this checkpoint family before model sampling."""
        turn=turn_key or (snapshot['game_id'],snapshot['client'].get('turn'))
        history=self._history(turn)
        counts=self.turn_counts.get(turn,dict(actions=0,moves=0))
        end=tuple(b for b in bindings if b.kind=='end')
        if counts['actions'] >= self.rules.actions and end:
            return end
        last=history.get('last_action');counts_by_action=history.get('counts',{})
        cap=counts.get('moves',0) >= self.rules.moves
        order=board_order(snapshot)
        prior=tuple(map(tuple,history.get('confirmed_orders',()))) if self.player150 else ()
        if prior and prior[-1]!=order:
            prior=()
        crossed=set().union(*(crossed_pairs(a,b) for a,b in zip(prior,prior[1:])))
        inverse=None
        if isinstance(last,int) and 286<=last<335:
            src=(last-286)//7;dst=(last-286)%7
            if src!=dst:inverse=286+dst*7+src
        out=[]
        for binding in bindings:
            action=int(binding.action)
            if action==2 and self.action_profile=='37.2-hsrl' and snapshot['client'].get('freeze_submitted_this_turn'):
                continue
            if action==2 and self.rules.freezes is not None and counts.get('freezes',0)>=self.rules.freezes:
                continue
            if (action==2 and self.action_profile=='37.2-hsrl'
                    and not hsrl_can_freeze(snapshot['client'].get('shop',()),history.get('freeze_before',()))):
                continue
            if not 286<=action<335:
                out.append(binding);continue
            if cap or action==inverse or (self.rules.repeat_move is not None and
                    counts_by_action.get(str(action),0)>=self.rules.repeat_move):
                continue
            if prior and (proposed:=moved_order(order,binding.source,binding.position)) is not None:
                if proposed in prior:
                    continue
                pairs=crossed_pairs(order,proposed)
                if len(pairs)==1 and pairs<=crossed:
                    continue
            out.append(binding)
        return tuple(out)

    @staticmethod
    def _transaction_steps(binding,target_sent,branch_sent):
        # A prospective target costs one model decision even with a single gesture.
        # Native training counts that policy choice separately from Play.
        prospective=bool(binding.targets and binding.target is not None and not target_sent)
        return 1+int(bool(branch_sent))+int(bool(target_sent) or prospective)

    @staticmethod
    def _charge_key(decision,before):
        return digest([decision.stamp,decision.action,before['client'].get('log_position')])

    def _charge_receipt(self,key,decision,before):
        if not (self.player150 or self.recurrent_policy):
            self._note_action(key,decision.action)
            return
        charged=self.charged_transactions.setdefault(key,set())
        charge=self._charge_key(decision,before)
        if charge not in charged:
            steps=self._transaction_steps(decision.binding,self.target_sent,self.branch_sent)
            self._note_action(key,decision.action,steps=steps)
            binding=decision.binding
            if self.action_profile=='37.2-hsrl':
                history=self._history(key)
                if binding.kind=='freeze':
                    history['freeze_before']=shop_freeze_state(before['client']['shop'])
                else:
                    history.pop('freeze_before',None)
            if binding.kind=='move':
                order=board_order(before)
                result=moved_order(order,binding.source,binding.position)
                if result is not None:
                    history=self._history(key)
                    prior=history.get('confirmed_orders',[])
                    if not prior or tuple(prior[-1])!=order:
                        prior=[list(order)]
                    history['confirmed_orders']=[*prior,list(result)][-4:]
            charged.add(charge)

    def _used_actions(self,data):
        turn=(data['game_id'],data.get('turn'))
        spent=self.turn_counts.get(turn,{}).get('actions',0)
        if self.pending:
            d,before,_=self.pending
            if ((d.game_id,before['client'].get('turn'))==turn and
                    self._charge_key(d,before) not in self.charged_transactions.get(turn,())):
                spent+=self._transaction_steps(d.binding,self.target_sent,self.branch_sent)
        for parent in self.parents:
            before=parent['before']
            if (before['game_id'],before['client'].get('turn'))==turn:
                spent+=self._transaction_steps(Binding(**parent['decision']['binding']),
                                                parent['target_sent'],parent['branch_sent'])
        return spent

    def remaining_actions(self,data,*,reserved=0):
        return max(0,self.rules.actions-self._used_actions(data)-reserved)

    def budget_expired(self,data):
        from .lifecycle import owned_selection
        # In-flight transactions can still need UI evidence before their owned
        # target/branch choices appear in the projected frame.
        if self.action_profile == '37.2-hsrl' and (self.pending is not None or owned_selection(data)):
            return False
        return (self.player150 or self.recurrent_policy) and self.remaining_actions(data)==0

    def _policy_snapshot(self,snapshot,*,reserved=0):
        if not (self.player150 or self.recurrent_policy):return snapshot
        turn=(snapshot['client']['game_id'],snapshot['client'].get('turn'))
        used = self._used_actions(snapshot['client']) + reserved
        freezes = max(self.turn_counts.get(turn,{}).get('freezes',0),
                      int(bool(snapshot['client'].get('freeze_submitted_this_turn'))))
        return dict(snapshot,action_cap=self.rules.actions,used_actions=used,
                    remaining_actions=max(0,self.rules.actions-used),
                    freeze_presses=freezes)
    def _fresh(self,snapshot,before_send,binding=None):
        if self.enable_input and self.practical and snapshot.get('comparison')=='semantic-v1' and before_send is None:
            raise Blocked('semantic runtime requires a pre-dispatch admission guard')
        if before_send:
            fresh=before_send.check_action(snapshot,binding) if hasattr(before_send,'check_action') else before_send(snapshot)
            if (not fresh.get('visual',{}).get('admitted_stamp')
                    and execution_stamp(fresh)!=execution_stamp(snapshot)):
                raise Blocked('executable state changed before interaction continuation')
            if (binding and binding.kind=='freeze' and self.action_profile=='37.2-hsrl'
                    and shop_freeze_state(snapshot['client']['shop'])!=shop_freeze_state(fresh['client']['shop'])):
                raise Blocked('shop freeze state changed before pressing the toggle')
            if fresh.get('visual',{}).get('window_token')!=snapshot.get('visual',{}).get('window_token'):
                raise Blocked('window changed before interaction continuation')
            if (self.enable_input and self.practical and snapshot.get('comparison')=='semantic-v1'
                    and not fresh.get('visual',{}).get('admitted')):
                raise Blocked('two-frame action admission is missing')
            return fresh
        return snapshot
    def _execute(self,plan,snapshot,*,rollback=None,flags=None,stage_trace_id=None):
        trace_id=stage_trace_id or self.current_decision_id
        self.event('input_stage',game_id=snapshot['game_id'],plan=plan,
                   log_position=snapshot['client'].get('log_position'),
                   playback_task_list=snapshot.get('playback_task_list'),
                   visual_evidence=snapshot.get('visual',{}).get('dispatch_evidence'),
                   early_choice=snapshot.get('visual',{}).get('early_choice_hit'))
        status='sent';error=None;outcome=None
        physical=False
        try:
            if (self.pending and plan and plan[0][0]=='drag'
                    and self.pending[0].binding.branches):
                # A Choose One drag only opens another transaction stage.
                # Keep the previously validated gesture dwell for that opening.
                native={**snapshot,'visual':{**snapshot['visual'],'multipart_drag':True}}
            else:
                native=snapshot
            if self.pending and not self.target_sent:
                activation=activation_context(self.pending[0].binding,snapshot)
                if activation is not None and self.activation_misses.get(activation,0)>=1:
                    native={**native,'visual':{**native['visual'],'activation_retry':True}}
            self.backend.execute(plan,native)
            physical=True
            if snapshot['visual'].get('direct_dispatch') and self.pending and rollback is None:
                self.direct_released=self.clock()
            if (self.pending and snapshot.get('fast_playback_retry') and trace_id==self.current_decision_id
                    and self.pending[0].binding.kind in ('refresh','play')):
                self.playback_release=self.clock()
            if getattr(self.backend,'last_timing',None):self.event('input_timing',**self.backend.last_timing)
        except InputNotSent as exc:
            status='cancelled_before_press';outcome='not_pressed';error=str(exc)
            self.event('cancelled_before_press',game_id=snapshot['game_id'],reason=error,
                       request_id=(snapshot['client'].get('interaction') or {}).get('request_id'))
            if rollback:
                self.pending=rollback;self.target_sent,self.confirm_sent,self.branch_sent=flags;self.persist()
            else:self.clear()
            raise
        except BaseException as exc:
            status='delivery_unknown';error=type(exc).__name__+': '+str(exc)
            self.halted='input interrupted; delivery unknown';self.persist();self.event('halted',reason=self.halted);raise
        finally:
            if stage_trace_id and stage_trace_id not in self.current_trace_stages and (physical or status=='delivery_unknown'):
                self.current_trace_stages.append(stage_trace_id)
            if getattr(self.backend,'last_input_trace',None):self.event('native_input_trace',**self.backend.last_input_trace)
            if self.trace is not None and trace_id:
                try:self.trace.execution(trace_id,snapshot=snapshot,plan=plan,status=status,error=error,
                    timing=getattr(self.backend,'last_timing',None),
                    native_trace=getattr(self.backend,'last_input_trace',None),outcome=outcome,
                    physical=physical or status=='delivery_unknown')
                except Exception:self.trace=None
    def needs_ui(self,data):
        if not self.pending:return False
        if self.halted=='input interrupted; delivery unknown':return False
        from .lifecycle import continuations
        steps=continuations(self.pending[0].binding,data,confirm_sent=self.confirm_sent,
            target_sent=self.target_sent,branch_sent=self.branch_sent)
        retry_target=(self.direct_target is not None and self.target_retry_due()
                      and self.direct_no_submission(data,self.direct_target[1]['client'],
                                                    self.pending[0].binding.source))
        return bool(retry_target or self.awaiting_drag_target(data)
                    or steps and (not self.budget_expired(data) or 'selection_confirmation' in steps))

    def awaiting_drag_target(self,data):
        if not self.pending or self.target_sent or self.direct_released is None:
            return False
        root,before,_=self.pending
        b=root.binding
        return (b.kind in ('hero_power','play','activate') and b.target is not None and b.target in b.targets
                and self.clock()-self.direct_released>=DIRECT_MISS_GRACE
                and self.direct_no_submission(data,before['client'],b.source))
    def waiting_for_reconnect_turn(self,snapshot):
        if not self.pending or self.recurrent_policy:return False
        decision,before,_=self.pending
        old=before['client'];new=snapshot['client']
        if (decision.game_id==snapshot['game_id'] or not new.get('reconnected_setup')
                or not old.get('network_match') or old['network_match']!=new.get('network_match')):
            return False
        if new.get('local_player_id') is None or not new.get('build'):
            return True
        if (old.get('local_player_id') is None or old['local_player_id']!=new.get('local_player_id')
                or not old.get('build') or old['build']!=new.get('build')):
            return False
        if (isinstance(old.get('turn'),int) and isinstance(new.get('turn'),int)
                and new['turn']>old['turn'] and new.get('phase')=='recruit' and new.get('ready')
                and not new.get('options_pending') and new.get('client_task_list') is None
                and snapshot.get('recovery_options_turn')==new['turn']
                and (snapshot.get('recovery_options_position') or 0)>0 and not new.get('warnings')):
            self.retire_stale_inflight(snapshot,reconnect=True)
        return True

    def retire_stale_inflight(self,snapshot,*,reconnect=False):
        """A ledger restored from a previous run cannot outlive its turn.

        ``inflight.json`` exists so a restart inside the *same* turn never
        resubmits an uncertain gesture. When the restored intent belongs to an
        earlier turn (or another game), its effect window is over: keeping it
        would make every later attach wait 120 s and halt on the same dead
        ledger (seen at 14:36 and again on the 14:52 attach). Archive it as
        unresolved — never as success — and let this run start clean.
        """
        if not self.pending:return False
        d,before,_=self.pending;new=snapshot['client']
        if reconnect:reason='confirmed same match, new recruit turn after reconnect; prior outcome unknown'
        elif d.game_id!=snapshot.get('game_id'):reason='different game'
        elif isinstance(new.get('turn'),int) and isinstance(before['client'].get('turn'),int) \
                and new['turn']>before['client']['turn']:
            if self.practical and verify(d,before,snapshot,require_playback=False,allow_options_boundary=True)=='applied':
                self.poll_pending(snapshot)
                self.event('reconciled_restored_input',game_id=d.game_id,action=d.action,
                           source=d.binding.source,automatic_resend=False)
                return not self.pending
            reason='turn advanced while unattended'
        else:return False
        from .runtime import save
        archive=self.out/'retired-stale'/(digest(asdict(d))+'.json')
        if not archive.exists():
            save(archive,dict(decision=asdict(d),before=before,parents=self.parents,reason=reason,
                outcome=('previous_turn_outcome_unknown_after_reconnect_no_resend' if reconnect
                         else 'restored_ledger_expired_before_any_input_no_resend')))
        self.event('retired_stale_inflight',game_id=d.game_id,action=d.action,reason=reason,archive=str(archive))
        self.parents=[];self.halted=None;self.clear();return True
    def can_recheck_playback_retry(self,snapshot):
        if (not self.pending or self.playback_release is None or self.halted or self.parents
                or self.target_sent or self.confirm_sent or self.branch_sent):
            return False
        decision,before,_=self.pending
        previous,current=before['client'],snapshot['client']
        cutoff=previous.get('log_position') or 0
        boundary=current.get('client_playback_position') or 0
        submission=current.get('client_submission_position')
        return (decision.binding.kind in ('refresh','play') and decision.binding.target is None
                and decision.binding.sub_option_id is None and not decision.binding.targets
                and not decision.binding.branches and before.get('playback_task_list') is not None
                and snapshot.get('game_id')==before.get('game_id')
                and current.get('local_player_id')==previous.get('local_player_id')
                and current.get('turn')==previous.get('turn') and current.get('phase')=='recruit'
                and current.get('gold')==previous.get('gold')
                and current.get('tavern_tier')==previous.get('tavern_tier')
                and current.get('ready') and not current.get('warnings') and not current.get('options_pending')
                and current.get('client_task_list') is None and not current.get('interaction')
                and not current.get('choices') and submission is not None
                and submission==previous.get('client_submission_position')
                and submission<cutoff<boundary<=(current.get('log_position') or 0)
                and not any(r.get('source')==decision.binding.source and (r.get('log_position') or 0)>cutoff
                            for r in current.get('resolutions',())))

    def retry_after_playback(self,snapshot):
        """Retire a missed speculative input after two matching post-playback polls."""
        if not self.can_recheck_playback_retry(snapshot):
            self.playback_retry_proof=None
            return False
        decision,before,_=self.pending
        try:
            stamp=execution_stamp(snapshot)
            authorized=stamp==execution_stamp(before) and decision.binding in bind_actions(snapshot)
        except Blocked:
            authorized=False
        if not authorized:
            self.playback_retry_proof=None
            return False
        boundary=snapshot['client']['client_playback_position']
        proof=(stamp,boundary)
        now=self.clock()
        if self.playback_retry_proof is None or self.playback_retry_proof[0]!=proof:
            self.playback_retry_proof=(proof,now)
            return False
        if now-self.playback_retry_proof[1]<.12 or now-self.playback_release<.25:
            return False
        return self.unsent_reconciliation(snapshot,playback_verified=True)

    def unresolved_minion_preview(self,decision,before,snapshot):
        binding=decision.binding
        if (not binding.targets or binding.target is not None
                or snapshot['client'].get('turn')!=before['client'].get('turn')):
            return False
        minion_play=binding.kind=='play' and any(c['entity_id']==binding.source and c['card_type']=='MINION'
                                                for c in before['client'].get('hand',()))
        if not minion_play and binding.kind!='activate' and not (self.direct_dispatch and binding.kind=='hero_power'):
            return False
        # A local battlecry preview produces no SendOption until the target
        # click. A raw log poll cannot tell it apart from a swallowed drag.
        visual=snapshot.get('visual') or {}
        observed=visual.get('observed_at')
        if 'local_targeting_arrow' not in visual or not isinstance(observed,(int,float)):
            return True
        if visual['local_targeting_arrow']:
            self.preview_idle=None
            return True
        if self.preview_idle is None or self.preview_idle[0]!=decision.stamp:
            self.preview_idle=(decision.stamp,observed)
            return True
        return observed-self.preview_idle[1]<.10

    @staticmethod
    def direct_action_key(binding,snapshot):
        data=snapshot['client']
        if binding.kind=='play' and binding.targets and any(
                c['entity_id']==binding.source and c.get('card_type')=='MINION' for c in data.get('hand',())):
            # Battlecry targets are scored after insertion. Back off the root
            # drag as well when the completed two-step gesture was swallowed.
            binding=replace(binding,target=None)
        # Ignore unrelated log/image churn. A real change to local slots,
        # resources, the request, or this binding enables another model choice.
        rows=tuple(tuple((c['entity_id'],c.get('position')) for c in data.get(z, ()))
                   for z in ('hand','board','shop','choices'))
        return (snapshot['game_id'],data.get('turn'),replace(binding,option_id=None),rows,data.get('gold'),
                (data.get('interaction') or {}).get('request_id'))

    def wait_before_retry(self,binding,snapshot):
        key=self.direct_action_key(binding,snapshot)
        delay = max(.65, ACTION_RETRY_INTERVAL) if activation_context(binding,snapshot) else ACTION_RETRY_INTERVAL
        self.action_retries[key]=self.clock()+delay

    @staticmethod
    def direct_no_submission(new,old,source):
        cutoff=old.get('log_position')
        submitted=new.get('client_submission_position')
        first_after_restore=(submitted is None and 'client_submission_position' in new and
                             'client_submission_position' in old and old['client_submission_position'] is None
                             and old.get('reconnected_setup') and old['reconnected_setup']==new.get('reconnected_setup')
                             and old.get('network_match') and old['network_match']==new.get('network_match'))
        return (isinstance(cutoff,int) and (first_after_restore or isinstance(submitted,int)
                and submitted==old.get('client_submission_position') and submitted<=cutoff)
                and (new.get('log_position') or 0)>=cutoff
                and all(new.get(k)==old.get(k) for k in ('game_id','turn','local_player_id','gold'))
                and new.get('ready') and not new.get('warnings') and not new.get('options_pending')
                and new.get('client_task_list') is None
                and not any((r.get('log_position') or 0)>cutoff for r in new.get('resolutions',())
                            if r.get('source')==source))

    @staticmethod
    def choice_no_submission(new,old,binding):
        # The ordinary Options list and task list are suspended while the
        # independent server Discover request is active.
        request=server_single_request(new)
        cutoff=old.get('log_position')
        market=old.get('timewarp_menu')
        if market:
            def quotes(data):
                return tuple((c['tags'].get('BACON_TIMEWARPED'),c['tags'].get('COST')) for c in data.get('choices',()))
            if (new.get('gold')!=old.get('gold') or quotes(new)!=quotes(old)
                    or str(binding.choice_id) in new.get('market_debits',{})):
                return False
        elif not (plain_discovery(old) and plain_discovery(new)):
            return False
        return (request is not None
                and request==server_single_request(old) and request[1]==binding.choice_id
                and binding.source in {entity for entity,_ in request[3]}
                and all(new.get(k)==old.get(k) for k in ('game_id','turn'))
                and type(cutoff) is int and (new.get('log_position') or 0)>=cutoff
                and new.get('client_submission_position')==old.get('client_submission_position')
                and (new.get('client_submission_position') or 0)<=cutoff
                and str(binding.choice_id) not in new.get('choice_sends',{})
                and not any(r.get('block_type')==f'CHOICE:{binding.choice_id}'
                            and (r.get('log_position') or 0)>cutoff for r in new.get('resolutions',())))

    @staticmethod
    def direct_choice_key(snapshot):
        data=snapshot['client']
        if not (plain_discovery(data) or data.get('timewarp_menu')) or (request:=server_single_request(data)) is None:
            return None
        return (snapshot['game_id'],data.get('turn'),request[0],request[1])

    def wrong_direct_submission(self,decision,before,after):
        if self.direct_released is None:
            return False
        binding=decision.binding
        old=before['client']
        new=after['client']
        cutoff=old.get('log_position') or 0
        if binding.kind=='choose':
            submission=new.get('choice_sends',{}).get(str(binding.choice_id))
            return bool(submission and submission[1]>cutoff and submission[0]!=binding.source)
        # One poll can read both the input we sent and a later manual input.
        # The first same-seat submission after our press is the only candidate
        # for this gesture. A later submission cannot change its clicked card.
        latest=new.get('client_submission_position') or 0
        candidates=after.get('recovery_submissions') or (after.get('recovery_submission'),)
        submission=next((s for s in candidates if s and s['owner']==old.get('local_player_id')
                         and cutoff<s['log_position']<=latest),None)
        if not submission:
            return False
        if binding.kind in ('buy','sell'):
            # The protocol source is the drag control. The target is the card.
            return submission['option_id']!=binding.option_id or submission['target']!=binding.source
        if submission['source']!=binding.source:
            return True
        return binding.kind!='magnetize' and binding.target is not None and submission['target']!=binding.target

    def reconcile_activation_swap(self,decision,before,after,started):
        """Retire a proved adjacent swap, never credit it as an activation."""
        b=decision.binding
        old,new=before['client'],after['client']
        if (b.kind!='activate' or b.target is None or b.target not in b.targets or not self.direct_dispatch
                or self.parents or self.recurrent_policy or not self.practical
                or before['game_id']!=after['game_id'] or old.get('turn')!=new.get('turn')
                or old.get('local_player_id') is None or old['local_player_id']!=new.get('local_player_id')):
            return None
        order=board_order(before)
        if b.source not in order or b.target not in order:return None
        a,t=order.index(b.source),order.index(b.target)
        if abs(a-t)!=1:return None
        cutoff=old.get('log_position') or 0
        latest=new.get('client_submission_position') or 0
        sends=[s for s in after.get('recovery_submissions',()) if s['owner']==old['local_player_id']
               and cutoff<s['log_position']<=latest]
        if len(sends)!=1:return None
        send=sends[0]
        if (send['log_position']!=latest or send.get('source') not in (b.source,b.target)
                or send.get('target')!=0 or send.get('sub_option_id')!=-1
                or send.get('position')!=(a if send['source']==b.target else t)+1
                or not any(o.get('id')==send.get('option_id') and o.get('entity')==send['source']
                           and o.get('error')=='NONE' and not o.get('targets') for o in before.get('options',()))):
            return None
        path=self.out/'activation-swaps'/(digest(before['game_id'])+'.json')
        if path.exists():return None
        expected=moved_order(order,b.target,a)
        proof=next((r for r in new.get('resolutions',()) if r.get('complete') and r.get('kind')=='reorder'
                    and r.get('scope')=='board' and r.get('block_type')=='MOVE_MINION'
                    and r.get('source')==send['source'] and r.get('submission')==send
                    and latest<r['started_at_log_position']<=r['log_position']
                    and tuple(m['entity_id'] for m in (r.get('post_state') or {}).get('board',()))==expected),None)
        if (not proof or board_order(after)!=expected or new.get('gold')!=old.get('gold')
                or not new.get('ready') or new.get('phase')!='recruit' or new.get('warnings')
                or new.get('options_pending') or new.get('client_task_list') is not None
                or (after.get('recovery_options_position') or 0)<=proof['log_position']):
            return 'waiting_receipt' if self.clock()-started<self.timeout else None
        from .runtime import save
        path.parent.mkdir(exist_ok=True)
        save(path,dict(decision=asdict(decision),submission=send,receipt_position=proof['log_position'],
                       before=order,after=expected,intended_action_applied=False))
        self.event('retired_activation_swap',decision_id=self.current_decision_id,source=b.source,target=b.target,
                   submission_position=latest,
                   receipt_position=proof['log_position'],model_choice_applied=False,archive=str(path))
        if self.trace and self.current_decision_id:
            self.trace.execution(self.current_decision_id,snapshot=before,plan=[],status='failed',
                                 outcome='activation_swapped',after=new)
        self.candidate=None
        self.activation_misses[activation_context(b,after)]=1
        self.clear()
        return 'reconciled_activation_swap'

    def reconcile_wrong_purchase(self,decision,before,after,started):
        """Resume once from a proved purchase of a different tavern entity."""
        b=decision.binding
        old,new=before['client'],after['client']
        if (b.kind!='buy' or self.parents or self.recurrent_policy or not self.practical
                or before['game_id']!=after['game_id'] or old.get('turn')!=new.get('turn')
                or old.get('local_player_id') is None or old['local_player_id']!=new.get('local_player_id')):
            return None
        cutoff=old.get('log_position') or 0
        sends=[s for s in after.get('recovery_submissions',()) if s['owner']==old['local_player_id']
               and cutoff<s['log_position']<=(new.get('client_submission_position') or 0)]
        if len(sends)!=1:return None
        send=sends[0]; actual=send['target']
        if (actual==b.source or actual not in {c['entity_id'] for c in old['shop']} or not any(
                o.get('id')==send['option_id'] and o.get('entity')==send['source'] and o.get('error')=='NONE'
                and actual in o.get('targets',()) for o in before.get('options',()))):
            return None
        path=self.out/'wrong-purchases'/(digest(before['game_id'])+'.json')
        if path.exists():return None
        proof=next((r for r in new.get('resolutions',()) if r.get('complete') and r.get('kind')=='buy'
                    and r.get('source')==actual and r.get('submission')==send
                    and any(tuple(z)==(actual,'PLAY','HAND') for z in r.get('zone_transitions',()))),None)
        if (proof is None or not new.get('ready') or new.get('phase')!='recruit' or new.get('warnings')
                or new.get('options_pending') or new.get('client_task_list') is not None
                or (after.get('recovery_options_position') or 0)<=send['log_position']):
            return 'waiting_receipt' if self.clock()-started<self.timeout else None
        from .runtime import save
        path.parent.mkdir(exist_ok=True)
        save(path,dict(decision=asdict(decision),actual=actual,submission=send,receipt_position=proof['log_position'],
                       intended_action_applied=False))
        self.event('retired_wrong_purchase',requested=b.source,actual=actual,model_choice_applied=False,archive=str(path))
        if self.trace and self.current_decision_id:
            self.trace.execution(self.current_decision_id,snapshot=before,plan=[],status='failed',
                                 outcome='wrong_entity',after=new)
        self.clear()
        return 'reconciled_wrong_purchase'

    def reconcile_other_hand_play(self,decision,before,after,started):
        """A different card resolved while the requested card remained in hand."""
        b=decision.binding
        old,new=before['client'],after['client']
        if (not self.direct_dispatch or self.recurrent_policy or self.parents or b.kind!='play'
                or before['game_id']!=after['game_id'] or old.get('turn')!=new.get('turn')
                or old.get('local_player_id') is None or old['local_player_id']!=new.get('local_player_id')):
            return None
        cutoff=old.get('log_position') or 0
        sends=[s for s in after.get('recovery_submissions',()) if s['owner']==old['local_player_id']
               and cutoff<s['log_position']<=(new.get('client_submission_position') or 0)]
        if len(sends)!=1:return None
        send=sends[0]
        actual=send['source']
        old_hand={c['entity_id'] for c in old.get('hand',())}
        if (b.source not in old_hand or actual not in old_hand or actual==b.source
                or b.source not in {c['entity_id'] for c in new.get('hand',())}):
            return None
        roots=[r for r in new.get('resolutions',()) if (r.get('log_position') or 0)>cutoff]
        if any(r.get('source')==b.source for r in roots):return None
        root=next((r for r in roots if r.get('source')==actual and r.get('kind')=='play'
                   and r.get('submission')==send and (r.get('complete') or r.get('closed_by')=='next_options')
                   and any(e==actual and a=='HAND' and z!='HAND' for e,a,z in r.get('zone_transitions',()))),None)
        if (root is None or actual in {c['entity_id'] for c in new.get('hand',())}
                or (after.get('recovery_options_position') or 0)<=send['log_position']
                or new.get('phase')!='recruit' or not new.get('ready') or new.get('warnings')
                or new.get('options_pending') or new.get('client_task_list') is not None
                or new.get('choices') or new.get('interaction')):
            return 'waiting_receipt' if self.clock()-started<self.recovery_timeout else None
        from .runtime import save
        archive=self.out/'other-hand-plays'/(digest(asdict(decision))+'.json')
        save(archive,dict(decision=asdict(decision),submission=send,receipt_position=root['log_position'],
                          actual=actual,model_choice_applied=False))
        self.event('retired_other_hand_play',requested=b.source,actual=actual,archive=str(archive),
                   model_choice_applied=False)
        if self.trace and self.current_decision_id:
            self.trace.execution(self.current_decision_id,snapshot=before,plan=[],status='failed',
                                 outcome='wrong_entity',after=new)
        self.candidate=None
        self.clear()
        return 'externally_reconciled'

    def direct_miss_candidate(self,data):
        if (not self.pending or self.direct_released is None or self.halted
                or self.target_sent and not (self.direct_target and self.target_retry_due())
                or self.confirm_sent or self.branch_sent):
            return False
        decision,before,_=self.pending
        # Only a server-owned single pick has an independent request + SendChoices
        # ledger. Drags, paired targets, and the currency market keep their grace.
        pick=decision.binding.kind=='choose' and plain_discovery(before['client'])
        if self.clock()-self.direct_released<(DISCOVERY_MISS_GRACE if pick else DIRECT_MISS_GRACE):
            return False
        if decision.binding.kind=='choose' and self.direct_choice_key(before):
            return self.choice_no_submission(data,before['client'],decision.binding)
        if pick:return False
        return self.direct_no_submission(data,before['client'],decision.binding.source)

    def recover_direct_miss(self,snapshot):
        if not self.direct_miss_candidate(snapshot['client']):
            self.direct_idle=None
            return False
        decision,before,_=self.pending
        if self.target_sent and (snapshot.get('visual',{}).get('local_targeting_arrow') is not False
                or snapshot['client'].get('interaction') or snapshot['client'].get('choices')):
            self.direct_idle=None
            return False
        if self.unresolved_minion_preview(decision,before,snapshot):
            return False
        if self.awaiting_drag_target(snapshot['client']) and snapshot.get('visual',{}).get('local_targeting_arrow'):
            return False
        choice_key=self.direct_choice_key(before) if decision.binding.kind=='choose' else None
        stamp=server_single_request(snapshot['client']) if choice_key else execution_stamp(snapshot)
        if not choice_key and stamp!=execution_stamp(before):
            self.direct_idle=None
            return False
        selected=decision.binding
        legal=next((b for b in bind_actions(snapshot) if b.action==selected.action),None)
        # A prospectively targeted spell fills in the selected target on its
        # gesture while the root option retains the full candidate list.
        if legal is None or (legal!=selected and not (
                selected.target in legal.targets and replace(selected,target=legal.target)==legal)):
            self.direct_idle=None
            return False
        now=self.clock()
        if not self.direct_idle or self.direct_idle[0]!=stamp:
            self.direct_idle=(stamp,now)
            return False
        if now-self.direct_idle[1]<DIRECT_IDLE_CONFIRM:
            return False
        proof='choice_request_without_submission' if choice_key else 'direct_complete_log_without_submission'
        if not self.unsent_reconciliation(snapshot,playback_verified=True,proof_kind=proof):
            return False
        return True

    def target_retry_due(self):
        _,_,released=self.direct_target
        return self.clock()>=released+ACTION_RETRY_INTERVAL

    def retry_direct_target(self,snapshot,before_send,rollback,flags):
        if before_send is None or not hasattr(before_send,'tail_current'):
            return False
        root,before,_=rollback
        b=root.binding
        data=snapshot['client']
        request=data.get('interaction') or {}
        current=before_send.tail_current
        if b.kind=='activate':
            current=getattr(before_send,'activation_tail_current',current)
            def layout(client):
                return [(c['entity_id'],c.get('position')) for c in client.get('board',())]
            if layout(data)!=layout(before['client']) or request.get('option_id')!=b.option_id:
                return False
        if not self.direct_target and (not self.awaiting_drag_target(data)
                or self.clock()-self.direct_released<DIRECT_MISS_GRACE+DIRECT_IDLE_CONFIRM):
            return False
        if not self.direct_target or b.kind=='activate':
            if (not snapshot.get('visual',{}).get('local_targeting_arrow')
                    or request.get('authority')!='pinned_server_option' or request.get('mode')!='target'
                    or request.get('source_entity')!=b.source or request.get('owner')!=data.get('local_player_id')
                    or request.get('request_id')!='target:'+root.stamp):
                return False
            if not any(row.get('id')==b.option_id and row.get('entity')==b.source and row.get('error')=='NONE'
                       and set(row.get('targets',()))==set(b.targets) for row in snapshot['options']):
                return False
        if not self.direct_target:
            if not current():return False
            # Finish the open arrow at the originally scored entity.
            hit=next((a for a in bind_actions(snapshot) if a.kind=='target' and a.target==b.target),None)
            if hit is None:return False
            fresh=self._fresh(snapshot,before_send,hit)
            self.target_sent=True
            self.persist()
            selected=replace(root,action=hit.action,binding=hit)
            self._execute(self.geometry.plan(selected,fresh),fresh,rollback=rollback,flags=flags)
            self.direct_target=(selected,fresh,self.clock())
            self.event('confirmed_activation_target_click' if b.kind=='activate' else 'completed_open_drag_target_click',
                       source=b.source,target=b.target)
            return True
        selected,prior,_=self.direct_target
        if (not self.target_retry_due()
                or not current()
                or not self.direct_no_submission(snapshot['client'],prior['client'],rollback[0].binding.source)
                or execution_stamp(snapshot)!=execution_stamp(prior)
                or selected.binding not in bind_actions(snapshot)):
            return False
        fresh=self._fresh(snapshot,before_send,selected.binding)
        self._execute(self.geometry.plan(selected,fresh),fresh,rollback=rollback,flags=flags,
                      stage_trace_id=self.current_trace_stages[-1] if self.current_trace_stages else None)
        self.direct_target=(selected,prior,self.clock())
        self.event('retried_unsent_target',source=selected.binding.source,target=selected.binding.target)
        return True

    def unsent_reconciliation(self,snapshot,*,playback_verified=False,proof_kind=None):
        """Prove the client never submitted this gesture and retire it early.

        ``client_submission_position`` is the power-line index of the client's
        own last SendOption/SendChoices. When it did not advance past the
        dispatch point, nothing left the client for this gesture: the click was
        swallowed by an animation/cooldown or landed on a control that refused
        it. That is a *known unsent* outcome, so the durable intent can be
        archived and the model may decide again from live state. It never
        resends the old gesture, and it never shortens the wait when the client
        did submit.
        """
        if not self.practical or not self.pending or self.parents and proof_kind is None:return None
        d,before,started=self.pending
        partial=self.target_sent or self.confirm_sent or self.branch_sent
        if self.branch_sent:return None
        if not playback_verified and (self.direct_released is not None or self.clock()-started<self.unsent_grace):
            return None
        if self.unresolved_minion_preview(d,before,snapshot):return None
        new=snapshot['client'];old=before['client']
        if partial and not playback_verified:
            # A second or third click of a multi-step gesture (target, confirm)
            # can be swallowed by an animation or a shifted card. Its submission
            # would be a SendOption, so the same proof applies; only after the
            # full receipt budget, and only when the client is verifiably idle
            # instead of sitting in a targeting/choice panel of its own.
            if self.clock()-started<self.timeout:return None
            if new.get('choices') or new.get('interaction'):return None
        if (snapshot.get('game_id')!=before.get('game_id')
                or new.get('local_player_id')!=old.get('local_player_id')
                or not isinstance(old.get('log_position'),int)):return None
        if d.binding.branches and new.get('turn')==old.get('turn'):
            # Opening a local Choose One panel emits no SendOption. Keep the
            # transaction until a branch can be submitted or the turn changes.
            return None
        submitted=new.get('client_submission_position')
        if submitted is None and proof_kind!='choice_request_without_submission':
            if not (playback_verified and proof_kind=='direct_complete_log_without_submission'
                    and self.direct_no_submission(new,old,d.binding.source)):return None
        if (submitted or 0)>(old.get('log_position') or 0):return None
        from .runtime import save
        proof=proof_kind or ('post_playback_without_submission' if playback_verified else 'client_never_submitted')
        archive=self.out/'expired-unsent'/(digest(asdict(d))+'.json')
        if not archive.exists():
            save(archive,dict(decision=asdict(d),before=before,parents=self.parents,
                proof=dict(kind=proof,age_seconds=self.clock()-started,
                    log_position_at_dispatch=old.get('log_position'),
                    client_submission_position=new.get('client_submission_position'),
                    client_playback_position=new.get('client_playback_position'),
                    turn=new.get('turn')),
                outcome='client_never_submitted_archived_no_resend'))
        self.event('expired_unsent_input',decision_id=self.current_decision_id,action=d.action,action_kind=d.binding.kind,
            source=d.binding.source,proof=proof,age_seconds=self.clock()-started,archive=str(archive))
        if self.trace is not None and self.current_decision_id:
            try:self.trace.execution(self.current_decision_id,snapshot=before,plan=[],status='failed',
                                     outcome='not_submitted',after=new)
            except Exception:self.trace=None
        if d.binding.kind=='magnetize' and (note:=getattr(self.geometry,'note_magnetic_unsent',None)):
            note(d.binding,before)
        adapt=getattr(self.backend,'note_unsent',None)
        if adapt and (primitive:=adapt(before)):
            self.event('gesture_timing_degraded',primitive=primitive,action_kind=d.binding.kind,
                       reason='no_client_submission',automatic_resend=False)
        key=self.unsent_authorization(d,before)
        if key is not None:
            self.same_unsent_count=self.same_unsent_count+1 if key==self.last_unsent_authorization else 1
            self.last_unsent_authorization=key
        activation=activation_context(d.binding,before)
        if activation is not None and new.get('turn')==old.get('turn'):
            self.activation_misses={k:n for k,n in self.activation_misses.items() if k[:2]==activation[:2]}
            attempts=self.activation_misses.get(activation,0)+1
            self.activation_misses[activation]=attempts
        if self.direct_dispatch:
            self.wait_before_retry(d.binding,before)
        if self.halted=='input interrupted; delivery unknown':
            self.halted=None
        self.clear();return True

    @staticmethod
    def unsent_authorization(decision,snapshot):
        data=snapshot['client']
        cursor=data.get('log_position')
        if not isinstance(cursor,int):return None
        return (decision.game_id, data.get('turn'), decision.stamp, decision.binding,
                cursor, data.get('client_playback_position'), data.get('client_submission_position'))

    def needs_rejection_snapshot(self,snapshot):
        """Cheap raw-log precondition for checking a submitted ordinary option."""
        if not self.practical or not self.pending or self.parents:return False
        if self.target_sent or self.confirm_sent or self.branch_sent:return False
        d,before,started=self.pending
        if d.binding.branches or self.clock()-started<self.rejected_grace:return False
        new=snapshot['client'];old=before['client']
        # A later turn may prove the same thing the same turn does. The proof
        # itself is unchanged below: the exact submission receipt must match the
        # pending binding, no resolution may follow it, and the option must still
        # be offered by the current client view. Requiring the identical turn used
        # to leave a refused activate/hero_power transaction with no exit at all
        # (2026-11-24: two live matches halted after the turn closed).
        if (snapshot.get('game_id')!=before.get('game_id')
                or new.get('local_player_id')!=old.get('local_player_id')
                or type(new.get('turn')) is not int or type(old.get('turn')) is not int
                or new['turn']<old['turn']
                or new.get('phase')!='recruit'):return False
        submitted=new.get('client_submission_position')
        return (submitted is not None and submitted>(old.get('log_position') or 0)
                and not any((r.get('log_position') or 0)>(old.get('log_position') or 0)
                            for r in new.get('resolutions',[])))
    def rejected_reconciliation(self,snapshot):
        """Retire only after the full current observation still binds the submitted option."""
        if 'view' not in snapshot or 'options' not in snapshot or not self.needs_rejection_snapshot(snapshot):
            return None
        d,before,_=self.pending
        new=snapshot['client'];old=before['client']
        submitted=new['client_submission_position']
        b=d.binding
        receipt=snapshot.get('recovery_submission') or {}
        options_at=snapshot.get('recovery_options_position') or 0
        if (not submitted<options_at<=(new.get('log_position') or 0)
                or receipt.get('log_position')!=submitted
                or receipt.get('option_id')!=b.option_id or b.option_id is None
                or receipt.get('owner')!=new.get('local_player_id')
                or receipt.get('sub_option_id')!=-1):
            return None
        if b.kind in ('buy','sell'):
            if receipt.get('target')!=b.source:return None
        elif receipt.get('source')!=b.source or receipt.get('target')!=(b.target or 0):
            return None
        if b.position is not None:
            valid_positions={b.position+1} | ({0} if b.position==0 else set())
            if receipt.get('position') not in valid_positions:return None
        try:current=bind_actions(snapshot)
        except Blocked:return None
        # ``option_id`` is re-issued every time the server prints Options, so the
        # same action in a later turn never carries the old id. Compare it the way
        # bind_actions() already collapses duplicate DragBuy authorizers.
        if not any(replace(binding,option_id=None)==replace(d.binding,option_id=None)
                   for binding in current):return None
        from .runtime import save
        archive=self.out/'expired-unsent'/(digest(asdict(d))+'.json')
        if not archive.exists():
            save(archive,dict(decision=asdict(d),before=before,parents=self.parents,
                proof=dict(kind='server_did_not_take_still_legal',grace_seconds=self.rejected_grace,
                    log_position_at_dispatch=old.get('log_position'),
                    client_submission_position=submitted,options_reissued_position=options_at,
                    turn=new.get('turn'),phase=new.get('phase')),
                outcome='submitted_option_still_authorized_archived_not_applied'))
        self.event('expired_unsent_input',action=d.action,action_kind=d.binding.kind,
            source=d.binding.source,proof='server_did_not_take_still_legal',archive=str(archive))
        if self.direct_dispatch:
            self.wait_before_retry(d.binding,before)
        self.clear();return True

    def needs_closed_turn_spell_check(self,snapshot):
        if (not self.practical or not self.pending or self.parents or self.target_sent
                or self.confirm_sent or self.branch_sent):
            return False
        d,before,_=self.pending
        old,new=before['client'],snapshot['client']
        b=d.binding
        if (b.kind!='play' or b.target is None or not b.targets or b.branches or b.option_id is None
                or snapshot['game_id']!=before['game_id'] or new.get('local_player_id')!=old.get('local_player_id')
                or type(new.get('turn')) is not int or type(old.get('turn')) is not int or new['turn']<=old['turn']
                or new.get('phase')!='recruit' or not new.get('ready') or new.get('options_pending')
                or new.get('client_task_list') is not None):
            return False
        retained=lambda client:next((c for c in client.get('hand',()) if c['entity_id']==b.source),None)
        first,last=retained(old),retained(new)
        return bool(first and last and first['card_id']==last['card_id']=='BG35_911')

    def retire_closed_turn_spell(self,snapshot):
        """The confirmed next recruit still offers the exact unconsumed Absorption."""
        if not self.needs_closed_turn_spell_check(snapshot) or 'options' not in snapshot:
            return False
        d,before,_=self.pending
        old,new=before['client'],snapshot['client']
        b=d.binding
        cutoff=old.get('log_position') or 0
        options_at=snapshot.get('recovery_options_position') or 0
        original=next((s for s in snapshot.get('recovery_submissions',())
                       if cutoff<s.get('log_position',0)<options_at
                       and s.get('owner')==old['local_player_id'] and s.get('source')==b.source
                       and s.get('option_id')==b.option_id and s.get('sub_option_id')==-1
                       and s.get('target')==b.target and s.get('position')==0),None)
        if original is None or options_at>(new.get('log_position') or 0):
            return False
        if any(r.get('source')==b.source and r.get('kind')=='play' and r.get('log_position',0)>cutoff
               for r in new.get('resolutions',())):
            return False
        try:live=bind_actions(snapshot)
        except Blocked:return False
        if not any(option.kind=='play' and option.source==b.source and option.targets for option in live):
            return False
        from .runtime import save
        archive=self.out/'expired-unsent'/(digest(asdict(d))+'.json')
        if not archive.exists():
            save(archive,dict(decision=asdict(d),before=before,original_submission=original,
                 new_turn=new['turn'],options_reissued_position=options_at,
                 outcome='submitted_targeted_spell_unconsumed_after_turn_closed_no_resend'))
        self.event('expired_closed_turn_spell',action=d.action,source=b.source,archive=str(archive),
                   old_turn=old['turn'],new_turn=new['turn'],automatic_resend=False)
        self.clear()
        return True
    def can_expire_purchase(self):
        return bool(self.practical and getattr(self.policy,'action_profile',None)=='37.2-hsrl'
                    and self.pending and self.pending[0].binding.kind=='buy' and not self.parents
                    and not self.recurrent_policy and not self.target_sent and not self.branch_sent
                    and not self.confirm_sent)

    def needs_new_shop_check(self,snapshot):
        if not self.can_expire_purchase():return False
        d,before,_=self.pending
        old,new=before['client'],snapshot['client']
        return (snapshot.get('game_id')==before['game_id'] and new.get('mode')=='GT_BATTLEGROUNDS'
                and type(old.get('turn')) is int and type(new.get('turn')) is int and new['turn']>old['turn']
                and new.get('local_player_id')==old['local_player_id'] and new.get('phase')=='recruit'
                and new.get('ready') and not new.get('warnings') and not new.get('choices')
                and not new.get('interaction') and not new.get('options_pending') and new.get('client_task_list') is None
                and (old.get('log_position') or 0)<(snapshot.get('recovery_options_position') or 0)<=(new.get('log_position') or 0)
                and all(c['entity_id']!=d.binding.source for c in new.get('shop',())))

    def expire_unverified_purchase(self,snapshot):
        if not self.needs_new_shop_check(snapshot):return False
        d,before,_=self.pending
        old=before['client'];new=snapshot['client']
        old_shop={c['entity_id'] for c in old['shop']}
        try:offers=bind_actions(snapshot)
        except Blocked:return False
        if not any(b.kind=='buy' and b.source not in old_shop for b in offers):return False
        from .runtime import save
        archive=self.out/'unverified-purchases'/(digest(asdict(d))+'.json')
        save(archive,dict(decision=asdict(d),before=before,new_turn=new['turn'],
            new_shop=[c['entity_id'] for c in new['shop']],options_position=snapshot['recovery_options_position'],
            outcome='expired_unverified_purchase',automatic_resend=False))
        self.event('expired_unverified_purchase',decision_id=self.current_decision_id,source=d.binding.source,
                   old_turn=old['turn'],new_turn=new['turn'],archive=str(archive),automatic_resend=False)
        if self.halted=='input interrupted; delivery unknown':self.halted=None
        self.candidate=None
        self.clear()
        return True

    def needs_unplayed_pending_check(self,snapshot):
        """Cheap precondition: a plain hand play still sitting in the hand.

        Covers the case the spell-specific check above does not: an untargeted
        play whose option the client submitted but the server never resolved.
        Seen twice on 2026-11-24 (``live-headless-20261124-024540-51c94`` and
        ``live-headless-20261124-031020-fcfa0``): the board filled after the
        decision, the client silently refused every drag, and the transaction
        halted the executor as an unknown outcome.
        """
        if (not self.practical or not self.pending or self.parents or self.target_sent
                or self.confirm_sent or self.branch_sent):
            return False
        d,before,_=self.pending
        b=d.binding
        if b.kind!='play' or b.branches:
            return False
        old,new=before.get('client') or {},snapshot.get('client') or {}
        if (snapshot.get('game_id')!=before.get('game_id')
                or new.get('local_player_id')!=old.get('local_player_id')
                or type(new.get('turn')) is not int or type(old.get('turn')) is not int
                or new['turn']<old['turn']
                or new.get('phase')!='recruit' or not new.get('ready')
                or new.get('options_pending') or new.get('client_task_list') is not None):
            return False
        # Either the turn has closed (a later confirmed recruit proves nothing is
        # pending any more) or the same turn already outlived the grace a
        # submitted option gets before "no resolution" becomes evidence.
        if new['turn']==old['turn'] and self.clock()-self.pending[2]<self.rejected_grace:
            return False
        cutoff=old.get('log_position')
        if not isinstance(cutoff,int):return False
        submitted=new.get('client_submission_position')
        if not isinstance(submitted,int) or submitted<=cutoff:return False
        first=next((c for c in old.get('hand',()) if c.get('entity_id')==b.source),None)
        last=next((c for c in new.get('hand',()) if c.get('entity_id')==b.source),None)
        return bool(first and last and first.get('card_id') and first['card_id']==last['card_id'])

    def retire_unplayed_pending(self,snapshot):
        """Archive a submitted play that provably never left the hand.

        A play moves its card out of HAND. When a confirmed observation still
        shows the same entity, with the same card id, in the hand, and the log
        holds no resolution for that source after the dispatch point, the play
        cannot have been applied. The durable intent is archived as *not applied*
        so the model can decide again from live state; the gesture is never
        resent, and no input is created by this recovery.
        """
        if not self.needs_unplayed_pending_check(snapshot):return False
        d,before,_=self.pending
        old,new=before['client'],snapshot['client']
        b=d.binding
        cutoff=old.get('log_position') or 0
        if any((r.get('log_position') or 0)>cutoff and r.get('source')==b.source
               for r in new.get('resolutions',())):return False
        from .runtime import save
        archive=self.out/'expired-unsent'/(digest(asdict(d))+'.json')
        if not archive.exists():
            save(archive,dict(decision=asdict(d),before=before,new_turn=new['turn'],
                proof=dict(kind='submitted_play_still_in_hand_without_resolution',
                    log_position_at_dispatch=cutoff,
                    client_submission_position=new.get('client_submission_position'),
                    age_seconds=self.clock()-self.pending[2],
                    source=b.source,position=b.position),
                outcome='submitted_play_still_in_hand_archived_not_applied'))
        self.event('expired_unresolved_move',decision_id=self.current_decision_id,action=d.action,
            action_kind=b.kind,source=b.source,proof='source_still_in_hand_no_resolution',
            old_turn=old['turn'],new_turn=new['turn'],automatic_resend=False,archive=str(archive))
        if self.trace is not None and self.current_decision_id:
            try:self.trace.execution(self.current_decision_id,snapshot=before,plan=[],status='failed',
                                     outcome='not_applied',after=new)
            except Exception:self.trace=None
        self.clear();return True

    def pending_timeout(self,*,current=None,live_tail_current=None):
        """A soft deadline changes diagnostics, never retransmits an input.

        Keep reading receipts through one normal turn. A complete later turn
        may prove no submission; a late receipt may prove acceptance. Silence
        alone still cannot clear the durable intent or authorize a new action.
        """
        if not self.pending:return None
        age=self.clock()-self.pending[2]
        if (age>self.recovery_timeout and not (current is not None and live_tail_current is not None
                and self.wait_for_closed_turn(current))):
            self.halted='input outcome unknown after bounded recovery; automatic retry disabled'
            self.event('halted',reason=self.halted,action=self.pending[0].action,age_seconds=age)
            return 'halted'
        if age>self.timeout:
            if not self.overdue:
                self.overdue=True
                self.event('receipt_overdue',action=self.pending[0].action,age_seconds=age,
                           recovery_limit_seconds=self.recovery_timeout,automatic_resend=False)
            return 'waiting_receipt_overdue_no_resend'
        return 'waiting_receipt'

    def wait_for_closed_turn(self,snapshot):
        """A live stateless session can observe a fresh recruit boundary."""
        if (not self.direct_dispatch or not self.practical or self.recurrent_policy
                or self.halted not in (None,'input interrupted; delivery unknown')):
            return False
        _,before,_=self.pending
        old,new=before['client'],snapshot['client']
        return (snapshot['game_id']==before['game_id'] and new.get('mode')=='GT_BATTLEGROUNDS'
                and old.get('local_player_id') is not None
                and new.get('local_player_id')==old.get('local_player_id'))

    def retire_closed_turn_input(self,snapshot):
        """Release a spent transaction window while retaining its unknown outcome."""
        if not self.pending or not self.wait_for_closed_turn(snapshot):return False
        decision,before,_=self.pending
        old,new=before['client'],snapshot['client']
        if (type(old.get('turn')) is not int or type(new.get('turn')) is not int or new['turn']<=old['turn']
                or not new.get('ready') or new.get('warnings') or new.get('local_player_id') is None):
            return False
        proof=None
        request=server_single_request(new)
        opened=snapshot.get('recovery_choice') or {}
        cutoff=old.get('log_position') or 0
        latest=new.get('log_position') or 0
        if request is not None:
            owner,req,_,_=request
            if (opened.get('owner')==owner and opened.get('id')==req and opened.get('turn')==new['turn']
                    and req!=(old.get('interaction') or {}).get('request_id')
                    and str(req) not in new.get('choice_sends',{})
                    and cutoff<(opened.get('log_position') or 0)<=latest):
                proof=dict(kind='new_turn_server_choice',request_id=req,choice_position=opened['log_position'])
        elif (new.get('phase')=='recruit' and not new.get('options_pending') and new.get('client_task_list') is None
                and not new.get('choices') and not new.get('interaction')
                and snapshot.get('recovery_options_turn')==new['turn']
                and cutoff<(options_at:=snapshot.get('recovery_options_position') or 0)<=latest):
            proof=dict(kind='new_turn_options',options_position=options_at)
        if proof is None:return False
        from .runtime import save
        archive=self.out/'expired-turn-inputs'/(digest(asdict(decision))+'.json')
        save(archive,dict(decision=asdict(decision),before=before,parents=self.parents,
                          proof=dict(game_id=snapshot['game_id'],owner=new['local_player_id'],
                                     turn=new['turn'],log_position=new['log_position'],**proof),
                          outcome='prior_turn_result_unverified',automatic_resend=False))
        self.event('expired_closed_turn_input',decision_id=self.current_decision_id,action=decision.action,
                   action_kind=decision.binding.kind,source=decision.binding.source,old_turn=old['turn'],
                   new_turn=new['turn'],archive=str(archive),automatic_resend=False)
        if self.trace is not None and self.current_decision_id:
            try:self.trace.execution(self.current_decision_id,snapshot=before,plan=[],status='failed',
                                     outcome='prior_turn_result_unverified',after=new)
            except Exception:self.trace=None
        self.parents=[]
        self.candidate=None
        self.halted=None
        self.clear()
        return True
    def _progress(self):
        d,before,_=self.pending
        self.pending=(d,before,self.clock());self.overdue=False
    def close_game(self,data,out,proof):
        """Archive an unresolved closed-game intent; never claim it succeeded."""
        if not self.pending:return
        if (data.get('phase')!='game_over' or data.get('game_id')!=self.pending[0].game_id
                or proof not in ('WON','LOST','TIED','CONCEDED','4','5','6','8','COMPLETE','3')):
            raise Blocked('closed-game retirement lacks authoritative same-game termination')
        from .runtime import save
        d,before,_=self.pending
        save(Path(out)/'unresolved-game-end.json',dict(decision=asdict(d),before=before,parents=self.parents,
            target_sent=self.target_sent,confirm_sent=self.confirm_sent,branch_sent=self.branch_sent,proof=proof,
            outcome='unresolved_at_authoritative_game_end_no_retry'))
        self.event('retired_closed_game_input',game_id=d.game_id,action=d.action,proof=proof)
        self.parents=[];self.clear()
    def retire_resolved_hero(self,snapshot):
        """A different authoritative hero closes this local choice, not a success.

        Preserve the intent and actual result. This cannot retire purchases,
        spells, or uncertain requests belonging to another game/owner.
        """
        if not self.practical or not self.pending or self.parents:return False
        d,before,_=self.pending;b=d.binding;old=before['client'];new=snapshot['client']
        choices=old.get('choices',[]);hero=new.get('hero') or {};actual=hero.get('entity_id')
        if (b.kind!='choose' or not is_hero_draft(old)
                or snapshot['game_id']!=before['game_id'] or new.get('local_player_id')!=old.get('local_player_id')
                or new.get('phase') not in ('recruit','combat','game_over') or not isinstance(new.get('turn'),int) or new['turn']<1
                or actual not in {c['entity_id'] for c in choices} or actual==b.source
                or (new.get('interaction') or {}).get('request_id')==b.choice_id):return False
        receipts=[r for r in new.get('resolutions',[]) if r.get('kind')=='choose' and r.get('complete')
            and r.get('source')==actual and r.get('block_type')=='CHOICE:'+str(b.choice_id)
            and r.get('choice_owner')==old.get('local_player_id') and r.get('log_position',0)>(old.get('log_position') or 0)]
        if len(receipts)!=1:return False
        from .runtime import save,load
        path=self.out/'retired-heroes'/(digest(asdict(d))+'.json')
        if path.exists():
            if load(path).get('decision')!=asdict(d):raise Blocked('hero retirement archive identity differs')
        else:save(path,dict(decision=asdict(d),before=before,actual_hero=actual,receipt=receipts[0],
            outcome='different_hero_authoritatively_resolved_input_not_attributed',hero_reselected=self.hero_reselected))
        self.event('retired_externally_resolved_hero',requested=b.source,actual=actual,archive=str(path),model_choice_applied=False)
        self.clear();return True
    def poll_pending(self,snapshot,*,before_send=None,live_tail_current=None):
        if not self.pending:return None
        d,before,started=self.pending
        rollback=(d,before,started);flags=(self.target_sent,self.confirm_sent,self.branch_sent)
        check=snapshot
        if self.practical and snapshot['client'].get('choices') and (snapshot['client'].get('interaction') or {}).get('owner')==snapshot['client'].get('local_player_id'):
            check={**snapshot,'client':{**snapshot['client'],'options_pending':False,'client_task_list':None}}
        if self.wrong_direct_submission(d,before,snapshot):
            recovery=self.reconcile_wrong_purchase(d,before,snapshot,started)
            if not recovery:recovery=self.reconcile_activation_swap(d,before,snapshot,started)
            if not recovery:recovery=self.reconcile_other_hand_play(d,before,snapshot,started)
            if recovery:return recovery
            self.halted='observed client submission differs from the model-selected entity'
            self.event('halted',reason=self.halted,action=d.action)
            return 'halted'
        # Completed server causality and client readiness are separate. The
        # projector/visual gate still forbids the next input during playback.
        outcome=verify(d,before,check,require_playback=not self.practical,allow_options_boundary=self.practical)
        if outcome=='context_changed':
            # A log/session epoch can change during reconnection to the same
            # match. It is not proof that the uncertain transaction vanished.
            self.halted='context changed with unresolved input; retain ledger for review'
            self.event('halted',reason=self.halted,action=d.action);return 'halted'
        if outcome=='applied':
            recovered=self.halted=='input interrupted; delivery unknown'
            if recovered:self.halted=None
            if self.action_retries:
                self.action_retries.pop(self.direct_action_key(d.binding,before),None)
            self.candidate=None
            if self.pending_gesture_key:
                state=self.gesture_state.get(self.pending_gesture_key)
                if state is not None:state['confirmed_at']=self.clock()
                self.pending_gesture_key=None
            key=(before['game_id'],before['client']['turn'])
            self._charge_receipt(key,d,before)
            if self.recurrent_policy:
                self.policy.confirm(d,before,check)
            self._save_state()
            self.event(outcome,action=d.action,game_id=d.game_id,action_kind=d.binding.kind,
                       turn=before['client']['turn'],decision_id=self.current_decision_id,source=d.binding.source,
                       target=d.binding.target,option_id=d.binding.option_id,choice_id=d.binding.choice_id,
                       recovered_after_interruption=recovered,
                       receipt_positions=[r['log_position'] for r in snapshot['client'].get('resolutions',[])
                           if r.get('source')==d.binding.source and (r.get('complete') or r.get('closed_by')=='next_options')
                           and r.get('log_position',0)>before['client'].get('log_position',0)],
                       receipt_boundaries=[r.get('closed_by') for r in snapshot['client'].get('resolutions',[])
                           if r.get('source')==d.binding.source and r.get('log_position',0)>before['client'].get('log_position',0)])
            if self.trace is not None and self.current_decision_id:
                try:
                    for trace_id in (self.current_decision_id,*self.current_trace_stages):
                        self.trace.execution(trace_id,snapshot=before,plan=[],status='receipt',
                                             outcome='applied',after=snapshot.get('client'))
                except Exception:self.trace=None
            self.clear();return outcome
        manual=getattr(self.policy,'recover_manual_input',False)
        nested=bool(self.parents)
        if manual and (self.retire_resolved_hero(snapshot) or self.retire_resolved_choice(snapshot)
                       or self.retire_resolved_play(snapshot)):
            if not nested and not self.policy.reconcile_external(before, check):
                self.policy.request_reanchor('server confirmed a different action during an input transaction')
            return 'externally_reconciled'
        if outcome=='rejected':
            if manual and not nested and d.binding.kind in ('play','magnetize'):
                new=snapshot['client'];old=before['client']
                options_at=snapshot.get('recovery_options_position') or 0
                submitted=new.get('client_submission_position') or 0
                if (new.get('local_player_id')!=old.get('local_player_id') or new.get('phase')!='recruit'
                        or not new.get('ready') or new.get('warnings') or new.get('options_pending')
                        or new.get('client_task_list') is not None or new.get('choices') or new.get('interaction')
                        or not (old.get('log_position') or 0)<submitted<options_at<=(new.get('log_position') or 0)):
                    if live_tail_current is not None and live_tail_current() and self.retire_closed_turn_input(snapshot):
                        return 'expired_closed_turn_input'
                    return self.pending_timeout(current=snapshot,live_tail_current=live_tail_current)
                from .runtime import save
                path=self.out/'rejected-inputs'/(digest(asdict(d))+'.json')
                save(path,dict(decision=asdict(d),before=before,after=snapshot,
                    proof='authoritative mismatched play and later local Options',automatic_resend=False))
                self.event('rejected_reconciled',decision_id=self.current_decision_id,action=d.action,
                           source=d.binding.source,archive=str(path))
                if self.trace is not None and self.current_decision_id:
                    try:self.trace.execution(self.current_decision_id,snapshot=before,plan=[],status='failed',
                                             outcome='rejected',after=new)
                    except Exception:self.trace=None
                self.policy.request_reanchor('server proved a different outcome for the previous play')
                if self.halted=='input interrupted; delivery unknown':self.halted=None
                self.clear()
                return 'externally_reconciled'
            self.halted='observed action outcome differs from requested action';return 'halted'
        if self.expire_closed_move(d,before,snapshot):return 'expired_unresolved_move'
        if self.direct_released is None and self.unsent_reconciliation(snapshot):return 'expired_unsent_input'
        if self.rejected_reconciliation(snapshot):return 'expired_unsent_input'
        if self.retire_resolved_hero(snapshot):return 'externally_resolved_hero'
        if self.retire_resolved_choice(snapshot):return 'externally_resolved_choice'
        if self.retire_resolved_play(snapshot):return 'externally_resolved_play'
        if self.retire_resolved_activation(snapshot):return 'externally_resolved_activation'
        # A new turn may open a server choice before it publishes Options.
        # Retire the prior turn before considering this choice a nested effect.
        if live_tail_current is not None and self.wait_for_closed_turn(snapshot):
            old_turn=before['client'].get('turn');new_turn=snapshot['client'].get('turn')
            if (type(old_turn) is int and type(new_turn) is int and new_turn>old_turn and live_tail_current()
                    and self.retire_closed_turn_input(snapshot)):
                return 'expired_closed_turn_input'
        if (self.practical and snapshot['game_id']==before['game_id']
                and live_tail_current is not None and live_tail_current()
                and snapshot['client'].get('local_player_id')==before['client'].get('local_player_id')
                and (snapshot['client'].get('log_position') or 0)>(before['client'].get('log_position') or 0)
                and isinstance(snapshot['client'].get('turn'),int) and isinstance(before['client'].get('turn'),int)
                and snapshot['client']['turn']>before['client']['turn']
                and (snapshot['client'].get('client_submission_position') or 0)<=(before['client'].get('log_position') or 0)
                and (self.direct_target is not None or
                     not self.target_sent and not self.branch_sent and not self.confirm_sent)):
            # A completed turn plus a complete log with no SendOption/Choices
            # after dispatch proves this gesture was never submitted. Retire
            # it; the next turn receives a new model decision, never a resend.
            from .runtime import save
            archive=self.out/'expired-unsent'/(digest(asdict(d))+'.json')
            save(archive,dict(decision=asdict(d),before=before,parents=self.parents,
                proof=dict(game_id=snapshot['game_id'],local_player_id=snapshot['client'].get('local_player_id'),
                    turn=snapshot['client']['turn'],log_position=snapshot['client'].get('log_position'),
                    client_submission_position=snapshot['client'].get('client_submission_position')),
                outcome='no_submission_through_authoritative_later_turn_not_applied'))
            self.event('expired_unsent_input',action=d.action,source=d.binding.source,archive=str(archive),
                       old_turn=before['client']['turn'],new_turn=snapshot['client']['turn'])
            if self.halted=='input interrupted; delivery unknown':self.halted=None
            self.clear();return 'expired_unsent_input'
        if self.direct_released is None and self._retry_unsent(snapshot,d,before,started):
            # A play/sell/move whose exact source is still in its old zone
            # cannot have applied: a successful play leaves the hand, a sell
            # leaves the board. With no SendOption and no receipt after the
            # intent, retire it and allow one fresh decision. Buys are excluded
            # because a delayed shop update cannot prove the card is still
            # purchasable; that preserves the late-receipt safety case.
            from .runtime import save
            archive=self.out/'retried-unsent'/(digest(asdict(d))+'.json')
            save(archive,dict(decision=asdict(d),before=before,parents=self.parents,
                proof=dict(game_id=snapshot['game_id'],local_player_id=snapshot['client'].get('local_player_id'),
                    turn=snapshot['client'].get('turn'),log_position=snapshot['client'].get('log_position'),
                    client_submission_position=snapshot['client'].get('client_submission_position')),
                outcome='no_submission_same_turn_source_unchanged_retry_not_attributed'))
            self.event('retried_unsent_input',action=d.action,source=d.binding.source,archive=str(archive),
                       turn=snapshot['client'].get('turn'))
            self.clear();return 'retry_unsent'
        if snapshot.get('view') and self.retry_direct_target(snapshot,before_send,rollback,flags):
            return 'target_sent'
        interaction=snapshot['client'].get('interaction') or {}
        if (self.practical and snapshot.get('view') and snapshot['client'].get('choices')
                and interaction.get('mode')=='choice' and interaction.get('owner')==snapshot['client']['local_player_id']
                and snapshot['client'].get('turn')==before['client'].get('turn')
                and d.binding.kind!='choose'
                and (snapshot['client'].get('client_submission_position') or 0)>(before['client'].get('log_position') or 0)):
            if self.budget_expired(snapshot['client']):return 'waiting_budget_native_resolution'
            if len(self.parents)>=4:raise Blocked('nested choice depth exceeds four')
            parent_flags=(self.target_sent,self.confirm_sent,self.branch_sent)
            parent_trace_id=self.current_decision_id
            parent_stages=self.current_trace_stages
            if manual and not self.policy.remember_open_choice(d,snapshot):
                raise Blocked('owned choice cannot be attributed to its pending source')
            if self.recurrent_policy:
                self.policy.suspend_for_choice(d)
            self.parents.append(dict(decision=asdict(d),before=before,target_sent=self.target_sent,
                                     confirm_sent=self.confirm_sent,branch_sent=self.branch_sent,
                                     hero_reselected=self.hero_reselected,trace_id=parent_trace_id,trace_stages=parent_stages))
            self.pending=None;self.target_sent=self.confirm_sent=self.branch_sent=False
            self.event('suspend_for_server_choice',source=d.binding.source,request_id=interaction['request_id'])
            try:return self.tick(snapshot,before_send=before_send)
            finally:
                # Inference/planning/freshness can fail before child intent is
                # durable. Retain the original parent, including in-memory state.
                if self.pending is None:
                    self.parents.pop();self.pending=(d,before,started)
                    if self.recurrent_policy:
                        self.policy.restore_parent(d)
                    self.current_decision_id=parent_trace_id
                    self.current_trace_stages=parent_stages
                    self.target_sent,self.confirm_sent,self.branch_sent=parent_flags
        if d.binding.branches and not self.branch_sent and interaction.get('mode')=='branch':
            if self.budget_expired(snapshot['client']):return 'waiting_budget_native_resolution'
            if snapshot.get('view',{}).get('pending')!=3:raise Blocked('branch lacks a complete model observation')
            if interaction.get('source_entity')!=d.binding.source or interaction.get('request_id')!='branch:'+d.stamp:
                raise Blocked('branch request identity differs')
            if snapshot['client']['turn']!=before['client']['turn']:raise Blocked('branch turn changed')
            if [c['entity_id'] for c in snapshot['client']['choices']]!=[r[0] for r in d.binding.branches]:
                raise Blocked('branch candidates differ')
            snapshot=self._policy_snapshot(snapshot)
            bindings=bind_actions(snapshot)
            policy_started=self.clock()
            selected=self.policy.decide(snapshot,bindings)
            policy_ms=(self.clock()-policy_started)*1000
            stage_trace_id=None
            if self.trace is not None and self.current_decision_id:
                try:stage_trace_id=self.trace.decision(snapshot,selected,policy_ms=policy_ms,reused=False,
                    bindings=bindings,parent=self.current_decision_id,
                    seat=snapshot['client'].get('local_player_id'),role='model',
                    inputs=getattr(self.policy,'last_inputs',None))
                except Exception:self.trace=None
            spec=next((r for r in d.binding.branches if r[0]==selected.binding.source and r[1]==selected.binding.sub_option_id and r[2]=='NONE'),None)
            if spec is None:raise Blocked('model branch is not authorized')
            snapshot=self._fresh(snapshot,before_send,selected.binding)
            self.branch_sent=True
            completed=replace(d,binding=replace(d.binding,sub_option_id=spec[1],targets=tuple(spec[3])))
            self.pending=(completed,before,started);self._progress();self.persist();self.event('model_branch',decision=asdict(selected))
            self._execute(self.geometry.plan(selected,snapshot),snapshot,rollback=rollback,flags=flags,
                          stage_trace_id=stage_trace_id);return 'branch_sent'
        hero=snapshot.get('visual',{}).get('hero_ui') or {}
        old_choice=before['client'].get('interaction') or {}
        same_candidates=([(c['entity_id'],c['card_id']) for c in snapshot['client'].get('choices',[])]==
                         [(c['entity_id'],c['card_id']) for c in before['client'].get('choices',[])])
        own_unselected_hero=(d.binding.kind=='choose' and not self.confirm_sent and not self.hero_reselected
            and snapshot.get('view',{}).get('pending')==1 and hero.get('visible') and hero.get('selected_index') is None
            and not hero.get('button_enabled') and same_candidates and self.clock()-started>=.6
            and interaction.get('request_id')==d.binding.choice_id and interaction.get('owner')==snapshot['client']['local_player_id']
            and str(d.binding.choice_id) not in snapshot['client'].get('choice_sends',{})
            and all(old_choice.get(k)==interaction.get(k) for k in ('request_id','source_entity','owner','choice_type','task_list'))
            and snapshot['client']['turn']==before['client']['turn']
            and (snapshot['client'].get('client_submission_position') or 0)<=(before['client'].get('log_position') or 0))
        if own_unselected_hero:
            snapshot=self._fresh(snapshot,before_send,d.binding)
            fresh_hero=snapshot.get('visual',{}).get('hero_ui') or {}
            if (not fresh_hero.get('visible') or fresh_hero.get('selected_index') is not None
                    or fresh_hero.get('button_enabled')):
                raise Blocked('hero selection changed before retry')
            self.hero_reselected=True;self.pending=(d,before,self.clock());self.persist()
            self.event('reselect_unsubmitted_hero',source=d.binding.source,request_id=d.binding.choice_id)
            try:self._execute(self.geometry.plan(d,snapshot),snapshot,rollback=rollback,flags=flags)
            except InputNotSent:
                self.hero_reselected=False;self.persist();raise
            return 'hero_reselected'
        if (d.binding.kind=='choose' and not self.confirm_sent
                and snapshot.get('visual',{}).get('confirm_enabled')
                and interaction.get('request_id')==d.binding.choice_id
                and self._selection_matches(snapshot,d.binding.source)):
            # Confirm is a protocol continuation of the model's selected card,
            # never a new strategic decision. Persist before sending it once.
            prior=before['client'].get('interaction') or {}
            keys=('request_id','source_entity','owner','choice_type','task_list')
            if any(prior.get(k)!=interaction.get(k) for k in keys):raise Blocked('choice request identity changed')
            identity=lambda c:(c['entity_id'],c['card_id'],c.get('card_type'),c.get('controller'))
            if [identity(c) for c in before['client']['choices']]!=[identity(c) for c in snapshot['client']['choices']]:
                raise Blocked('choice candidates changed before confirm')
            if snapshot['client']['turn']!=before['client']['turn']:raise Blocked('choice turn changed')
            points,_=self.geometry.locations(snapshot)
            point=points.get('control:confirm')
            if point is None: raise Blocked('confirm control is unlocated')
            snapshot=self._fresh(snapshot,before_send,d.binding)
            if not snapshot.get('visual',{}).get('confirm_enabled') or not self._selection_matches(snapshot,d.binding.source):
                raise Blocked('model-selected card lost its visual confirmation proof')
            points,_=self.geometry.locations(snapshot)
            final_point=points.get('control:confirm')
            if final_point is None:raise Blocked('confirm control is unlocated')
            self.confirm_sent=True;self._progress();self.persist();self.event('confirm_model_choice',source=d.binding.source)
            # 确认也是"续动作"：必须和其它动作一样把指针收回右下角。
            # 2026-11-11 实机：确认点击后指针停在面板上，英雄选择时压在确认按钮、
            # 饰品选择时压在神明展示框上弹出 tooltip，遮挡了后续决策的取景。
            self._execute([('click',list(final_point)),('move_pointer',[.96,.91])],
                snapshot,rollback=rollback,flags=flags)
            return 'confirm_sent'
        # 目标续动作的触发条件：视觉信号 ``target_open`` **或** 服务端权威的
        # ``interaction.mode=='target'``。2026-11-11 T7 实机：Activate 打开发动目标
        # 选择时视觉层没有给出 target_open，续动作永远不触发，局面卡在"已选中但未指认"。
        # 下面原有的授权/身份/候选集一致性检查一条都不放松。
        target_ui = bool(snapshot.get('visual',{}).get('target_open')) or (
            interaction.get('mode')=='target'
            and interaction.get('owner')==snapshot['client'].get('local_player_id')
            and snapshot.get('view',{}).get('pending')==4)
        if d.binding.targets and d.binding.target is None and not self.target_sent and target_ui:
            if self.budget_expired(snapshot['client']):return 'waiting_budget_native_resolution'
            # Original server target authorization remains pinned. The visual
            # source context may not change while preparing this second decision.
            if snapshot['client']['turn']!=before['client']['turn']: raise Blocked('target turn changed')
            # Do not reuse pre-play gold/hand/global features for post-play
            # targeting. A complete, fresh target view is mandatory.
            if snapshot.get('view',{}).get('pending')!=4 or interaction.get('mode')!='target':
                raise Blocked('target UI lacks a complete post-action model observation')
            if set(c['entity_id'] for c in snapshot['client']['choices'])!=set(d.binding.targets):
                raise Blocked('target authorization changed')
            snapshot=self._policy_snapshot(snapshot)
            bindings=bind_actions(snapshot)
            key=(state_stamp(snapshot),bindings)
            policy_started=self.clock()
            reused=bool(self.direct_dispatch and self.stage_candidate and self.stage_candidate[0]==key)
            if reused:
                selected,inputs=self.stage_candidate[1:]
            else:
                selected=self.policy.decide(snapshot,bindings)
                inputs=getattr(self.policy,'last_inputs',None)
                if self.direct_dispatch:
                    self.stage_candidate=(key,selected,inputs)
            policy_ms=(self.clock()-policy_started)*1000
            admitted=self._fresh(snapshot,before_send,selected.binding)
            stage_trace_id=None
            if self.trace is not None and self.current_decision_id:
                try:stage_trace_id=self.trace.decision(snapshot,selected,policy_ms=policy_ms,reused=reused,
                    bindings=bindings,parent=self.current_decision_id,
                    seat=snapshot['client'].get('local_player_id'),role='model',inputs=inputs)
                except Exception:self.trace=None
            snapshot=admitted
            self.target_sent=True
            completed=replace(d,binding=replace(d.binding,target=selected.binding.target))
            self.pending=(completed,before,started);self._progress();self.persist()
            self.event('model_target',decision=asdict(selected))
            self._execute(self.geometry.plan(selected,snapshot),snapshot,rollback=rollback,flags=flags,
                          stage_trace_id=stage_trace_id)
            if snapshot['visual'].get('direct_dispatch'):
                self.direct_target=(selected,snapshot,self.clock())
            return 'target_sent'
        return self.pending_timeout(current=snapshot,live_tail_current=live_tail_current)

    def expire_closed_move(self,decision,before,snapshot):
        """A prior board's submitted reorder cannot be repeated in a fresh turn."""
        binding=decision.binding;old=before['client'];new=snapshot['client']
        if (not self.practical or self.parents or binding.kind!='move'
                or snapshot['game_id']!=before['game_id']
                or new.get('local_player_id')!=old.get('local_player_id')
                or not isinstance(old.get('turn'),int) or not isinstance(new.get('turn'),int) or new['turn']<=old['turn']
                or new.get('phase')!='recruit' or not new.get('ready') or new.get('options_pending')
                or new.get('client_task_list') is not None or new.get('interaction') or new.get('choices')
                or (new.get('log_position') or 0)<=(old.get('log_position') or 0)
                or (new.get('client_submission_position') or 0)<=(old.get('log_position') or 0)
                or binding.source in {c['entity_id'] for c in new.get('board',[])}):
            return False
        from .runtime import save
        archive=self.out/'expired-unresolved-move'/(digest(asdict(decision))+'.json')
        save(archive,dict(decision=asdict(decision),before=before,
                         after={k:new.get(k) for k in ('turn','phase','local_player_id','log_position','board')},
                         outcome='submitted_reorder_unconfirmed_after_turn_closed_no_resend'))
        self.event('expired_unresolved_move',source=binding.source,previous_turn=old['turn'],
                   turn=new['turn'],archive=str(archive),automatic_resend=False)
        if self.halted=='input interrupted; delivery unknown':self.halted=None
        self.clear()
        return True
    def _retry_unsent(self,snapshot,d,before,started):
        """A dropped play/sell/move may be re-decided once on the same turn.

        The source zone is the proof: a successful play removes the card from
        hand, a sell/move changes the board order. If the exact entity is still
        there and the client logged no SendOption and no receipt after the
        intent, the gesture never reached the server. Buys are excluded because
        a delayed shop update cannot prove the card is still purchasable.
        """
        if not self.practical or self.halted or self.parents:return False
        b=d.binding;old=before['client'];new=snapshot['client']
        if b.kind not in ('play','sell','move') or b.branches:return False
        if self.target_sent or self.branch_sent or self.confirm_sent:return False
        if self.unresolved_minion_preview(d,before,snapshot):return False
        if (snapshot['game_id']!=before['game_id'] or new.get('turn')!=old.get('turn')
                or new.get('phase')!='recruit' or new.get('local_player_id')!=old.get('local_player_id')
                or new.get('options_pending') or new.get('client_task_list') is not None
                or not new.get('ready')):return False
        # A Move gesture can be submitted and still take longer than the
        # generic 12 s receipt budget to appear as a reorder root.  In the
        # 2026-11-10 03:02 game, decision 200 dragged source 7364 at 03:06:36:
        # the client displayed the new order, but the root arrived at 03:06:49,
        # just after the retry had already been armed.  The retry then produced
        # a *second* reorder.  Move has an exact, local identity proof (the
        # submitted source and final order), so give its receipt the full
        # recovery window before classifying it as unsent.  This only delays a
        # retry; it never shortens a wait or authorizes a blind second drag.
        move_grace=min(self.timeout+6.,self.recovery_timeout) if b.kind=='move' else self.timeout
        if self.clock()-started<move_grace:return False
        if (new.get('client_submission_position') or 0)>(old.get('log_position') or 0):return False
        if any(r.get('source')==b.source and (r.get('log_position') or 0)>(old.get('log_position') or 0)
               for r in new.get('resolutions',[])):return False
        if new.get('choices') or new.get('interaction'):return False
        board=(lambda d:[c['entity_id'] for c in d.get('board',[])])
        if board(new)!=board(old):return False
        if b.kind=='play' and b.source not in {c['entity_id'] for c in new.get('hand',[])}:return False
        key=(snapshot['game_id'],new.get('turn'),d.stamp)
        if key in self.unsent_retries:return False
        self.unsent_retries.add(key);return True
    def _selection_matches(self,snapshot,entity):
        from .interactions import choice_context
        proof=snapshot.get('visual',{}).get('selection') or {}
        return (proof.get('entity_id')==entity and proof.get('context')==choice_context(snapshot['client'])
                and (proof.get('evidence')=='qualified_template_selection' or self.practical and
                     proof.get('evidence') in ('persistent_outline_after_pointer_exit','measured_hero_halo_and_confirm',
                                               'confirm_control_changed_after_selection'))
                and bool(proof.get('image_sha256')))
    def retire_resolved_activation(self,snapshot):
        """Release an unmatched parent after the client completed its own target choice."""
        if not self.practical or not self.pending:return False
        d,before,_=self.pending
        b=d.binding
        new=snapshot['client']
        old=before['client']
        if (b.kind!='activate' or not b.targets or b.target is not None or b.branches
                or b.option_id is None or b.sub_option_id is not None
                or snapshot['game_id']!=before['game_id'] or old.get('local_player_id') is None
                or new.get('local_player_id')!=old['local_player_id']):return False
        matches=[]
        for r in new.get('resolutions',()):
            s=r.get('submission') or {}
            if (r.get('complete') and r.get('kind')=='activate' and r.get('block_type')=='PLAY'
                    and r.get('source')==s.get('source')==b.source and r.get('target') in b.targets
                    and s.get('target')==r['target'] and s.get('owner')==old['local_player_id']
                    and s.get('option_id')==b.option_id and s.get('sub_option_id')==-1
                    and (old.get('log_position') or 0)<s.get('log_position',0)<r.get('started_at_log_position',0)
                    <r.get('log_position',0)<=(new.get('log_position') or 0)):
                matches.append(r)
        if len(matches)!=1:return False
        from .runtime import save
        path=self.out/'retired-activations'/(digest(asdict(d))+'.json')
        save(path,dict(decision=asdict(d),before=before,receipt=matches[0],model_choice_applied=False))
        self.event('retired_externally_resolved_activation',source=b.source,target=matches[0]['target'],
                   archive=str(path),model_choice_applied=False)
        self.clear()
        return True

    def retire_resolved_play(self,snapshot):
        """Retire an unfinished model continuation only after its real server play.

        The actor is unknown. Never fill missing model target/branch decisions
        from the receipt or count the external completion as model success.
        """
        if not self.practical or not self.pending:return False
        d,before,_=self.pending;b=d.binding;old=before['client'];new=snapshot['client']
        if (b.kind!='play' or not (b.branches and b.sub_option_id is None or b.targets and b.target is None)
                or snapshot['game_id']!=before['game_id'] or new.get('local_player_id')!=old.get('local_player_id')):return False
        from .verification import departed_play
        matches=[]
        for receipt in new.get('resolutions',[]):
            if not receipt.get('complete') and receipt.get('closed_by')!='next_options':continue
            if (receipt.get('log_position') or 0)>(new.get('log_position') or 0):continue
            sub=receipt.get('sub_option_id');target=receipt.get('target')
            if b.branches:
                specs=[r for r in b.branches if r[1]==sub and r[2]=='NONE']
                if len(specs)!=1:continue
                targets=specs[0][3]
            else:
                if sub!=b.sub_option_id:continue
                targets=b.targets
            if (targets and target not in targets) or (not targets and target is not None):continue
            actual=replace(d,binding=replace(b,sub_option_id=sub,target=target))
            if departed_play(actual,old,new,receipt):matches.append(receipt)
        if len(matches)!=1:return False
        from .runtime import save
        path=self.out/'retired-plays'/(digest(asdict(d))+'.json')
        save(path,dict(decision=asdict(d),before=before,parents=self.parents,receipt=matches[0],
            outcome='authorized_play_resolved_without_complete_model_continuation_not_attributed'))
        self.event('retired_externally_resolved_play',source=b.source,target=matches[0].get('target'),
            sub_option_id=matches[0].get('sub_option_id'),archive=str(path),model_play_applied=False)
        if self.halted=='input interrupted; delivery unknown':self.halted=None
        self.clear();return True
    def retire_resolved_choice(self,snapshot):
        """Human/client resolution of a different offered card is not our win."""
        if not self.practical or not self.pending:return False
        d,before,_=self.pending;b=d.binding;old=before['client'];new=snapshot['client']
        context=old.get('interaction') or {};choices=old.get('choices',[])
        if (b.kind!='choose' or not choices or is_hero_draft(old)
                or context.get('mode')!='choice' or context.get('min_select',1)!=1 or context.get('max_select',1)!=1
                or context.get('request_id')!=b.choice_id
                or snapshot['game_id']!=before['game_id'] or new.get('local_player_id')!=old.get('local_player_id')
                or context.get('owner')!=old.get('local_player_id')
                or (new.get('interaction') or {}).get('request_id')==b.choice_id):return False
        offered={c['entity_id'] for c in choices};cursor=old.get('log_position') or 0
        receipts=[r for r in new.get('resolutions',[]) if r.get('kind')=='choose' and r.get('complete')
            and r.get('block_type')=='CHOICE:'+str(b.choice_id) and r.get('choice_owner')==old['local_player_id']
            and (r.get('log_position') or 0)>cursor and (r.get('started_at_log_position') or 0)>cursor
            and r.get('source') in offered]
        if len(receipts)!=1 or receipts[0]['source']==b.source:return False
        from .runtime import save
        path=self.out/'retired-choices'/(digest(asdict(d))+'.json')
        save(path,dict(decision=asdict(d),before=before,parents=self.parents,receipt=receipts[0],
            outcome='different_choice_authoritatively_resolved_input_not_attributed'))
        self.event('retired_externally_resolved_choice',requested=b.source,actual=receipts[0]['source'],
                   request_id=b.choice_id,archive=str(path),model_choice_applied=False)
        if self.halted=='input interrupted; delivery unknown':self.halted=None
        self.clear();return True
    def _gesture_key(self,decision,plan):
        binding=decision.binding
        return (decision.game_id,binding.kind,binding.source,binding.target,binding.position,
                binding.choice_id,json.dumps(plan,sort_keys=True))
    def _gesture_allowed(self,decision,plan,snapshot):
        """Refuse to replay a gesture whose first dispatch was *confirmed applied*.

        The 03:12 game submitted the same Move seven times in thirteen seconds;
        every one of them had a receipt, so the board really did return to the
        same order and the model asked again. Suppressing a confirmed repeat is
        safe; suppressing a *swallowed* first click would starve the panel, so
        only ``confirmed_at`` (set when the receipt for this exact plan arrived)
        ever suppresses. The window releases by itself, and it never slides.
        """
        kind=decision.binding.kind
        # R1 already counts exact applied moves and forbids consecutive inverse
        # moves. Its Freeze toggle has a separate animation dwell.
        if kind not in self.repeat_sensitive or (self.peer_round and kind in ('freeze','move')):return True
        turn=snapshot['client'].get('turn');now=self.clock()
        key=self._gesture_key(decision,plan)
        state=self.gesture_state.get(key)
        if state and state.get('turn')==turn and state.get('confirmed_at') is not None:
            age=now-state['confirmed_at']
            if age<self.repeat_window:
                state['count']=state.get('count',1)+1
                if state['count']<=2:
                    self.event('duplicate_gesture_suppressed',action=decision.action,gesture_kind=kind,
                        seconds=round(age,3),reason='identical gesture already applied')
                return False
        self.gesture_state[key]=dict(turn=turn,at=now,count=1,
            confirmed_at=(state or {}).get('confirmed_at') if state and state.get('turn')==turn else None)
        if len(self.gesture_state)>256:
            self.gesture_state={k:v for k,v in self.gesture_state.items() if v.get('turn')==turn}
        return True
    def tick(self,snapshot,*,before_send=None):
        if self.halted: return 'halted'
        if self.pending:return self.poll_pending(snapshot,before_send=before_send)
        turn=(snapshot['game_id'],snapshot['client']['turn'])
        if self.freeze_cooldown_key and (self.freeze_cooldown_key[:2]!=turn
                                         or self.clock()>=self.freeze_cooldown_until):
            self.freeze_cooldown_key=None
        from .lifecycle import owned_selection
        owned_choice=owned_selection(snapshot['client'])
        if self.ended==turn and not owned_choice:return 'waiting_next_turn'
        if self.budget_expired(snapshot['client']) and not self.recurrent_policy:
            self.ended=turn
            self._save_state()
            return 'waiting_budget_native_resolution'
        if self.peer_round:
            from .policy import require_peer_lobby
            require_peer_lobby(snapshot["view"])
            snapshot = dict(snapshot, action_profile=self.action_profile)
        snapshot=self._policy_snapshot(snapshot)
        bindings=bind_actions(snapshot)
        if (self.practical or self.peer_round) and not snapshot['client'].get('choices') and not snapshot['client'].get('interaction'):
            bindings=self._guarded_bindings(snapshot,bindings)
        if self.direct_dispatch:
            self.action_retries={k:v for k,v in self.action_retries.items() if k[:2]==turn}
        if self.recurrent_policy:
            remaining = snapshot['remaining_actions']
            bindings=tuple(b for b in bindings if b.kind=='end' or (
                1 + bool(b.branches) + bool(
                    b.kind!='magnetize' and (b.targets or any(branch[3] for branch in b.branches))
                ) <= remaining))
        elif self.action_profile == PLAYER150 and snapshot['remaining_actions']==1:
            targeted_spells={c['entity_id'] for c in snapshot['client'].get('hand',[])
                             if c['card_type'] in ('SPELL','BATTLEGROUND_SPELL')}
            bindings=tuple(b for b in bindings if not (b.targets and (
                b.kind=='play' and b.source in targeted_spells or self.direct_dispatch and b.kind=='hero_power')))
        budget_end = (self.peer_round and self.turn_counts.get(turn, {}).get('actions', 0) >= self.rules.actions
                      and bool(bindings) and all(b.kind == 'end' for b in bindings))
        cache_key=(state_stamp(snapshot),tuple(bindings),snapshot.get('used_actions'),snapshot.get('remaining_actions'))
        reused=bool(self.practical and snapshot.get('comparison')=='semantic-v1' and self.candidate and self.candidate[0]==cache_key)
        if reused and self.recurrent_policy:
            can_reuse=getattr(self.policy,'can_reuse_decision',None)
            reused=bool(can_reuse and can_reuse(self.candidate[1]))
        infer_start=time.perf_counter()
        decision=self.candidate[1] if reused else self.policy.decide(snapshot,bindings)
        model_inputs=self.candidate[2] if reused else getattr(self.policy,'last_inputs',None)
        if not reused and self.practical and decision.binding.targets:
            from .adaptive import direct_target_choice, prospective_target
            if direct_target_choice(snapshot, decision.binding, hero_powers=self.direct_dispatch):
                context=self._policy_snapshot(prospective_target(snapshot,decision),reserved=1)
                target=self.policy.decide(context,bind_actions(context))
                if target.binding.target not in decision.binding.targets:
                    raise Blocked('model selected an unauthorized gesture target')
                decision=replace(decision,binding=replace(decision.binding,target=target.binding.target))
                self.event('model_prospective_target',decision=asdict(target),approximation=context.get('approximation'))
        policy_ms=(time.perf_counter()-infer_start)*1000
        if self.practical and snapshot.get('comparison')=='semantic-v1':
            authorized=next((b for b in bindings if b.action==decision.action),None)
            exact=authorized==decision.binding
            prospective=bool(authorized and authorized.targets and decision.binding.target in authorized.targets
                and replace(decision.binding,target=authorized.target)==authorized)
            if (decision.game_id!=snapshot['game_id'] or decision.stamp!=state_stamp(snapshot)
                    or decision.action!=decision.binding.action or not (exact or prospective)):
                raise Blocked('model decision is inconsistent with current authorized bindings')
            if hasattr(self.policy,'sha') and decision.checkpoint_sha256!=self.policy.sha:
                raise Blocked('decision checkpoint identity differs from loaded policy')
        if self.practical:self.candidate=(cache_key,decision,model_inputs)
        if self.direct_dispatch and self.action_retries:
            retry_at=self.action_retries.get(self.direct_action_key(decision.binding,snapshot),0.)
            if self.clock()<retry_at:
                return 'waiting_for_action_retry'
        if (self.practical and not self.direct_dispatch and self.same_unsent_count>=2 and self.last_unsent_authorization is not None
                and self.unsent_authorization(decision,snapshot)==self.last_unsent_authorization):
            # Both attempts had zero client submissions. Reconsider immediately
            # when playback, the server cursor, or the chosen binding changes.
            return 'waiting_for_fresh_authorization_after_unsent_inputs'
        if (decision.binding.kind=='freeze' and self.freeze_cooldown_key
                and decision.binding.source==self.freeze_cooldown_key[2]):
            if not self.freeze_cooldown_noted:
                self.event('waiting_control_settle',control='freeze',source=decision.binding.source,
                           remaining_ms=round(max(0.,self.freeze_cooldown_until-self.clock())*1000,1))
                self.freeze_cooldown_noted=True
            return 'waiting_control_settle'
        self.event('decision_reused' if reused else 'model_decision',decision=asdict(decision),snapshot=compact_snapshot(snapshot) if self.practical else snapshot,policy_ms=policy_ms)
        if self.trace is not None:
            # Every separate model decision gets its own record, including a
            # repeated argmax after a visual retry. ``reused`` only means the
            # cache avoided a second forward pass; it does not collapse the
            # decision timeline.
            did=self.trace.decision(snapshot,decision,policy_ms=policy_ms,reused=reused,
                bindings=bindings,plan=None,
                seat=snapshot['client'].get('local_player_id'),role='environment' if budget_end else 'model',
                inputs=model_inputs)
            self.current_decision_id=did
            self.current_trace_stages=[]
        if (self.peer_round or self.recurrent_policy) and decision.binding.kind == 'end':
            if self.recurrent_policy:
                if not self.enable_input:return 'dry_run'
                self.policy.stand_down(decision,snapshot)
            self.ended = turn
            self._save_state()
            if self.trace is not None and self.current_decision_id:
                self.trace.execution(self.current_decision_id,snapshot=snapshot,plan=[],status='stood_down',
                                     channel='controller',outcome='waiting_for_next_turn')
            self.event('stand_down_until_turn_changes', game_id=turn[0], turn=turn[1],
                       reason='action_budget' if budget_end else 'policy_end')
            return 'waiting_next_turn'
        try:
            plan=self.geometry.plan(decision,snapshot)
        except Blocked as exc:
            if self.trace is not None and self.current_decision_id:
                self.trace.execution(self.current_decision_id,snapshot=snapshot,plan=[],status='blocked_before_gesture',
                    error=str(exc),timing=None,native_trace=None,outcome='blocked')
            raise
        if self.trace is not None and self.current_decision_id:
            self.trace.event('gesture_plan',decision_id=self.current_decision_id,plan=plan)
        if not self.enable_input: self.event('dry_run',plan=plan);return 'dry_run'
        if not self._gesture_allowed(decision,plan,snapshot):return 'duplicate_gesture_suppressed'
        try:
            snapshot=self._fresh(snapshot,before_send,decision.binding)
        except Blocked as exc:
            if self.direct_dispatch and isinstance(exc,HandGripUnavailable):
                self.wait_before_retry(decision.binding,snapshot)
            if self.trace is not None and self.current_decision_id:
                self.trace.execution(self.current_decision_id,snapshot=snapshot,plan=plan,
                                     status='blocked_before_gesture',error=str(exc),outcome='not_pressed')
            raise
        if decision.binding.kind=='choose' or snapshot['visual'].get('expanded_hand'):
            # The admission frame measures expanded hands and discovery rows.
            plan=self.geometry.plan(decision,snapshot)
        if not snapshot['visual'].get('admitted_stamp'):
            if self.practical and snapshot.get('comparison')=='semantic-v1':
                # Full model context can include an unrelated public opponent
                # summary update. The physical gesture is valid iff the exact
                # authorized binding still exists in the fresh executable state.
                current=next((b for b in bind_actions(snapshot) if b.action==decision.action),None)
                exact=current==decision.binding
                prospective=bool(current and current.targets and decision.binding.target in current.targets
                    and replace(decision.binding,target=current.target)==current)
                if not (exact or prospective):
                    raise Blocked('decision became stale before dispatch')
            elif state_stamp(snapshot)!=decision.stamp:
                raise Blocked('decision became stale before dispatch')
        self.pending=(decision,copy.deepcopy(compact_snapshot(snapshot) if self.practical else snapshot),self.clock());self.persist()
        self.pending_gesture_key=self._gesture_key(decision,plan)
        self.event('dispatch_intent',plan=plan)
        dispatched_at=self.clock()
        self._execute(plan,snapshot)
        if decision.binding.kind=='freeze':
            self.freeze_cooldown_key=(turn[0],turn[1],decision.binding.source)
            self.freeze_cooldown_until=dispatched_at+self.freeze_cooldown_seconds
            self.freeze_cooldown_noted=False
        return 'sent'
