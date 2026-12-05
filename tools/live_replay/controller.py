"""Single in-flight B24 action, independent of the platform input driver."""

from dataclasses import dataclass, field, replace

import numpy as np

from geometry import current_frame, plan
from legacy_protocol.model import Observation
from model_actions import Intent
from recruit_budget import RecruitBudget
from timewarp import TimewarpPayment
from transactions import Result, Transaction


@dataclass(frozen=True)
class PendingInput:
    index: int
    transaction: Transaction
    guard_proved_unsent: bool
    awaiting_confirmation: bool
    decision_cost: int = 1
    sequence: int = 0


@dataclass(frozen=True)
class DecisionInputs:
    """Model inputs and the complete action binding for one observed state."""

    observation: Observation
    features: np.ndarray
    cards: np.ndarray
    mask: np.ndarray
    bindings: dict[int, Intent]
    followups: dict[int, "DecisionInputs"] = field(default_factory=dict)


@dataclass(frozen=True)
class Step:
    state: str
    detail: str
    index: int | None = None
    result: Result | None = None


class Controller:
    def __init__(self, policy, dispatch, build, *, audit=None):
        self.policy = policy
        self.dispatch = dispatch
        self.build = build
        self.pending = None
        self.paused = False
        self.last_frame = None
        self.last_capture = None
        self.budget = RecruitBudget()
        self.audit = audit
        self.issued = 0

    def record(self, event, pending=None, **facts):
        if self.audit is None:
            return
        if pending is not None:
            transaction = pending.transaction
            before, action = transaction.before, transaction.action
            facts = {"sequence": pending.sequence, "model_index": int(pending.index), "rule_actions": pending.decision_cost,
                     "session": transaction.session, "match": transaction.match_token, "game": before.game_id,
                     "build": before.build, "turn": before.turn, "decision_cursor": before.log_position,
                     "action": action.kind, "source": action.source, "target": action.target,
                     "placement": transaction.placement, "option": action.option_id, "request": action.choice_id, **facts}
        self.audit.write(event, **facts)

    def deliver(self, gesture, pending, *, if_unsent):
        try:
            sent = self.dispatch(gesture) is not False
        except (OSError, RuntimeError) as error:
            self.record("input", pending, stage=gesture.kind, outcome="unverified", error_type=type(error).__name__)
            raise
        if not sent:
            # False is reserved for a platform guard with proof that no button-down occurred.
            self.pending = if_unsent
        outcome = "waiting_for_phase" if gesture.kind == "wait" else "dispatched"
        self.record("input", pending, stage=gesture.kind, outcome=outcome if sent else "proved_unsent")
        return sent

    def step(self, observation, frame, *, foreground, now, decision=None, timewarp=None):
        """Consume one fresh screen/log pair and perform at most one input stage."""
        if (frame is None or frame.log_position is None
                or not current_frame(frame, observation, foreground=foreground, now=now)):
            return Step("waiting", "current_screen_or_log_not_witnessed")
        pending = self.pending
        if pending is not None:
            if self.last_capture is not None and frame.observed_at <= self.last_capture:
                return Step("waiting", "current_screen_has_not_advanced", pending.index)
            try:
                result, detail = self.recover_recruit(observation, frame, foreground=foreground, now=now,
                                                      current_timewarp=timewarp)
            except OSError:
                # A receipt that could not be recorded leaves the transaction in flight.
                return Step('waiting', 'pending_action_receipt_unwritable', pending.index)
            self.budget.observe(observation, session=frame.session, match_token=frame.match_token,
                                pending=pending, result=result)
            if result != Result.UNRESOLVED:
                return Step("receipt", detail, pending.index, result)
            if pending.awaiting_confirmation and frame.selected == (pending.transaction.action.source,):
                try:
                    if not self.confirm_choice(observation, frame, foreground=foreground, now=now):
                        return Step("waiting", "confirmation_guard_stopped_before_input", pending.index)
                except ValueError as error:
                    return Step("waiting", str(error), pending.index)
                except (OSError, RuntimeError):
                    return Step("waiting", "confirmation_delivery_unverified", pending.index)
                return Step("confirming", "matching_choice_selected", pending.index)
            return Step("waiting", detail, pending.index, result)
        self.budget.observe(observation, session=frame.session, match_token=frame.match_token)
        if self.paused:
            return Step("paused", "paused_between_actions")
        if decision is None or decision.observation is not observation:
            return Step("waiting", "missing_current_model_inputs")
        try:
            index = self.issue(observation, frame, decision.features, decision.cards, decision.mask,
                               decision.bindings, foreground=foreground, now=now, timewarp=timewarp,
                               followups=decision.followups)
        except ValueError as error:
            return Step("waiting", str(error))
        except (OSError, RuntimeError):
            if self.pending is None:
                raise
            return Step("waiting", "input_delivery_unverified", self.pending.index)
        if self.pending.guard_proved_unsent:
            return Step("guarded", "guard_stopped_before_first_input", index)
        return Step("dispatched", "awaiting_client_receipt", index)

    def issue(self, observation, frame, features, cards, mask, bindings, *, foreground, now, timewarp=None,
              followups=None):
        if self.paused or self.pending is not None:
            raise RuntimeError("A paused or unresolved transaction blocks new input")
        followups = followups or {}
        if bindings.keys() & followups.keys() or set(np.flatnonzero(mask)) != bindings.keys() | followups.keys():
            raise ValueError("Every legal inference action needs one verified client binding")
        token = frame.session, observation.game_id, observation.revision, observation.log_position
        if (self.last_frame == token
                or (self.last_capture is not None and frame.observed_at <= self.last_capture)):
            raise ValueError("A new action needs a fresh observed frame")
        chosen = self.policy.choose(features, cards, mask)
        selection = followups.get(chosen)
        if selection is None:
            executed = chosen
            intent = bindings.get(executed)
        else:
            if (selection.observation is not observation or selection.followups
                    or set(np.flatnonzero(selection.mask)) != selection.bindings.keys()):
                raise ValueError("The second model decision has no complete binding to the current frame")
            executed = self.policy.choose(selection.features, selection.cards, selection.mask)
            intent = selection.bindings.get(executed)
        if intent is None or intent.index != executed:
            raise ValueError("B24 returned an unbound client action")
        transaction = Transaction.bind(frame.session, observation, intent.action, self.build,
                                       placement=intent.placement, timewarp=timewarp, match_token=frame.match_token)
        gesture = plan(intent, transaction, observation, frame, foreground=foreground, now=now)
        cost = 2 if selection is not None else 1
        pending = PendingInput(chosen, transaction, False, gesture.kind == "select", cost, self.issued + 1)
        self.record("intent", pending, executed_index=int(executed), stage=gesture.kind,
                    start=gesture.start, end=gesture.end, frame_age_ms=round((now - frame.observed_at) * 1000, 2))
        self.issued = pending.sequence
        self.last_frame = token
        self.last_capture = frame.observed_at
        self.pending = pending
        unsent = replace(pending, guard_proved_unsent=True, awaiting_confirmation=False)
        self.deliver(gesture, pending, if_unsent=unsent)
        return chosen

    def confirm_choice(self, current, frame, *, foreground, now):
        pending = self.pending
        if pending is None or not pending.awaiting_confirmation:
            raise RuntimeError("No qualified choice selection awaiting confirmation")
        intent = Intent(pending.index, pending.transaction.action)
        gesture = plan(intent, pending.transaction, current, frame, foreground=foreground,
                       now=now, confirm_choice=True)
        self.record("confirmation_intent", pending, stage=gesture.kind, start=gesture.start, cursor=current.log_position)
        self.last_capture = frame.observed_at
        self.pending = replace(pending, awaiting_confirmation=False)
        return self.deliver(gesture, self.pending, if_unsent=pending)

    def update(self, session, after, *, current_timewarp=None, remaining_chronum=None, log_only=False):
        if self.pending is None:
            return None
        result, reason = self.pending.transaction.observe(
            session, after, guard_proved_unsent=self.pending.guard_proved_unsent, current_timewarp=current_timewarp,
            remaining_chronum=remaining_chronum,
        )
        if result != Result.UNRESOLVED:
            self.record("receipt", self.pending, outcome=result, reason=reason, observed_cursor=after.log_position,
                        log_only=log_only)
        if result in (Result.CONFIRMED, Result.PROCESSED, Result.DEVIATED, Result.UNSENT):
            self.pending = None
            if result == Result.UNSENT:
                self.last_frame = None
        if result in (Result.STALE, Result.DEVIATED):
            self.paused = True
        return result, reason

    def observe_receipt(self, session, match_token, after):
        """Read a pending server result without qualifying another input."""
        pending = self.pending
        if pending is None:
            return Step('waiting', 'current_screen_or_log_not_witnessed')
        prior = pending.transaction
        if pending.awaiting_confirmation or prior.timewarp is not None:
            return Step('waiting', 'current_screen_needed_for_pending_action', pending.index)
        if not match_token or match_token != prior.match_token or not prior.same_log_context(session, after):
            return Step('waiting', 'pending_action_log_context_not_witnessed', pending.index)
        try:
            result, reason = self.update(session, after, log_only=True)
        except OSError:
            return Step('waiting', 'pending_action_receipt_unwritable', pending.index)
        if result == Result.UNRESOLVED:
            return Step('waiting', reason, pending.index, result)
        self.budget.observe(after, session=session, match_token=match_token, pending=pending, result=result)
        return Step('receipt', reason, pending.index, result)

    def recover_recruit(self, current, frame, *, foreground, now, current_timewarp=None):
        """Rejoin a later actionable turn without treating the old action as successful."""
        pending = self.pending
        if pending is None or not current_frame(frame, current, foreground=foreground, now=now):
            raise ValueError("Recovery needs one fresh client frame for a pending input")
        if self.last_capture is not None and frame.observed_at <= self.last_capture:
            raise ValueError("Recovery cannot use an old screen capture")
        prior = pending.transaction
        if prior.match_token is not None and frame.match_token != prior.match_token:
            self.record("receipt", pending, outcome=Result.STALE, reason="client_match_identity_changed",
                        observed_cursor=current.log_position)
            self.paused = True
            return Result.STALE, "client_match_identity_changed"
        clean_later_turn = (not frame.selected and
                            prior.has_new_recruit_turn(frame.session, current, match_token=frame.match_token))
        if clean_later_turn and (frame.session != prior.session or current.game_id != prior.before.game_id):
            self.record("receipt", pending, outcome=Result.RETIRED, reason="unverified_input_dropped_after_same_match_reconnect",
                        observed_cursor=current.log_position)
            self.pending = None
            return Result.RETIRED, "unverified_input_dropped_after_same_match_reconnect"
        remaining_chronum = None
        if isinstance(current_timewarp, TimewarpPayment):
            if current_timewarp.matches(frame, current):
                remaining_chronum = current_timewarp.balance
            current_timewarp = None
        result, reason = self.update(frame.session, current, current_timewarp=current_timewarp,
                                     remaining_chronum=remaining_chronum)
        if result != Result.UNRESOLVED:
            return result, reason
        if not clean_later_turn:
            return result, reason
        self.record("receipt", pending, outcome=Result.RETIRED, reason="unverified_input_dropped_on_new_recruit_turn",
                    observed_cursor=current.log_position)
        self.pending = None
        return Result.RETIRED, "unverified_input_dropped_on_new_recruit_turn"

    def pause(self):
        self.paused = True
        self.record("pause_requested", self.pending)

    def recruit_actions_used(self, frame, observation, *, foreground, now):
        if (self.pending is not None or frame.log_position is None
                or not current_frame(frame, observation, foreground=foreground, now=now)):
            return None
        return self.budget.observe(observation, session=frame.session, match_token=frame.match_token)

    def resume(self):
        if self.pending is not None:
            raise RuntimeError("Previous client result remains unresolved")
        self.record("resumed")
        self.paused = False
