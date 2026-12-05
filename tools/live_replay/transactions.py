"""Bind a single already-validated candidate to its client snapshot and receipt."""

from dataclasses import dataclass, replace
from enum import StrEnum

from legacy_protocol.model import Action, Kind, Observation, Phase
from legacy_protocol.verification import Status, accepts_processed, verify
from model_actions import targeted_spell
from timewarp import TimewarpOffer, exit_confirmed, open_purchase_confirmed, purchase_covered_by_followup


class Result(StrEnum):
    CONFIRMED = "confirmed"
    PROCESSED = "processed"
    DEVIATED = "deviated"
    UNSENT = "unsent"
    UNRESOLVED = "unresolved"
    STALE = "stale"
    RETIRED = "retired_unverified"


def submissions_since(observation, position):
    floor = observation.client_submission_floor
    if (floor is None or position is None or observation.log_position is None
            or not floor <= position <= observation.log_position):
        return None
    return tuple(cursor for cursor in observation.client_submissions if cursor > position)


def _different_purchase(action, before, after):
    sent = after.client_option_submission
    if (sent is None or sent.target is None or sent.target == action.source or sent.position != 0
            or after.client_submission_position != sent.log_position or before.turn is None or before.turn != after.turn
            or submissions_since(after, before.log_position) != (sent.log_position,)):
        return False
    alternatives = [candidate for candidate in before.actions
                    if candidate.kind == Kind.BUY and candidate.source == sent.target
                    and candidate.option_id == sent.option_id and candidate.sub_option_id == sent.sub_option_id
                    and candidate.authorization_source is not None]
    if len(alternatives) != 1:
        return False
    roots = [receipt for receipt in after.resolutions if receipt.origin == "server_power" and receipt.kind == Kind.BUY
             and receipt.started_at_log_position is not None and receipt.log_position is not None
             and sent.log_position < receipt.started_at_log_position <= receipt.log_position <= after.log_position]
    if len(roots) != 1 or not roots[0].complete or roots[0].source != sent.target:
        return False
    return verify(alternatives[0], before, after).status == Status.CONFIRMED


@dataclass(frozen=True)
class Transaction:
    session: str
    before: Observation
    action: Action
    placement: int | None = None
    timewarp: TimewarpOffer | None = None
    match_token: str | None = None

    @classmethod
    def bind(cls, session, observation, action, expected_build, *, placement=None, timewarp=None, match_token=None):
        if not session or observation.build not in (expected_build, expected_build.rsplit(".", 1)[-1]):
            raise ValueError("Could not bind the witnessed client build and log session")
        if (action.kind in (Kind.CANCEL, Kind.REORDER, Kind.ENTER, Kind.DISMISS, Kind.WAIT)
                or (action.kind == Kind.END and action.evidence != "verified_phase_wait")
                or observation.mode != "GT_BATTLEGROUNDS" or observation.phase not in (Phase.CHOICE, Phase.RECRUIT)
                or observation.local_player_id is None or not observation.ready or observation.options_pending
                or observation.client_task_list is not None
                or observation.log_position is None or observation.actions.count(action) != 1):
            raise ValueError("Candidate lacks one current client authorization")
        if placement is not None and (action.kind != Kind.PLAY or type(placement) is not int or placement < 0):
            raise ValueError("Invalid model placement")
        source = next((card for card in observation.hand if card.entity_id == action.source), None)
        if (action.kind == Kind.PLAY and source is not None and source.card_type == "MINION"
                and not (action.interaction and action.interaction.placement == "magnetize")):
            if (placement is None or placement > len(observation.board)
                    or (action.position is not None and action.position != placement + 1)):
                raise ValueError("The requested minion placement disagrees with current authorization")
        if timewarp is not None and (timewarp.game_id != observation.game_id or timewarp.revision != observation.revision
                                    or (action != timewarp.leave and sum(q.authorized == action for q in timewarp.quotes) != 1)):
            raise ValueError("Timewarp purchase or exit does not belong to the held visit")
        return cls(session, observation, action, placement=placement, timewarp=timewarp, match_token=match_token)

    def still_authorized(self, session, current):
        """Only for the immediate pre-submit check. An input is never retried here."""
        if session != self.session or current.game_id != self.before.game_id:
            return False
        if (not current.ready or current.options_pending or current.revision != self.before.revision
                or current.phase != self.before.phase or current.turn != self.before.turn
                or current.build != self.before.build or current.mode != self.before.mode
                or current.client_task_list is not None
                or current.client_submission_position != self.before.client_submission_position
                or current.local_player_id != self.before.local_player_id):
            return False
        return current.actions.count(self.action) == 1

    def same_log_context(self, session, after):
        return (session == self.session and after.game_id == self.before.game_id
                and after.local_player_id == self.before.local_player_id and after.build == self.before.build
                and after.mode == self.before.mode and after.revision >= self.before.revision
                and after.log_position is not None and after.log_position >= self.before.log_position)

    def observe(self, session, after, *, guard_proved_unsent=False, current_timewarp=None, remaining_chronum=None):
        if not self.same_log_context(session, after):
            return Result.STALE, "client_context_changed"
        if (guard_proved_unsent and after.ready and not after.options_pending
                and after.client_task_list is None):
            # No button-down was sent. A later log cursor, even with an
            # externally submitted matching option, cannot make it our input.
            return Result.UNSENT, "guard_stopped_before_first_input"
        checked = self.action
        if self.placement is not None and any(
            card.entity_id == checked.source and card.card_type == "MINION" for card in self.before.hand
        ):
            # The Power option can authorize a card without listing every gap.
            # Bind the model's requested gap into the receipt, leaving the
            # originally advertised option intact for reauthorization.
            checked = replace(checked, position=self.placement + 1)
        if (checked.kind == Kind.CHOOSE and checked.choice_id is not None
                and (after.interaction is None or after.interaction.request_id != checked.choice_id)
                and any(r.origin == "server_choices" and r.complete and r.kind == Kind.CHOOSE
                        and r.block_type == f"CHOICE:{checked.choice_id}" and r.source != checked.source
                        and r.choice_owner == after.local_player_id and r.started_at_log_position is not None
                        and r.log_position is not None
                        and self.before.log_position < r.started_at_log_position <= r.log_position <= after.log_position
                        for r in after.resolutions)):
            return Result.DEVIATED, "server_acknowledged_a_different_choice_in_the_same_request"
        if (self.timewarp is None and checked.kind == Kind.BUY and checked.authorization_source is not None
                and _different_purchase(checked, self.before, after)):
            return Result.DEVIATED, "submitted_purchase_reached_a_different_shop_entity"
        result = verify(checked, self.before, after)
        context = after.interaction
        if (self.timewarp is None and checked.kind == Kind.PLAY and after.phase == Phase.CHOICE
                and after.turn == self.before.turn and after.ready and not after.options_pending
                and after.client_task_list is None and context is not None and context.choice_type == "GENERAL"
                and context.protocol == "server_single" and context.owner == after.local_player_id
                and context.source_entity == checked.source and after.choices
                and "matching_receipt" in result.proofs
                and any(c.entity_id == checked.source and c.card_type in ("SPELL", "BATTLEGROUND_SPELL")
                        for c in self.before.hand)
                and all(c.entity_id != checked.source for c in after.hand)):
            return Result.PROCESSED, "played_spell_consumed_and_its_owned_followup_is_ready"
        if (targeted_spell(self.before, checked) and all(card.entity_id != checked.source for card in after.hand)
                and any(r.origin == "server_power" and r.complete and r.kind == Kind.PLAY and r.source == checked.source
                        and r.target is not None and r.target != checked.target and r.started_at_log_position is not None
                        and r.log_position is not None
                        and self.before.log_position < r.started_at_log_position <= r.log_position <= after.log_position
                        for r in after.resolutions)):
            return Result.DEVIATED, "matched_spell_source_reached_a_different_target"
        if self.timewarp is not None:
            if self.action == self.timewarp.leave:
                if current_timewarp is None and exit_confirmed(self.before, after, self.timewarp, result):
                    return Result.CONFIRMED, "timewarp_left_with_matching_receipt"
                if result.status == Status.CONFIRMED:
                    return Result.UNRESOLVED, "timewarp_exit_unverified"
            else:
                if open_purchase_confirmed(self.action, self.before, after, self.timewarp, current_timewarp, result):
                    return Result.CONFIRMED, "timewarp_tile_removed_after_matching_chronum_payment"
                if (current_timewarp is None and remaining_chronum is not None
                        and purchase_covered_by_followup(self.action, self.before, after, self.timewarp,
                                                        remaining_chronum, result)):
                    return Result.PROCESSED, "timewarp_payment_confirmed_and_followup_is_ready"
                if result.status == Status.CONFIRMED or "matching_receipt" in result.proofs:
                    return Result.UNRESOLVED, "timewarp_open_offer_or_chronum_payment_unverified"
        if result.status == Status.CONFIRMED:
            return Result.CONFIRMED, result.reason
        if (self.timewarp is None and after.ready and not after.options_pending
                and after.client_task_list is None and result.status == Status.RESOLVED):
            if "placement_deviated" in result.proofs:
                return Result.DEVIATED, result.reason
            if "placement_unobservable" not in result.proofs and accepts_processed(checked, self.before, after, result):
                return Result.PROCESSED, result.reason
        return Result.UNRESOLVED, result.reason

    def has_new_recruit_turn(self, session, after, *, match_token=None):
        prior = self.before
        if self.match_token is not None and match_token != self.match_token:
            return False
        same_stream = session == self.session and after.game_id == prior.game_id
        if same_stream:
            newer = (after.revision > prior.revision and after.log_position is not None
                     and after.log_position > prior.log_position)
        else:
            # A reconnect can reconstruct the same server game with new local IDs/cursors.
            newer = bool(self.match_token and after.log_position is not None)
        return (newer and after.local_player_id == prior.local_player_id and after.build == prior.build
                and after.mode == prior.mode and after.phase == Phase.RECRUIT and after.ready
                and not after.options_pending and after.interaction is None and after.client_task_list is None
                and after.actions and not any(w.startswith("state_health:") for w in after.warnings)
                and after.turn is not None
                and prior.turn is not None and after.turn > prior.turn)
