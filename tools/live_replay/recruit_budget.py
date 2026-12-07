"""Count successful B24 rule actions only in a continuously witnessed turn."""

from legacy_protocol.model import Kind, Phase
from transactions import Result, submissions_since


def matching_submission(observation, transaction):
    before, action = transaction.before, transaction.action
    submissions = submissions_since(observation, before.log_position)
    if submissions is None or len(submissions) != 1:
        return False
    submitted = submissions[0]
    magnetic = action.interaction is not None and action.interaction.placement == "magnetize"
    origin = "server_choices" if action.kind == Kind.CHOOSE else "server_power"
    return any(r.origin == origin and r.kind == action.kind and r.source == action.source
               and (r.target == action.target or (magnetic and r.target is None))
               and r.sub_option_id == action.sub_option_id and (action.scope is None or r.scope == action.scope)
               and (action.kind != Kind.CHOOSE or r.block_type == f"CHOICE:{action.choice_id}")
               and r.started_at_log_position is not None and r.log_position is not None
               and submitted < r.started_at_log_position <= r.log_position <= observation.log_position
               for r in observation.resolutions)


class RecruitBudget:
    def __init__(self):
        self.scope = None
        self.observation = None
        self.used = None
        self.minions_bought = None
        self.freeze_presses = 0

    def observe(self, observation, *, session, match_token, pending=None, result=None):
        current_scope = (session, match_token, observation.build, observation.game_id,
                         observation.local_player_id)
        prior = self.observation
        self.observation = observation
        if (prior is None or self.scope != current_scope or not session or not match_token
                or observation.local_player_id is None
                or observation.log_position is None or prior.log_position is None
                or observation.log_position < prior.log_position):
            self.scope = current_scope
            self.used = self.minions_bought = None
            return None

        opens = observation.phase in (Phase.RECRUIT, Phase.CHOICE) and observation.ready and not observation.options_pending
        fresh_turn = (opens and observation.client_submissions and prior.phase == Phase.COMBAT and prior.turn is not None
                      and observation.turn == prior.turn + 1 and submissions_since(observation, prior.log_position) == ())
        if fresh_turn:
            self.used = self.minions_bought = 0
            self.freeze_presses = 0
            return self.used

        transaction = pending.transaction if pending is not None else None
        before = transaction.before if transaction is not None else None
        received = pending is not None and result in (Result.CONFIRMED, Result.PROCESSED)
        confirmed_hero = (received and transaction.action.kind == Kind.CHOOSE and before.interaction is not None
                          and before.interaction.choice_type == "MULLIGAN")
        if confirmed_hero and opens and observation.turn == 1 and matching_submission(observation, transaction):
            self.used = self.minions_bought = 0
            self.freeze_presses = 0
            return self.used
        if observation.turn is None or observation.turn != prior.turn:
            self.used = self.minions_bought = None
        if self.used is None:
            return None
        if received and transaction.action.kind != Kind.END:
            if before.turn == observation.turn and matching_submission(observation, transaction):
                self.used += pending.decision_cost
                if transaction.action.kind == Kind.FREEZE:
                    self.freeze_presses += 1
                if (self.minions_bought is not None and transaction.action.kind == Kind.BUY
                        and transaction.timewarp is None):
                    kind = next((card.card_type for card in before.shop if card.entity_id == transaction.action.source), None)
                    if kind == 'MINION':
                        self.minions_bought += 1
                    elif kind not in ('SPELL', 'BATTLEGROUND_SPELL'):
                        self.minions_bought = None
            else:
                self.used = self.minions_bought = None
        elif result in (Result.DEVIATED, Result.STALE, Result.RETIRED):
            self.used = self.minions_bought = None
        elif (pending is None or result in (Result.CONFIRMED, Result.UNSENT)) and submissions_since(observation, prior.log_position) != ():
            self.used = self.minions_bought = None
        return self.used
