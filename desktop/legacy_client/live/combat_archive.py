"""Public combat evidence. Opening copies and attack frames have different timing."""
from dataclasses import asdict
from .builds import LOG_BUILDS


def opponent_alive(state,frame):
    """Prefer the explicit ghost flag, then the public non-combat hero's health."""
    flag=frame.get('opponent_ghost')
    if flag in ('0','1'):return flag=='0'
    pid=frame['opponent']
    if pid is None:return None
    player=state.entities.get(state.players.get(pid))
    if player and player.tags.get('PLAYSTATE') in ('PLAYING','1'):return True
    heroes=[e.card() for e in state.entities.values()
            if e.tags.get('PLAYER_ID')==str(pid) and 'PLAYER_LEADERBOARD_PLACE' in e.tags
            and e.tags.get('BACON_COMBAT_PHASE_HERO')!='1' and e.card().card_type=='HERO'
            and e.card().zone in ('PLAY','SETASIDE')]
    if len(heroes)==1 and heroes[0].health is not None:return heroes[0].health>0
    return None


def combat_frame(state):
    pid=state.local_player_id;player=state.entities.get(state.players.get(pid));tags=player.tags if player else {}
    cards=[e.card() for e in state.entities.values()]
    heroes=[c for c in cards if c.card_type=='HERO' and c.zone=='PLAY' and
            c.tags.get('BACON_COMBAT_PHASE_HERO')=='1' and c.controller!=pid]
    reasons=[]
    if tags.get('PLAYSTATE')!='PLAYING':reasons.append('local player is not explicitly playing')
    current=tags.get('BACON_CURRENT_COMBAT_PLAYER_ID')
    if current is not None and str(current)!=str(pid):reasons.append('client is showing another player combat')
    hero=heroes[0] if len(heroes)==1 else None
    if hero is None:reasons.append('combat opponent hero identity is ambiguous')
    opponent=int(hero.tags['PLAYER_ID']) if hero and str(hero.tags.get('PLAYER_ID','')).isdigit() else None
    owner=hero.controller if hero else None
    # PLAYER_ID is stable leaderboard identity. CONTROLLER is the temporary
    # combat/Bob-side owner (14 in the actual 254477 corpus), not that player ID.
    def board(controller):
        if controller is None:return []
        return [asdict(c) for c in sorted((c for c in cards if c.controller==controller and c.zone=='PLAY'
                    and c.card_type=='MINION'),key=lambda c:(c.position,c.entity_id))]
    own,other=board(pid),board(owner)
    if pid is None or opponent is None or opponent==pid or owner==pid:reasons.append('combat player mapping is incomplete')
    for name,values in [('own',own),('opponent',other)]:
        if not values:reasons.append(name+' board absent at an attack boundary')
        if len(values)>7 or [c['position'] for c in values]!=list(range(1,len(values)+1)):
            reasons.append(name+' board positions are incomplete')
        if any(not c['card_id'] for c in values):reasons.append(name+' card identity missing')
    return dict(game=state.generation,turn=tags.get('TURN'),build=state.build,local_player=pid,
        opponent=opponent,combat_opponent_controller=owner,own=own,opponent_board=other,
        opponent_ghost=(hero.tags.get('OPPONENT_SIDE_GHOSTLY') if hero else None),
        timing='before_first_observed_attack',opening_effects_completion='not_certified',public_only=True,
        structural_check_passed=not reasons,exclusion_reasons=reasons,
        model_memory_compatible=False,training_library_eligible=False)

def public_opening(state, created):
    """The 258741 copy transaction closes before either side's opening abilities."""
    if str(state.build) not in LOG_BUILDS or not created:
        return None
    frame = combat_frame(state)
    player = state.entities.get(state.players.get(state.local_player_id))
    if not frame['structural_check_passed'] or player is None:
        return None
    tags = player.tags
    if (tags.get('BACON_CURRENT_COMBAT_PLAYER_ID') != str(state.local_player_id)
            or tags.get('NEXT_OPPONENT_PLAYER_ID') != str(frame['opponent'])):
        return None
    cards = frame['opponent_board']
    origins = [card['tags'].get('COPIED_FROM_ENTITY_ID') for card in cards]
    if (not all(str(value).isdigit() and int(value) > 0 for value in origins)
            or len(set(origins)) != len(cards)
            or any(card['entity_id'] not in created or card['attack'] is None
                   or card['health'] is None or card['health'] <= 0 for card in cards)):
        return None
    return frame


def project_opening(cards, catalog):
    """Use revealed stats and in-play keywords; private instance counters remain estimates."""
    from .contracts import Blocked
    from .projection import card_minion

    board = []
    for card in cards:
        definition = catalog.get(card['card_id'])
        if definition is None:
            return []
        tags = dict(card['tags'])
        if 'ATK' not in tags or 'HEALTH' not in tags:
            return []
        races = definition.get('races', ())
        tags.setdefault('CARDRACE', ','.join(races) or 'NONE')
        tier = card.get('tier') or definition.get('tier', 0)
        try:
            unit = card_minion(dict(card, tier=tier, tags=tags), races)
        except Blocked:
            return []
        unit['attached'] = 0
        unit['shield_hits'] = int('DIVINE_SHIELD' in unit['keywords'])
        unit['golden'] = bool(unit['golden'] or definition.get('normal'))
        board.append(unit)
    return board
