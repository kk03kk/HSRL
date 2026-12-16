"""Incremental byte logs, complete lines only, explicit reset/session boundaries."""
import datetime as dt
from functools import lru_cache
import mmap
import os
from pathlib import Path
import re
import time
from .builds import LOG_BUILDS
from .contracts import Blocked
from .legacy_protocol.power import PowerState

# The client can end a spectator game and remain in spectator mode.
SPECTATOR_BANNER = re.compile(rb'=== ((?:Begin|Start|End) Spectat(?:ing(?: [^=\r\n]+)?|or (?:Game|Mode))) ===')


def spectating_before_game(path, offset):
    """A latest-game seek skips the spectator banner preceding CREATE_GAME."""
    if not offset:
        return False
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        last = None
        for match in SPECTATOR_BANNER.finditer(raw, 0, offset):
            last = match[1]
    return last is not None and last != b'End Spectator Mode'

class RawState(PowerState):
    options_position=0
    options_turn=None
    def _options(self,body):
        if re.fullmatch(r'id=\d+',body):
            self.options_position=self.power_lines
            player=self.entities.get(self.players.get(self.local_player_id))
            turn=player.tags.get('TURN','') if player else ''
            self.options_turn=int(turn) if str(turn).isdecimal() else None
        super()._options(body)
        # Preserve denied target identity for observation/price reconstruction;
        # denied targets never enter the legal `targets` list.
        match=re.match(r'target \d+ entity=(.*?) error=(\w+)',body)
        recipient=self.current_sub_option if self.current_sub_option is not None else self.current_option
        if match and recipient is not None:
            eid=self.resolve(match[1])
            if eid is not None:recipient.setdefault('target_rows',[]).append(dict(entity=eid,error=match[2]))

    def _choices(self,body):
        previous=self.choice
        super()._choices(body)
        if self.choice is not None and self.choice is not previous:
            owner=self.choice['owner']
            player=self.entities.get(self.players.get(owner))
            turn=player.tags.get('TURN','') if player else ''
            self.choice.update(log_position=self.power_lines,turn=int(turn) if str(turn).isdecimal() else None)

class Tail:
    def __init__(self,path):
        self.path=Path(path);self.offset=0;self.pending=b'';self.identity=None;self.first_line=True
    def poll(self):
        with self.path.open('rb') as stream:
            stat=os.fstat(stream.fileno());identity=(stat.st_dev,stat.st_ino)
            reset=self.identity is not None and (self.identity!=identity or stat.st_size<self.offset)
            if reset:self.offset=0;self.pending=b'';self.first_line=True
            self.identity=identity
            stream.seek(self.offset);chunk=stream.read(4*1024*1024);self.offset=stream.tell()
            size=os.fstat(stream.fileno()).st_size
        rows=(self.pending+chunk).split(b'\n');self.pending=rows.pop()
        if self.first_line and rows:
            rows[0]=rows[0].removeprefix(b'\xef\xbb\xbf');self.first_line=False
        current=self.path.stat()
        self.mtime_ns=current.st_mtime_ns
        same=(current.st_dev,current.st_ino)==identity and current.st_size==size
        return reset,[r.rstrip(b'\r').decode('utf-8',errors='strict') for r in rows],same and self.offset==size and not self.pending

@lru_cache(maxsize=256)
def _second_candidates(anchor,h,m,s):
    base=dt.datetime.fromtimestamp(anchor).replace(hour=h,minute=m,second=s,microsecond=0)
    return tuple((base+dt.timedelta(days=d)).timestamp() for d in (-1,0,1))


def line_time(line,anchor):
    match=re.match(r'^[DIWE] (\d{2}):(\d{2}):(\d{2})\.(\d+)',line)
    if not match: return None
    h,m,s=map(int,match.group(1,2,3))
    fraction=int(match[4][:6].ljust(6,'0'))/1_000_000
    return min((v+fraction for v in _second_candidates(anchor,h,m,s)),key=lambda v:abs(v-anchor))

class LogReader:
    def __init__(self,game_dir,player_id=None):
        self.game_dir=Path(game_dir);self.player_id=player_id;self.session=None
        self.state=RawState(player_id);self.tails={};self.epoch=0;self.latest_time=None
        self.history_complete=False;self.caught_up=False
        self.power_uses={};self.seen_boards={};self.last_opponent=None;self._generation=0;self._receipt=None;self.trinket_slots={}
        self.combat_seen=False
        self.minion_purchases={}
        self.freeze_submitted_turns=set()
        self.gold_spent={}
        self.choice_sends={}
        self.market_debits={}
        self.active_send=None
        self.awaiting_debit=None
        self.encounter_turns={};self._encounter_recorded_turn=None;self._opening_copy=None;self._attacked_turn=None
        self.connection='unknown'
        self.network=None
        self.created_at=None
        self.spectator_state=None
        self.start_latest=False;self.game_offset=0
        self.last_complete_poll_at=None
        self._observation=None
        self.public_observation=None
    @property
    def spectating(self):
        return self.spectator_state == 'watching'

    def feed(self,line,source='power',anchor=None):
        self._observation=None
        if source == 'power' and ' Spectat' in line:
            marker = SPECTATOR_BANNER.search(line.encode('utf-8'))
            if marker:
                self.spectator_state = 'left' if marker[1] == b'End Spectator Mode' else 'watching'
                self.history_complete = False
        if source=='network':
            if self.start_latest:
                from network_lifecycle import NetworkLifecycle
                if self.network is None:self.network=NetworkLifecycle()
                self.network.feed(line,anchor if anchor is not None else time.time())
            if 'Network.OnGameServerDisconnectEvent()' in line:self.connection='disconnected'
            elif 'Network.GotoGameServe()' in line:self.connection='connecting'
            elif 'Network.OnGameServerConnectEvent()' in line and 'error code ' in line:
                # A separate "socket error: Success" diagnostic follows this
                # event. Input becomes eligible only after the game setup.
                self.connection='restoring' if 'error code ERROR_OK' in line else 'disconnected'
            elif 'GameMgr.OnGameSetup()' in line and self.connection!='disconnected':
                self.connection='connected'
            return
        track_spend = ('GameState.DebugPrintPower()' in line and 'TAG_CHANGE' in line
                       and 'tag=NUM_RESOURCES_SPENT_THIS_GAME ' in line)
        if track_spend:
            owner = self.state.entities.get(self.state.players.get(self.state.local_player_id))
            previous = int(owner.tags.get('NUM_RESOURCES_SPENT_THIS_GAME', 0)) if owner else None
        debit_line = (self.awaiting_debit is not None and source == 'power' and
                      'GameState.DebugPrintPower()' in line and 'TAG_CHANGE' in line and 'tag=RESOURCES_USED ' in line)
        debit_player = self.state.entities.get(self.state.players.get(self.state.local_player_id)) if debit_line else None
        old_used = int(debit_player.tags.get('RESOURCES_USED', 0)) if debit_player else None
        self.state.feed(line,source=source)
        if self._generation!=self.state.generation:
            if self.spectator_state == 'left':
                self.spectator_state = None
            self.history_complete = not self.spectating
            self.created_at=line_time(line,anchor if anchor is not None else time.time())
            self.state.options_position=0
            self.state.options_turn=None
            self._generation=self.state.generation;self.power_uses={};self.seen_boards={};self.last_opponent=None;self._receipt=None;self.combat_seen=False;self.trinket_slots={}
            self.minion_purchases.clear()
            self.freeze_submitted_turns.clear()
            self.gold_spent.clear()
            self.choice_sends.clear()
            self.market_debits.clear()
            self.active_send=self.awaiting_debit=None
            self.encounter_turns={};self._encounter_recorded_turn=None;self._opening_copy=None;self._attacked_turn=None
        if source=='power' and 'GameState.DebugPrintPower()' in line:
            slot=re.search(r'FULL_ENTITY - Creating ID=(\d+) CardID=BG30_Trinket_(1st|2nd)(?:\s|$)',line)
            if slot:self.trinket_slots[int(slot[1])]=0 if slot[2]=='1st' else 1
        game=self.state.entities.get(self.state.game_entity)
        if source=='power' and 'GameState.SendOption()' in line:
            sent=self.state.last_option_submission
            turn=self.state.options_turn
            if sent and sent['log_position']==self.state.power_lines and isinstance(turn,int):
                entity=self.state.entities.get(sent['source'])
                if (entity and 'lockall' in (entity.card_id or '').lower() and sent['sub_option_id']==-1
                        and sent['target']==0 and sent['owner'] is not None and entity.card().controller==sent['owner']):
                    self.freeze_submitted_turns.add(turn)
        if track_spend and owner and previous is not None and game and self.history_complete:
            turn = owner.tags.get('TURN')
            total = int(owner.tags.get('NUM_RESOURCES_SPENT_THIS_GAME', 0))
            if (str(turn).isdigit() and game.tags.get('BACON_ALT_TAVERN_IN_PROGRESS') != '1'
                    and game.tags.get('BACON_IN_COMBAT_PHASE') != '1' and total != previous):
                turn = int(turn)
                old = self.gold_spent.get(turn, 0)
                self.gold_spent[turn] = old + total - previous if old is not None and total >= previous else None
        if source == 'power' and 'GameState.SendChoices()' in line:
            request = re.search(r' - id=(\d+) ChoiceType=', line)
            chosen = re.search(r'm_chosenEntities\[0\]=\[.*?\bid=(\d+)\b', line)
            if request:
                self.active_send = request[1]
            elif chosen and self.active_send is not None:
                self.choice_sends[self.active_send] = (int(chosen[1]), self.state.power_lines)
                self.active_send = None
        if game and game.tags.get('BACON_IN_COMBAT_PHASE')=='1':
            self.combat_seen=True
            if source=='power' and self.history_complete and not self.spectating and 'GameState.DebugPrintPower()' in line:
                if 'BLOCK_START BlockType=ATTACK' in line:
                    self._opening_copy = None
                    owner = self.state.entities.get(self.state.players.get(self.state.local_player_id))
                    self._attacked_turn = owner.tags.get("TURN") if owner else None
                    self._note_encounter()
                elif self._opening_copy is not None or line.rstrip().endswith('Entity=GameEntity tag=3452 value=1'):
                    self._read_opening_copy(line)
        else:
            self._opening_copy = None
        if self.state.resolutions:
            r=self.state.resolutions[-1]
            key=(self.state.generation,r.log_position)
            if key!=self._receipt:
                self._receipt=key
                if r.complete and r.kind in ('hero_power','activate'):
                    self.power_uses[r.source]=self.power_uses.get(r.source,0)+1
                if (r.kind == 'buy' and (r.complete or r.closed_by == 'next_options')
                        and self.history_complete and r.submission):
                    player = self.state.entities.get(self.state.players.get(self.state.local_player_id))
                    turn = int(player.tags['TURN']) if player and player.tags.get('TURN','').isdigit() else None
                    entity = self.state.entities.get(r.source)
                    if (entity and entity.card().card_type == 'MINION' and isinstance(turn, int)
                            and game and game.tags.get('BACON_ALT_TAVERN_IN_PROGRESS') != '1'):
                        self.minion_purchases[turn] = self.minion_purchases.get(turn, 0) + 1
                if (r.kind == 'choose' and r.choice_owner == self.state.local_player_id
                        and game and game.tags.get('BACON_ALT_TAVERN_IN_PROGRESS') == '1'):
                    player = self.state.entities.get(self.state.players.get(r.choice_owner))
                    card = self.state.entities.get(r.source)
                    request = r.block_type.removeprefix('CHOICE:')
                    if player and card and card.tags.get('BACON_TIMEWARPED') == '1':
                        self.awaiting_debit = (request, r.source, int(player.tags.get('RESOURCES_USED',0)),
                                               int(card.tags.get('COST',-1)), r.log_position)
        if self.awaiting_debit and debit_line:
            request, entity, before, price, cursor = self.awaiting_debit
            player = self.state.entities.get(self.state.players.get(self.state.local_player_id))
            if (not game or game.tags.get('BACON_ALT_TAVERN_IN_PROGRESS') != '1'):
                self.awaiting_debit = None
            elif player and old_used == before and price > 0 and int(player.tags.get('RESOURCES_USED',0)) == before + price:
                self.market_debits[request] = (entity, price, cursor, self.state.power_lines)
                self.awaiting_debit = None
        when=line_time(line,anchor if anchor is not None else time.time())
        if when is not None and source=='power': self.latest_time=when if self.latest_time is None else max(self.latest_time,when)

    def _read_opening_copy(self, line):
        # This client build brackets the public combat clone creation with tag 3452.
        # Require the full batch in one round and no intervening effect block.
        state = self.state
        player = state.entities.get(state.players.get(state.local_player_id))
        turn = player.tags.get('TURN') if player else None
        if line.rstrip().endswith('Entity=GameEntity tag=3452 value=1'):
            self._opening_copy = ((state.generation, turn), set()) if (
                str(state.build) in LOG_BUILDS and turn and turn not in (self._encounter_recorded_turn, self._attacked_turn)) else None
            return
        scope, created = self._opening_copy
        if scope != (state.generation, turn) or 'BLOCK_START' in line or 'BLOCK_END' in line:
            self._opening_copy = None
        elif 'FULL_ENTITY - Creating ID=' in line:
            match = re.search(r'FULL_ENTITY - Creating ID=(\d+)\b', line)
            if match:
                created.add(int(match[1]))
        elif line.rstrip().endswith('Entity=GameEntity tag=3452 value=0'):
            from .combat_archive import public_opening, opponent_alive
            self._opening_copy = None
            frame = public_opening(state, created)
            if frame:
                other = frame['opponent']
                self.seen_boards[other] = frame['opponent_board']
                self.encounter_turns[other] = int(turn)
                self._encounter_recorded_turn = turn
                self.last_opponent = other if opponent_alive(state, frame) else None

    def _note_encounter(self):
        state=self.state
        player=state.entities.get(state.players.get(state.local_player_id))
        turn=player.tags.get('TURN') if player else None
        if turn==self._encounter_recorded_turn or not str(turn).isdigit():return
        from .combat_archive import combat_frame,opponent_alive
        frame=combat_frame(state)
        if frame['structural_check_passed']:
            other = frame['opponent']
            self.seen_boards.pop(other, None)
            self.encounter_turns[other]=int(turn)
            self.last_opponent = other if opponent_alive(state,frame) else None
            self._encounter_recorded_turn=turn
    def poll(self):
        # A failed/partial read must revoke the previous poll's completeness.
        # Retry only temporary sharing/access failures; never skip bytes or
        # classify malformed protocol data as a successful acquisition.
        self.caught_up=False;self.last_complete_poll_at=None
        try:return self._poll()
        except PermissionError as exc:
            raise Blocked('temporary log access unavailable; input paused') from exc
        except OSError as exc:
            if getattr(exc,'winerror',None) in (32,33):
                raise Blocked('temporary log sharing lock; input paused') from exc
            raise
    def _poll(self):
        self.last_complete_poll_at=None
        sessions=list((self.game_dir/'Logs').glob('Hearthstone_*'))
        if not sessions: raise Blocked('no Hearthstone log session; enable client logs before testing')
        session=max(sessions,key=lambda p:p.name)
        if session!=self.session:
            self.network=None;self.created_at=None
            self.session=session;self.state=RawState(self.player_id);self.epoch+=1
            self.minion_purchases.clear()
            self.freeze_submitted_turns.clear()
            self._observation=None
            self.tails={};self.latest_time=None;self.history_complete=False
            self.power_uses={};self.seen_boards={};self.last_opponent=None;self._generation=0;self._receipt=None;self.trinket_slots={}
            self.combat_seen=False;self.connection='unknown';self.spectator_state=None
            self.encounter_turns={};self._encounter_recorded_turn=None;self._opening_copy=None;self._attacked_turn=None
        all_done=True
        # Power.log already carries Options, choices and client playback. Do not
        # interleave duplicate GameState/PowerTaskList semantic projections.
        networks=sorted(session.glob('GameNetLogger*.log'),key=lambda p:p.stat().st_mtime)
        files=[('LoadingScreen.log','scene'),('Power.log','power')]
        if networks:files.append((networks[-1].name,'network'))
        for name,source in files:
            path=session/name
            if not path.exists():
                if source=='power': raise Blocked('Power.log missing')
                continue
            if name not in self.tails:
                tail=Tail(path)
                if source=='power' and self.start_latest:
                    self.game_offset=latest_game_info(path)['offset'];tail.offset=self.game_offset
                    self.spectator_state = 'watching' if spectating_before_game(path, self.game_offset) else None
                self.tails[name]=tail
            tail=self.tails[name]
            reset,rows,done=tail.poll()
            if reset:
                self.network=None;self.created_at=None
                self.state=RawState(self.player_id);self.epoch+=1
                self.freeze_submitted_turns.clear()
                self._observation=None
                self.history_complete=False;self.latest_time=None
                self.spectator_state=None
                self._generation=0;self.power_uses={};self.seen_boards={};self.last_opponent=None
                self._receipt=None;self.combat_seen=False;self.connection='unknown';self.caught_up=False;self.trinket_slots={}
                self.encounter_turns={};self._encounter_recorded_turn=None;self._opening_copy=None;self._attacked_turn=None
                # Reset every cursor, not just the replaced file.
                self.tails={};raise Blocked('log reset: full session reconstruction required')
            all_done &= done
            anchor=path.stat().st_mtime
            # GameState resumes asynchronous discoveries with indentation reset
            # to zero, while BLOCK_START/END remain balanced. Practical mode
            # follows that semantic stack; legacy strict replay stays unchanged.
            self.state.balanced_async_blocks=self.start_latest
            for row in rows: self.feed(row,source,anchor)
        self.caught_up=all_done
        if self.network and self.network.reconnected:
            # Setup precedes the rebuilt Power snapshot. A reconnect can also
            # finish entirely between polls, with no observed offline frame.
            self.connection='connected' if self.network.matches(self.created_at) else 'restoring'
        if all_done:self.last_complete_poll_at=time.monotonic()
        if self._observation is None:
            self.public_observation=self.state.observe(source_updated_at=self.latest_time)
            data=self.public_observation.to_dict()
            prefix=f'{session.name}:game@{self.game_offset}' if self.start_latest else session.name
            data['game_id']=f'{prefix}:{self.epoch}:{data["game_id"]}'
            if self.network and self.network.matches(self.created_at):
                data['network_match']=self.network.match
                data['reconnected_setup']=self.network.setup_at if self.network.reconnected else None
            data['choice_sends']=dict(self.choice_sends)
            data['freeze_submitted_this_turn']=data.get('turn') in self.freeze_submitted_turns
            data['market_debits']=dict(self.market_debits)
            self._observation=data
        # All logs were read and completeness was recomputed even when the
        # immutable public state did not change. A partial line cannot renew
        # authority or cause an old snapshot to pass the freshness checks.
        return self._observation
    def live_tail_current(self):
        """Acquisition freshness, distinct from the time of last game activity."""
        if (not self.start_latest or not self.caught_up or not self.history_complete or self.connection!='connected'
                or self.last_complete_poll_at is None or time.monotonic()-self.last_complete_poll_at>.25):return False
        tail=self.tails.get('Power.log')
        if not tail or tail.pending:return False
        try:stat=tail.path.stat()
        except OSError:return False
        return (stat.st_dev,stat.st_ino)==tail.identity and stat.st_size==tail.offset

    def activation_tail_current(self):
        """Recheck unchanged logs after a slow target frame without consuming new bytes."""
        started=time.monotonic()
        if (not self.start_latest or not self.caught_up or not self.history_complete
                or self.connection!='connected' or self.last_complete_poll_at is None
                or not self.session):
            return False
        # Never renew the reader's timestamp. This proof is for one target
        # press only. A new session, a partial line or more data needs poll().
        try:
            latest=max((self.game_dir/'Logs').glob('Hearthstone_*'),key=lambda p:p.name,default=None)
            if latest!=self.session:
                return False
            files=[]
            if (latest/'LoadingScreen.log').exists():
                files.append(latest/'LoadingScreen.log')
            networks=sorted(latest.glob('GameNetLogger*.log'),key=lambda p:p.stat().st_mtime)
            if networks:
                files.append(networks[-1])
            files.append(latest/'Power.log')
            if {p.name for p in files}!=set(self.tails):
                return False
            for path in files:
                tail=self.tails.get(path.name)
                if not tail or tail.pending or tail.path!=path:
                    return False
                stat=path.stat()
                if ((stat.st_dev,stat.st_ino)!=tail.identity or stat.st_size!=tail.offset
                        or stat.st_mtime_ns!=getattr(tail,'mtime_ns',None)):
                    return False
            return time.monotonic()-started<=.25
        except OSError:
            return False


_LATEST_CACHE={}


def latest_game_info(path):
    """Find a complete current-game history without parsing older matches.

    The lobby loop asks this on every iteration; an mmap scan of a 10-70 MB
    Power.log is cheap per call but not free, so the result is cached on the
    exact file identity/size/mtime that produced it.
    """
    path=Path(path)
    try:stat=path.stat()
    except OSError:return dict(offset=0,complete=False)
    key=(str(path.resolve()),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
    cached=_LATEST_CACHE.get(key)
    if cached is not None:return dict(cached)
    with path.open('rb') as f:
        if not f.seek(0,2):return dict(offset=0,complete=False)
        f.seek(0)
        with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
            marker=raw.rfind(b'GameState.DebugPrintPower() - CREATE_GAME')
            offset=raw.rfind(b'\n',0,marker)+1 if marker>=0 else 0
            terminal=raw.rfind(b'tag=STATE value=COMPLETE')
            result=dict(offset=offset,complete=marker>=0 and terminal>marker)
    if len(_LATEST_CACHE)>8:_LATEST_CACHE.clear()
    _LATEST_CACHE[key]=result
    return dict(result)
