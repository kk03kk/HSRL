"""Fixed B24 inference, log observation, and witnessed input for HSRL Desktop."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from secrets import token_hex
import sys
from time import monotonic, perf_counter_ns, sleep

from live_capture import CaptureBinding
from legacy_client.live.builds import SUPPORTED_BUILDS


ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT = ROOT / "runs/deployment/37.2-B24"
RELEASE = ROOT / "runs/live/37.2-release-258741"
FROZEN_PYTHON = ROOT / "runs/37.2-launch-readiness-20261201/windows-frozen/python"
GAME_DIR = Path(r"D:\Hearthstone")
CLIENT_BUILD = "37.2.0.258741"  # Frozen B24 fallback only
B24_SHA256 = "b17a5239ba12e0284337990be180a876acaf24f30e5a7122ab36376ad7ea4f7f"
CLIENT_CATALOG_SHA256 = "f0c9552e9169854575afdaa8296d3bbfabcf843436f5ebbf9ea97f3884a1aecf"
REPLAY_TOOLS = ROOT / "tools/live_replay"


@dataclass(frozen=True)
class LobbyEvidence:
    scope: tuple[str, str, str, str, int]
    cursor: int
    races: tuple[str, ...]
    deity: str | None
    setup_at: float | None = None
    reconnected: bool = False


class B24:
    def __init__(self):
        import numpy as np
        import torch

        sys.path.insert(0, str(FROZEN_PYTHON))
        import taverngym as engine
        from taverngym.entity_policy import EntityPolicy

        receipt = json.loads((DEPLOYMENT / "windows-preflight.json").read_bytes())
        if engine.build_info()["source_hash"] != receipt["engine"]["source_hash"]:
            raise ValueError("原生引擎与 B24 预检回执不一致")
        if engine.server_rules_version() != receipt["rules"] or dict(engine.layout()) != receipt["layout"]:
            raise ValueError("观测或动作布局与 B24 回执不一致")
        ordered_ids = "\n".join(engine.card_info(i)[0] for i in range(1, engine.N_CARDS))
        card_hash = hashlib.sha256(ordered_ids.encode()).hexdigest()
        if card_hash != receipt["ordered_card_ids_sha256"]:
            raise ValueError("卡牌顺序与 B24 回执不一致")
        checkpoint = DEPLOYMENT / "B24-inference.pt"
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != B24_SHA256 or digest != receipt["local_inference_sha256"]:
            raise ValueError("B24 权重指纹不一致")
        torch.set_num_threads(4)
        model = EntityPolicy(**receipt["model"]).eval()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.model = model
        self.torch = torch
        self.np = np
        self.engine = engine

    def action(self, game, seat=0):
        features, cards = game.observe(seat)
        mask = self.np.frombuffer(game.legal_mask(seat), dtype=self.np.uint8).astype(bool)
        return self.choose(self.np.frombuffer(features, dtype="<f4").copy(),
                           self.np.frombuffer(cards, dtype="<i4").copy(), mask)

    def choose(self, features, cards, mask):
        if getattr(self, "panel_bf16", False):
            return int(self.scores(features, cards, mask, cpu_bf16=True).argmax())
        return int(self.scores(features, cards, mask).argmax())

    def scores(self, features, cards, mask, *, cpu_bf16=False):
        shapes = (features.shape, cards.shape, mask.shape)
        if shapes != ((self.engine.OBS_FLOATS,), (self.engine.OBS_CARDS,), (self.engine.N_ACTIONS,)):
            raise ValueError("模型观测、卡牌或动作尺寸不一致")
        if features.dtype != self.np.float32 or cards.dtype != self.np.int32 or mask.dtype != self.np.bool_:
            raise ValueError("模型需要 f32 观测、i32 牌号和布尔合法动作掩码")
        if not self.np.isfinite(features).all() or cards.min() < 0 or cards.max() >= self.engine.N_CARDS:
            raise ValueError("模型观测或牌号存在无效值")
        if not mask.any():
            raise ValueError("模型决策状态没有可用动作")
        tensors = [self.torch.from_numpy(array[None, :]) for array in (features, cards, mask)]
        with self.torch.inference_mode():
            if cpu_bf16:
                with self.torch.autocast("cpu", dtype=self.torch.bfloat16):
                    scores = self.model(*tensors).logits[0].float()
            else:
                scores = self.model(*tensors).logits[0]
        valid = tensors[2][0]
        if not self.torch.isfinite(scores[valid]).all():
            raise ValueError("合法动作分数存在无效值")
        return scores.masked_fill(~valid, -self.torch.inf)


class LiveLog:
    """Follow only the newest client log session and reset when it changes."""

    READ_BYTES = 2 * 1024 * 1024

    def __init__(self, game_dir=GAME_DIR, *, deployment=None):
        sys.path.insert(0, str(REPLAY_TOOLS))
        from log_tail import Tail
        from network_lifecycle import NetworkLifecycle
        from hero_selection import DEITIES
        from rehearse import replay_index
        from legacy_protocol.power import PowerState

        self.client_build = deployment.windows["client_build"] if deployment else CLIENT_BUILD
        self.logs = game_dir / "Logs"
        self.parser = PowerState
        self.tail_type = Tail
        self.network_type = NetworkLifecycle
        self.power_tail = None
        self.network_tail = None
        self.network = NetworkLifecycle()
        self.reset_power()
        if deployment is None:
            receipt = json.loads((DEPLOYMENT / "windows-preflight.json").read_bytes())
            catalog_path = RELEASE / "replay-catalog.json"
            catalog_hash = CLIENT_CATALOG_SHA256
        else:
            receipt = deployment.release
            directory = deployment.windows.get("catalog_directory", "catalog")
            if Path(directory).name != directory or directory in (".", ".."):
                raise ValueError("客户端卡牌映射须位于本机发布目录内")
            catalog_path = deployment.root / directory / "replay-catalog.json"
            catalog_hash = deployment.windows["catalog_sha256"]
        self.layout = receipt["layout"]
        catalog = catalog_path.read_bytes()
        if hashlib.sha256(catalog).hexdigest() != catalog_hash:
            raise ValueError("正式客户端卡牌映射指纹不一致")
        definition = json.loads(catalog)
        stable = definition["cards"]
        ordered_ids = "\n".join(row["id"] for row in stable).encode()
        if (definition["meta"]["build"] != self.client_build
                or hashlib.sha256(ordered_ids).hexdigest() != receipt["ordered_card_ids_sha256"]):
            raise ValueError("客户端映射的构建或卡牌顺序与当前模型合同不一致")
        self.definitions = tuple(stable)
        self.index = replay_index(self.definitions, (), (), definition["aliases"])
        self.deities = {row["dbf"]: (row["id"], row["atk"], row["hp"]) for row in stable if row["id"] in DEITIES}

    def reset_power(self):
        from combat_memory import CombatMemory

        self.state = self.parser()
        self.stream = token_hex(16)
        self.combat_memory = CombatMemory()
        self.done_group = False
        self.replaying = False
        self.projected = None
        self.observed = None
        self.current = None
        self.terminal_capture = None
        self.terminal_confirmed = False
        self.created_at = None
        self.build_generation = None
        self.outcome = None
        self.outcome_at = None
        self.lobby_evidence = None
        self.lobby_conflicted = False
        self.reconnect_lobby = None

    def lobby_scope(self, current):
        return self.stream, self.network.match, current.game_id, current.build, current.local_player_id

    def current_lobby_deity(self):
        from legacy_protocol.power import integer

        game = self.state.entities.get(self.state.game_entity)
        dbf = integer(game.tags.get("BACON_GLOBAL_OLD_GOD_DBID")) if game is not None else None
        observed = self.deities.get(dbf)
        return observed[0] if observed is not None else None

    def restore_reconnect_lobby(self, current):
        held = self.reconnect_lobby
        if held is None:
            return
        setup = self.network.setup_at
        scope = self.lobby_scope(current)
        if (not self.network.reconnected or setup is None or held.setup_at is None or setup <= held.setup_at
                or held.scope[:2] != scope[:2] or held.scope[3:] != scope[3:]
                or current.log_position is None or current.log_position <= held.cursor):
            self.reconnect_lobby = None
            return
        if held.deity is not None:
            deity = self.current_lobby_deity()
            if deity is None:
                return
            if deity != held.deity:
                self.reconnect_lobby = None
                return
        self.reconnect_lobby = None
        self.lobby_evidence = replace(held, scope=scope, setup_at=setup, reconnected=True)

    def merge_lobby_fields(self, observation, shared, global_values):
        """Only static lobby facts may be carried out of the verified opening."""
        from recruit_inputs import GLOBAL_KEYS, merge_fields

        if self.lobby_conflicted:
            raise ValueError("The opening lobby observations conflict")
        saved = self.lobby_evidence
        if (saved is None or observation.log_position is None or observation.log_position <= saved.cursor
                or saved.scope != self.lobby_scope(observation)):
            return shared, global_values
        shared = shared.copy()
        global_values = global_values.copy()
        supplied = shared.get("lobby_races", saved.races)
        if (not isinstance(supplied, (tuple, list)) or not all(isinstance(race, str) for race in supplied)
                or tuple(sorted(supplied)) != saved.races):
            raise ValueError("Recruit tribes contradict the verified opening")
        offered_deity = shared.get("deity", saved.deity)
        if offered_deity != saved.deity:
            if (saved.deity is None or not isinstance(offered_deity, str)
                    or self.index.get(offered_deity) != self.index[saved.deity]):
                raise ValueError("Recruit deity contradicts the verified opening")
        if saved.deity is not None and self.current_lobby_deity() != saved.deity:
            raise ValueError("Current lobby deity DBF contradicts the verified opening")
        shared.update(lobby_races=saved.races, deity=saved.deity)
        fields = {"has_deity": int(saved.deity is not None)}
        if saved.deity is None:
            fields.update(deity_attack=0, deity_health=0)
        merge_fields(global_values, fields, GLOBAL_KEYS, "global")
        return shared, global_values

    def record_outcome(self, line, mtime):
        from log_tail import event_time

        if "GameState.DebugPrintPower()" not in line or "tag=PLAYSTATE value=" not in line:
            return
        body = line.partition(" - ")[2].strip()
        if not body.startswith("TAG_CHANGE Entity="):
            return
        entity, _, _ = body[len("TAG_CHANGE Entity="):].partition(" tag=PLAYSTATE value=")
        local = self.state.entities.get(self.state.players.get(self.state.local_player_id))
        if local is None or self.state.resolve(entity) != local.id:
            return
        value = local.tags.get("PLAYSTATE")
        states = {"LOSING": "eliminated", "LOST": "lost", "WON": "won", "TIED": "tied", "CONCEDED": "conceded",
                  "4": "won", "5": "lost", "6": "tied", "8": "conceded"}
        outcome = states.get(value)
        if outcome is None or self.outcome == "conceded" or self.outcome == outcome:
            return
        when = event_time(line, mtime)
        if when is not None:
            self.outcome = outcome
            if self.outcome_at is None:
                self.outcome_at = when

    def matching_observation(self, frame):
        """Return a fresh observation only for the same client session and log cursor."""
        self.poll()
        current = self.current
        if (current is not None and self.network.match is not None and self.network.match == frame.match_token
                and self.stream == frame.session and current.game_id == frame.game_id and current.build == frame.build
                and current.revision == frame.revision and current.log_position == frame.log_position):
            return current
        return None

    def receipt_observation(self):
        """Expose only complete, connected game evidence, including settlement."""
        status = self.poll()
        current = self.current or self.terminal_capture
        if current is not None and self.network.match and (
                status.get('match_logs_aligned') or status.get('terminal_log_confirmed')):
            return self.stream, self.network.match, current
        return None

    def authorizes(self, frame):
        """Check the same log cursor again immediately before a qualified input."""
        from legacy_protocol.model import Phase

        current = self.matching_observation(frame)
        return (current is not None and current.phase in (Phase.CHOICE, Phase.RECRUIT)
                and current.client_task_list is None and bool(current.actions))

    def capture_binding(self, *, refresh=True):
        if refresh:
            self.poll()
        current = self.current or self.terminal_capture
        match = self.network.match
        if current is None or not match or current.log_position is None:
            return None
        interaction = current.interaction
        phase = current.phase if self.current is not None else ("game_over" if self.terminal_confirmed else "settlement")
        return CaptureBinding(self.stream, match, current.game_id, current.build, current.revision,
                              current.ui_revision, current.log_position, phase, current.turn,
                              interaction.request_id if interaction else None,
                              tuple(card.entity_id for card in current.choices), len(current.hand),
                              len(current.board), len(current.shop), self.outcome)

    def capture_layout(self, binding):
        if self.current is None or self.capture_binding(refresh=False) != binding:
            return None
        proofs = self.state.client_objects.proofs(self.current)
        if self.current.client_task_list is not None:
            return {zone: {**proof, 'ready': False, 'reason': 'client_task_list_active'} for zone, proof in proofs.items()}
        return proofs

    def opponent_labels(self, frame, *, foreground, monotonic_now, visible_names=None,
                        ratings=None, season_id=None, rating_now=None):
        """Join verified portrait regions to the current public state for read-only display."""
        from opponent_overlay import opponent_badges

        current = self.matching_observation(frame)
        if current is None:
            return ()
        return opponent_badges(self.state, current, frame, foreground=foreground, monotonic_now=monotonic_now,
                               visible_names=visible_names, ratings=ratings, season_id=season_id, rating_now=rating_now)

    def hero_decision_inputs(self, frame, image, panel_read, *, foreground, monotonic_now):
        """Build B24's opening decision from the owned offer and current race-panel text."""
        from controller import DecisionInputs
        from hero_selection import hero_inputs, hero_lobby_from_panel
        from model_actions import Intent

        current = self.matching_observation(frame)
        if current is None:
            raise ValueError("The verified hero screen no longer has a matching log observation")
        panel_text = panel_read.for_same_match(image, frame)
        lobby = hero_lobby_from_panel(self.state, current, frame, panel_text, foreground=foreground,
                                     now=monotonic_now, deities=self.deities)
        floats, cards, mask, actions = hero_inputs(current, lobby, self.index, self.layout)
        saved = self.lobby_evidence
        scope = self.lobby_scope(current)
        tribes = tuple(sorted(lobby.races))
        deity = lobby.deity[0] if lobby.deity is not None else None
        if saved is not None and saved.scope == scope and (saved.races, saved.deity) != (tribes, deity):
            self.lobby_evidence = None
            self.lobby_conflicted = True
        if self.lobby_conflicted:
            raise ValueError("The opening lobby observations conflict")
        self.lobby_evidence = LobbyEvidence(scope, current.log_position, tribes, deity, self.network.setup_at)
        return DecisionInputs(current, floats, cards, mask, {i: Intent(i, action) for i, action in actions.items()})

    def recruit_decision_inputs(self, frame, facts, *, foreground, monotonic_now, controller=None):
        from recruit_inputs import GLOBAL_KEYS, DiscoverFacts, discover_inputs, merge_fields, ordinary_inputs

        current = self.matching_observation(frame)
        if current is None:
            raise ValueError("The verified recruit screen no longer has a matching log observation")
        discover = isinstance(facts, DiscoverFacts)
        seen = facts.recruit if discover else facts
        shared, global_values = self.merge_lobby_fields(current, seen.shared, seen.global_values)
        seen = replace(seen, shared=shared, global_values=global_values)
        if controller is not None:
            used = controller.recruit_actions_used(frame, current, foreground=foreground, now=monotonic_now)
            if seen.used_actions is not None and seen.used_actions != used:
                raise ValueError("The supplied action count disagrees with the verified turn receipts")
            witnessed = {}
            if used is not None:
                if controller.budget.minions_bought is not None:
                    witnessed['minions_bought_turn'] = controller.budget.minions_bought
                if current.turn == 1:
                    witnessed.update(won_last=0, lost_last=0, summoned_last_combat=0)
            values = seen.global_values.copy()
            merge_fields(values, witnessed, GLOBAL_KEYS, 'global')
            seen = replace(seen, used_actions=used, global_values=values,
                           freeze_presses=controller.budget.freeze_presses if used is not None else None)
        project = discover_inputs if discover else ordinary_inputs
        return project(self.state, current, frame, replace(facts, recruit=seen) if discover else seen,
                       self.layout, self.index, self.definitions, foreground=foreground, now=monotonic_now,
                       combat_memory=self.combat_memory)

    def remember_combat_opening(self, frame, entity_fields, *, foreground, monotonic_now):
        current = self.matching_observation(frame)
        if current is None:
            raise ValueError("The combat opening no longer matches the live log")
        return self.combat_memory.verify_opening(self.state, current, frame, entity_fields,
                                                 self.definitions, self.index, foreground=foreground, now=monotonic_now)

    def poll_network(self, directory):
        candidates = [(path.stat().st_mtime_ns, path) for path in directory.glob("GameNetLogger*.log")]
        path = max(candidates)[1] if candidates else None
        if path is None:
            self.network_tail = None
            self.network = self.network_type()
            return True
        if self.network_tail is None or self.network_tail.path != path:
            self.network_tail = self.tail_type(path)
        reset, lines, caught_up, mtime = self.network_tail.poll(self.READ_BYTES)
        if reset:
            self.network = self.network_type()
        for line in lines:
            self.network.feed(line, mtime)
        return caught_up

    def poll(self):
        self.current = None
        self.terminal_capture = None
        self.terminal_confirmed = False
        self.replaying = False
        newest = max((p for p in self.logs.glob("Hearthstone_*") if p.is_dir()), default=None)
        if newest is None:
            return {"status": "等待当前客户端写入 Power.log", "lines": 0}
        from rehearse import project
        from legacy_protocol.model import Phase
        from log_tail import event_time
        from model_actions import intents
        from public_fields import recruit_fields
        from public_opponents import public_opponent_facts, visible_opponents
        from recruit_cards import missing_fields, recruit_cards

        try:
            network_caught_up = self.poll_network(newest)
            path = newest / "Power.log"
            if self.power_tail is None or self.power_tail.path != path:
                self.power_tail = self.tail_type(path)
                self.reset_power()
            reset, lines, caught_up, mtime = self.power_tail.poll(self.READ_BYTES)
        except FileNotFoundError:
            self.projected = None
            return {"status": "等待当前客户端写入 Power.log", "lines": 0, "network": self.network.status}
        except (OSError, UnicodeDecodeError):
            self.projected = None
            return {"status": "等待客户端日志恢复可读", "lines": self.state.power_lines}
        if reset:
            self.reset_power()
        if lines:
            for line in lines:
                group = "DebugPrintOptions" in line or "DebugPrintEntityChoices" in line
                generation = self.state.generation
                if ("GameState.DebugPrintPower()" in line and "BLOCK_START BlockType=ATTACK" in line
                        and network_caught_up and self.network.matches(self.created_at)):
                    self.combat_memory.before_attack(self.state, session=self.stream, match=self.network.match)
                self.state.feed(line)
                if self.state.generation != generation:
                    self.created_at = event_time(line, mtime)
                    self.combat_memory.align(self.stream, self.network.match, f"power-{self.state.generation}", None)
                    self.build_generation = None
                    self.outcome = None
                    self.outcome_at = None
                    self.reconnect_lobby = self.lobby_evidence
                    self.lobby_evidence = None
                    self.lobby_conflicted = False
                if "DebugPrintGame()" in line and " - BuildNumber=" in line:
                    self.build_generation = self.state.generation
                self.record_outcome(line, mtime)
                self.done_group = not group
            self.projected = None
            self.observed = None
        build = self.state.build if self.build_generation == self.state.generation else None
        result = dict(lines=self.state.power_lines, build=build, mode=self.state.mode, network=self.network.status,
                      power_generation=self.state.generation, match_token=self.network.match,
                      match_logs_aligned=network_caught_up and self.network.matches(self.created_at))
        if not caught_up or not network_caught_up:
            self.replaying = True
            return {**result, "status": "正在追读当前日志，等待完整新行"}
        if build is None:
            return {**result, "status": "等待对局日志报告客户端构建"}
        if build not in (self.client_build, self.client_build.rsplit(".", 1)[-1]):
            return {**result, "status": f"对局日志构建与 {self.client_build} 不一致"}
        if self.state.mode == "GT_BATTLEGROUNDS" and self.outcome is not None:
            self.terminal_confirmed = self.network.closed_match(self.created_at, self.outcome_at)
            if self.terminal_confirmed or result["match_logs_aligned"]:
                self.terminal_capture = self.state.observe()
            if self.terminal_confirmed:
                return {**result, "status": "本局结束，等待大厅画面", "phase": Phase.GAME_OVER,
                        "outcome": self.outcome, "terminal_log_confirmed": True}
            return {**result, "status": "已观察到己方结算，等待客户端结束本局"}
        if self.projected is None and self.done_group and self.created_at is not None:
            current = self.state.observe()
            if (current.ready and not current.options_pending and current.mode == "GT_BATTLEGROUNDS"
                    and current.local_player_id is not None
                    and current.phase in (Phase.CHOICE, Phase.RECRUIT, Phase.COMBAT, Phase.GAME_OVER)):
                try:
                    self.projected = project(current, self.index, self.layout)
                    try:
                        self.projected["intent_count"] = len(intents(current, self.layout))
                    except ValueError:
                        self.projected["intent_count"] = None
                    self.projected["opponent_tiers"] = {row.player_id: row.tavern_tier
                                                         for row in visible_opponents(self.state, current)}
                    lobby_fields = {}
                    if current.local_player_id in range(1, 9):
                        roster, lobby_fields = public_opponent_facts(self.state, current)
                        self.projected["opponent_fields_available"] = {seat: sorted(fields) for seat, fields in roster.items()}
                    _, public_sources, missing = recruit_fields(self.state, current)
                    self.projected["unknown_global_fields"] = [name for name in missing if name not in lobby_fields]
                    self.projected["public_economy_sources"] = {
                        name: public_sources[name] for name in ("free_refreshes", "gem_attack", "gem_health") if name in public_sources
                    }
                    if current.phase == Phase.RECRUIT:
                        try:
                            zones = recruit_cards(self.state, current, self.layout, self.index, self.definitions)
                            self.projected["unknown_own_card_fields"] = missing_fields(zones)
                            self.projected["shop_with_quote"] = sum("cost" in card for card in zones["shop"].values())
                            self.projected["shop_payment_resources"] = {eid: card["purchase_resource"]
                                                                        for eid, card in zones["shop"].items()
                                                                        if "purchase_resource" in card}
                        except ValueError as error:
                            self.projected["own_card_projection_error"] = str(error)
                    elif current.phase == Phase.CHOICE:
                        from timewarp import observed_timewarp_menu

                        menu = observed_timewarp_menu(self.state, current)
                        if menu is not None:
                            self.projected["timewarp_menu"] = menu
                            self.projected["gold"] = None
                    self.observed = current
                except ValueError:
                    self.projected = None
        if self.projected is None:
            return {**result, "status": "等待完整选项与己方状态"}
        phase = self.projected["phase"]
        if self.network_tail is not None and not result["match_logs_aligned"]:
            return {**result, "status": "等待当前连接与对局日志重新同步"}
        if result["match_logs_aligned"]:
            self.current = self.observed
            self.restore_reconnect_lobby(self.current)
            if self.lobby_evidence is not None and self.lobby_evidence.scope == self.lobby_scope(self.current):
                result["opening_evidence_reconnected"] = self.lobby_evidence.reconnected
        return {**result, "status": "正在核对客户端观测", "phase": phase,
                "turn": self.projected["turn"], "gold": self.projected["gold"], "tier": self.projected["tier"],
                "observed_actions": self.projected["intent_count"], "opponent_tiers": self.projected["opponent_tiers"],
                "combat_attack_samples": sum(encounter is not None for encounter in self.combat_memory.first_attack.values()),
                "combat_verified_openings": len(self.combat_memory.openings),
                "unknown_global_fields": self.projected["unknown_global_fields"],
                **{key: self.projected[key] for key in ("unknown_own_card_fields", "shop_with_quote", "shop_payment_resources",
                                                       "own_card_projection_error", "opponent_fields_available", "public_economy_sources",
                                                       "timewarp_menu")
                   if key in self.projected}}


class ActionJournal:
    """Append compact client action evidence to an already opened local stream."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, event, **fields):
        row = {"schema": 1, "event": event, "observed_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "monotonic_ns": perf_counter_ns(), **fields}
        self.stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.stream.flush()


class LiveControl:
    """Join same-frame perception, B24 and a guarded physical transport."""

    def __init__(self, log, policy, window, transport, *, clock=monotonic, wait=sleep, audit=None):
        from controller import Controller
        from window_driver import WindowsGestureDriver

        self.log = log
        self.clock = clock
        self.driver = WindowsGestureDriver(window, transport, log.authorizes, clock=clock, wait=wait)
        self.controller = Controller(policy, self.driver.dispatch, getattr(log, "client_build", CLIENT_BUILD), audit=audit)
        self.resumed_at = None

    def pause(self):
        self.controller.pause()

    def resume(self):
        self.controller.resume()
        self.resumed_at = self.clock()

    def observe_pending(self):
        from controller import Step

        if self.controller.pending is not None:
            receipt = self.log.receipt_observation()
            if receipt is not None:
                return self.controller.observe_receipt(*receipt)
        return Step('waiting', 'current_screen_or_log_not_witnessed')

    def step(self, frame, *, foreground, hero_image=None, race_panel=None, recruit=None, timewarp=None):
        from controller import DecisionInputs, Step
        from geometry import current_frame
        from hero_selection import owned_hero_offer
        from legacy_protocol.model import Phase
        from model_actions import Intent
        from recruit_inputs import DiscoverFacts, RecruitFacts
        from timewarp import TimewarpPayment, timewarp_inputs

        current = self.log.matching_observation(frame) if frame is not None else None
        now = self.clock()
        if current is None or not current_frame(frame, current, foreground=foreground, now=now):
            return self.observe_pending()
        if isinstance(timewarp, TimewarpPayment):
            if self.controller.pending is None or not timewarp.matches(frame, current):
                return Step("waiting", "current_timewarp_payment_not_witnessed")
            return self.controller.step(current, frame, foreground=foreground, now=now, timewarp=timewarp)
        try:
            offer = timewarp.witnessed_offer(frame, current) if timewarp is not None else None
        except ValueError as error:
            return Step("waiting", str(error))
        if self.controller.pending is not None or self.controller.paused or current.phase == Phase.COMBAT:
            return self.controller.step(current, frame, foreground=foreground, now=now, timewarp=offer)
        if self.resumed_at is not None and frame.observed_at <= self.resumed_at:
            return Step("waiting", "capture_predates_resume")

        try:
            if timewarp is not None and timewarp.view is not None:
                view = timewarp.view
                shared, global_values = self.log.merge_lobby_fields(current, view, view["global"])
                features, cards, mask, actions = timewarp_inputs({**shared, "global": global_values}, current, offer,
                                                                 self.log.index, self.log.layout)
                decision = DecisionInputs(current, features, cards, mask, {i: Intent(i, a) for i, a in actions.items()})
            elif owned_hero_offer(current) and hero_image is not None and race_panel is not None and offer is None:
                decision = self.log.hero_decision_inputs(frame, hero_image, race_panel,
                                                         foreground=foreground, monotonic_now=now)
            elif offer is None and ((current.phase == Phase.RECRUIT and isinstance(recruit, RecruitFacts))
                                    or (current.phase == Phase.CHOICE and isinstance(recruit, DiscoverFacts))):
                decision = self.log.recruit_decision_inputs(frame, recruit, foreground=foreground,
                                                            monotonic_now=now, controller=self.controller)
            else:
                return self.controller.step(current, frame, foreground=foreground, now=now)
        except ValueError as error:
            self.controller.step(current, frame, foreground=foreground, now=self.clock())
            return Step("waiting", str(error))
        # Recruit input substitutes the model's no-input End action and removes
        # actions excluded by HSRL. The driver still authorizes the raw capture.
        return self.controller.step(decision.observation, frame, foreground=foreground, now=self.clock(),
                                    decision=decision, timewarp=offer)
