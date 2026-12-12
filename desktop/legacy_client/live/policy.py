"""Greedy release-model decisions for the original desktop transaction controller."""
from hashlib import sha256
from copy import deepcopy
import numpy as np
from .contracts import Blocked, Decision, state_stamp
from .action_profiles import PROFILES
from .encoding import GLOBAL, GLOBAL_FIELD_NAMES, RACES, encode
from .projection import linked_shop_quotes
from public_fields import recruit_fields
from recruit_cards import MISSION_MINIONS, denied_purchase_resources, purchase_quotes, purchase_resource


def configure_threads(count):
    import torch
    torch.set_num_threads(count)


def require_peer_lobby(view):
    bits = view["lobby_races"]
    if len(bits) != 11 or sum(bits) != 5:
        raise Blocked("waiting for five visible lobby tribes")


def primary_hymn_uses(reader, view, owner, player_tags):
    forms = ("BG26_HERO_102p", "BG26_HERO_102p2")
    if (not reader.history_complete or view.get("hero") != "BG26_HERO_102"
            or view.get("power0") not in forms or view.get("power1") in forms):
        return None
    total = player_tags.get("NUM_TIMES_HERO_POWER_USED_THIS_GAME")
    if total is None or not str(total).isdigit():
        return None
    # The game changes the client entity at each form switch. Training keeps
    # uses_game on the same PowerInstance. Reconcile our receipts against the
    # player's total, including other powers, before returning this slot's count.
    all_uses = hymns = 0
    for eid, uses in reader.power_uses.items():
        entity = reader.state.entities.get(eid)
        if entity is None:
            continue
        card = entity.card()
        if card.controller != owner or card.card_type != "HERO_POWER":
            continue
        all_uses += uses
        if card.card_id in forms and card.tags.get("ADDITIONAL_HERO_POWER_INDEX", "0") == "0":
            hymns += uses
    return hymns if all_uses == int(total) else None


def hammer_features(card_id, tags, attached):
    """Use the displayed next combat gain, never infer it from total stats."""
    hammers = {"PRE15_134549", "BG37_019", "PRE15_134549_G", "BG37_019_G"}

    def gain(values):
        a, b = (values.get(f"TAG_SCRIPT_DATA_NUM_{i}") for i in (1, 2))
        return int(a) if str(a).isdigit() and a == b else 0

    own = card_id in hammers
    modules = [e for e in attached if e and e.card_id in hammers]
    golden = sum(e.card_id.endswith("_G") for e in modules)
    bonus = sum(gain(e.tags) for e in modules)
    return (float(own), gain(tags) / 10 if own else 0., len(modules) - golden, golden,
            float(bonus > 0), bonus / 10)


class DesktopPolicy:
    peer_round = True
    action_profile = "37.2-hsrl"
    input_width = 3840
    observation_adapter = "hsrl.37.2.legacy-public"
    fast_hero_banner = True
    direct_dispatch = True

    def __init__(self, policy, deployment, log):
        self.network = policy
        self.input_width = policy.engine.OBS_FLOATS
        if self.input_width in (4127, 4131, 4707):
            self.observation_adapter = "hsrl.37.2.public-counters"
        self.policy_id = policy.name
        self.sha = deployment.model_spec(policy.name)["sha256"]
        self.vocabulary = log.index
        self.card_info = {cid: log.definitions[index-1] for cid, index in self.vocabulary.items()}
        self.deities = log.deities
        self.last_inputs = None
        self.market_rosters = {}
        self.payment_scope = None
        self.purchase_controls = {}

    def enrich_snapshot(self, snapshot, reader, data):
        view = snapshot["view"]
        if getattr(getattr(self, "network", None), "panel_bf16", False):
            snapshot["inference_precision"] = "cpu-bf16"
        estimates = snapshot["approximation"]["fields"]
        public = getattr(reader, "public_observation", None)
        denied_resources = {}
        quotes = linked_shop_quotes(data)
        if public is not None and public.revision == data["revision"]:
            scope = (data["game_id"], data.get("turn"))
            if scope != getattr(self, "payment_scope", None):
                self.payment_scope = scope
                self.purchase_controls = {}
            if not data.get("options_pending"):
                quotes.update(purchase_quotes(reader.state, public))
                denied_resources = denied_purchase_resources(reader.state, public, self.purchase_controls)
            witnessed, _, _ = recruit_fields(reader.state, public)
            # Display only. The observed damage belongs to the preceding combat.
            damage = getattr(reader.state, "combat_hero_damage", None)
            if (damage and witnessed.get("lost_last") == 1 and isinstance(public.turn, int)
                    and damage[:2] == (reader.state.players.get(data["local_player_id"]), public.turn - 1)):
                snapshot["previous_combat_damage_taken"] = damage[2]
            # The inventory enchantment outlives the current reroll button.
            from .projection import banked_refresh_count
            player = reader.state.entities.get(reader.state.players.get(data["local_player_id"]))
            refreshes, source = banked_refresh_count(data["controls"], player.tags if player else {}, data["local_player_id"])
            if source is None:
                witnessed.pop("free_refreshes", None)
            else:
                witnessed["free_refreshes"] = refreshes
            # Positive player tags can outlive the preview. Ownership and lobby
            # membership are reconciled below once the deity identity is known.
            for field in ("has_deity", "deity_attack", "deity_health"):
                witnessed.pop(field, None)
            for (native, _), prior in zip(GLOBAL, GLOBAL_FIELD_NAMES, strict=True):
                if native in witnessed:
                    if None in view.get("power_entities", ()) and native.startswith(("power0_", "power1_")):
                        # The public HERO_POWER list omits the trinket occupying the other slot.
                        continue
                    view["global"][prior] = witnessed[native]
                    estimates.pop("global." + prior, None)
        if reader.history_complete and isinstance(data.get("turn"), int):
            view["global"]["minions_bought_turn"] = reader.minion_purchases.get(data["turn"], 0)
            if hasattr(reader, "gold_spent"):
                view["global"]["gold_spent_turn"] = reader.gold_spent.get(data["turn"], 0)
        for name in ("minions_bought_turn", "cards_discarded", "summoned_last_combat"):
            if name not in view["global"]:
                estimates["global." + name] = dict(value=0, reason="not reconstructed from public history")
        game = reader.state.entities.get(reader.state.game_entity)
        if game:
            dbf = game.tags.get("BACON_GLOBAL_OLD_GOD_DBID")
            view["opening_deity"] = self.deities.get(int(dbf)) if dbf and str(dbf).isdigit() else None
        player = reader.state.entities.get(reader.state.players.get(data["local_player_id"]))
        tags = player.tags if player else {}
        fields = view["global"]
        powers = {view.get("power0"), view.get("power1")}
        if data.get("turn") and view["pending"] != 1:
            base_discount = bool(powers & {"TB_BaconShop_HP_054", "TB_BaconShop_HP_014"}
                                 or "BG27_Reward_811" in view.get("owned_rewards", ()))
            if base_discount:
                fields["minion_price"] = 2
                estimates.pop("global.minion_price", None)
            if "TB_BaconShop_HP_065t2" in powers:
                # The unlocked form can appear mid-turn. Use the actual shop quotes,
                # without mistaking one discounted minion for the global free purchase.
                minions = [c for c in data["shop"] if c["card_type"] == "MINION"]
                if len(minions) >= 2 and all(quotes.get(c["entity_id"]) == 0 for c in minions):
                    fields["minion_price"] = 0
                    estimates["global.minion_price"] = dict(value=0, reason="unlocked Aranna and all visible minions quoted free")
        # Galewing changes power entity on every flight. The player counter
        # remains attributable to this power only in a single-power game.
        total = tags.get("NUM_TIMES_HERO_POWER_USED_THIS_GAME")
        paths = {f"BG20_HERO_283p_t{i}" for i in (1, 2, 3)}
        if (view.get("power0") in paths | {"BG20_HERO_283p"}
                and not view.get("power1") and (str(total).isdigit() or reader.history_complete)):
            # The native power pays before presenting the flight choice. The
            # client publishes its counter only after a destination is chosen.
            choices = {c["card_id"] for c in data.get("choices", ())}
            selecting = (view.get("power0") == "BG20_HERO_283p" and len(choices) >= 2
                         and choices <= paths)
            view["power0"] = "BG20_HERO_283p"
            fields["power0_uses_game"] = (int(total) if str(total).isdigit() else fields["power0_uses_game"]) + int(selecting)
            estimates.pop("global.power0_uses_game", None)
        hymns = primary_hymn_uses(reader, view, data["local_player_id"], tags)
        if hymns is not None:
            fields["power0_uses_game"] = hymns
            estimates.pop("global.power0_uses_game", None)
        if data.get("turn") == 1:
            fields["summoned_last_combat"] = 0
            estimates.pop("global.summoned_last_combat", None)
        deity = view.get("opening_deity")
        attack, health = (tags.get(k) for k in ("BACON_OLD_GOD_ATTACK","BACON_OLD_GOD_HEALTH"))
        if (deity and view["lobby_races"][RACES.index("ABERRATION")] and str(attack).isdigit()
                and str(health).isdigit() and int(health) > 0):
            view["deity"] = deity[0]
            fields.update(deity_present=1, deity_atk=int(attack), deity_hp=int(health))
            for field in ("deity","global.deity_present","global.deity_atk","global.deity_hp"):
                estimates.pop(field, None)
        from .projection import magnetic_sources
        modules = magnetic_sources(data.get("controls", ()), data["local_player_id"])
        for zone in ("board", "hand", "shop", "choices"):
            for card, row in zip(data[zone], view[zone], strict=True):
                if zone == "shop":
                    if card["entity_id"] in quotes:
                        row["cost"] = quotes[card["entity_id"]]
                    resource = purchase_resource(row.get("cost"), card["tags"])
                    denied = denied_resources.get(card["entity_id"])
                    if resource is None:
                        resource = denied
                    elif denied and denied != resource:
                        resource = None
                    if resource is not None:
                        row["purchase_resource"] = resource
                core = row if zone == "board" else row.get("minion")
                if core is None:
                    continue
                if core["card_id"] == "BG32_236" and core.get("golden"):
                    # The client keeps the base ID. The native create hook calls make_golden.
                    core["model_card_id"] = "BG32_236_G"
                definition = self.card_info.get(card["card_id"], {})
                normal = definition.get("normal") or definition.get("id")
                if self.input_width == 4707:
                    attached = [reader.state.entities.get(i) for i in modules.get(card["entity_id"], ())]
                    core["hammer_features"] = hammer_features(card["card_id"], card["tags"], attached)
                if normal == "BG33_823":
                    from .projection import rogers_remaining
                    core["displayed_progress"] = rogers_remaining(card)
                elif normal in ("BG26_523", "BG32_822"):
                    first, second = (card["tags"].get(f"TAG_SCRIPT_DATA_NUM_{i}") for i in (1, 2))
                    if str(first).isdigit() and first == second and int(first) >= 2 and int(first) % 2 == 0:
                        core["displayed_progress"] = int(first)
                if normal in MISSION_MINIONS:
                    card_tags = card["tags"]
                    remaining = card_tags.get("TAG_SCRIPT_DATA_NUM_1")
                    if (normal == "PRE15_134513" and card_tags.get("BACON_MISSION") == "1"
                            and card_tags.get("TAG_SCRIPT_DATA_NUM_2") == "5"
                            and str(remaining).isdigit() and 0 <= int(remaining) <= 5):
                        core["mission_progress"] = (5 - int(remaining)) / 5
                    else:
                        estimates[f"{zone}.{card['position']}.mission_progress"] = dict(value=0, reason="mission progress unavailable")
        for opponent in view.get("opponents", ()):
            for core in (opponent or {}).get("seen_board", ()):
                if core["card_id"] == "BG32_236" and core.get("golden"):
                    core["model_card_id"] = "BG32_236_G"
        if view["pending"] == 1:
            view["choices"] = [row for card, row in zip(data["choices"], view["choices"], strict=True)
                               if str(card["tags"].get("BACON_LOCKED_MULLIGAN_HERO",0)) != "1"
                               and str(card["tags"].get("BACON_HERO_CAN_BE_DRAFTED",1)) == "1"]
        elif game and game.tags.get("BACON_ALT_TAVERN_IN_PROGRESS") == "1" and data["choices"]:
            from timewarp import MARKET_SOURCES
            source = reader.state.entities.get((data.get("interaction") or {}).get("source_entity"))
            # Hero-granted visits carry the owned power as source, including
            # Dawn of the Infinite on turn one. An ordinary discover may also
            # open inside the market, so verify the origin and priced tiles.
            if source is not None and source.card_id in MARKET_SOURCES:
                request = str((data.get("interaction") or {}).get("request_id"))
                if request in reader.market_debits:
                    raise Blocked("waiting for the next Timewarp request after confirmed payment")
                for card, row in zip(data["choices"], view["choices"], strict=True):
                    tags = card["tags"]
                    if tags.get("BACON_TIMEWARPED") != "1" or not str(tags.get("COST")).isdigit() or tags.get("COST") != tags.get("BACON_OVERRIDE_BG_COST"):
                        raise Blocked("Timewarp offer price changed")
                    row["cost"] = int(tags["COST"])
                key = (snapshot["game_id"], data["turn"], source.card_id, (data.get("interaction") or {}).get("source_entity"))
                offered = tuple((card["entity_id"], int(card["tags"]["COST"])) for card in data["choices"])
                if key not in self.market_rosters:
                    if len(offered) != 5:
                        raise Blocked("waiting for the original five Timewarp offers")
                    self.market_rosters = {key: {entity:deepcopy(row) for (entity,_),row in zip(offered,view["choices"],strict=True)}}
                bought = {entry[0] for entry in reader.market_debits.values()}
                catalog = self.market_rosters[key]
                remaining = [(entity, row["cost"]) for entity,row in catalog.items() if entity not in bought]
                if tuple(pair for pair in remaining if pair[1] <= data["gold"]) != offered:
                    raise Blocked("Timewarp choices do not match remaining affordable cards")
                for (entity,_),row in zip(offered,view["choices"],strict=True):
                    catalog[entity] = deepcopy(row)
                # Unaffordable tiles retain physical positions but have no legal binding.
                view["choices"] = [catalog[entity] for entity,_ in remaining]
                view["pending"] = 8
                snapshot["client"] = dict(snapshot["client"], timewarp_menu=True,
                                          market_row_entities=[entity for entity,_ in remaining])
                view["pending_source"] = None
                view["global"]["chronum"] = data["gold"]
                # Keep normal gold distinct from the active market currency.
                view["global"]["gold"] = 0
                snapshot["approximation"]["fields"]["global.gold"] = dict(value=0, reason="normal gold unavailable inside Timewarp")

    def decide(self, snapshot, bindings):
        if not bindings:
            raise Blocked("no verified client options")
        cap = snapshot.get("action_cap", PROFILES[self.action_profile].actions)
        features, cards = encode(snapshot["view"], self.vocabulary, snapshot.get("remaining_actions"),
                                 action_cap=cap, used=snapshot.get("used_actions"),
                                 freeze_presses=snapshot.get("freeze_presses", 0))
        mask = np.zeros(self.network.engine.N_ACTIONS, dtype=bool)
        by_slot = {binding.action: binding for binding in bindings}
        if len(by_slot) != len(bindings) or any(n < 0 or n >= len(mask) or n == 7 or n >= 286 for n in by_slot):
            raise Blocked("ambiguous or forbidden client action")
        mask[list(by_slot)] = True
        # Archived decisions without a precision marker used FP32. Keep them reproducible.
        if snapshot.get("inference_precision") == "cpu-bf16":
            scores = self.network.scores(features, cards, mask, cpu_bf16=True)
        else:
            scores = self.network.scores(features, cards, mask)
        slot = int(scores.argmax())
        self.last_inputs = {"features": features, "cards": cards}
        return Decision(snapshot["game_id"], snapshot["revision"], state_stamp(snapshot), slot, by_slot[slot],
                        self.sha, sha256(scores.numpy().tobytes()).hexdigest(),
                        sha256(features.tobytes()+cards.tobytes()).hexdigest(), sha256(mask.tobytes()).hexdigest())
