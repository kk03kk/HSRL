"""Shared action-score correction for recruit-phase economy decisions."""

import json

import taverngym as tg
import torch
from torch import nn


SCHEMA = "unified-economy-2"
SUPPORTED_SCHEMAS = ("unified-economy-1", SCHEMA)
LESSONS = (
    "apple_buy", "crew_opening", "apple_opening", "crew_pair", "whelp_pair",
    "armor_buy", "armor_play", "coin", "refresh", "apple", "brann", "end", "followup_buy",
)
CARD_IDS = {
    "apple": "BG28_966",
    "crew": "PRE15_136260",
    "whelp": "PRE15_105523",
    "armor": "BG28_500",
    "coin": "BG28_810",
    "brann": "BGS_Treasures_030",
}


class UnifiedEconomy(nn.Module):
    """One shared network emits bounded offsets for supported legal actions."""

    def __init__(self, base, schema=SCHEMA):
        super().__init__()
        if schema not in SUPPORTED_SCHEMAS:
            raise ValueError("Unexpected unified economy format")
        self.extended_scope = schema == SCHEMA
        self.groups = base.groups
        self.global_cards = base.global_cards
        catalog = json.loads(tg.catalog_json())
        self.ids = {
            kind: 1 + next(card["cid"] for card in catalog if card["id"] == name)
            for kind, name in CARD_IDS.items()
        }
        descriptions = [card["text"].lower() for card in catalog]
        self._lookup("battlecry", [card["kind"] == "minion" and "battlecry:" in text
                                  for card, text in zip(catalog, descriptions, strict=True)], catalog)
        self._lookup("legacy_synergy", [any(s in text for s in (
            "after you refresh", "whenever you refresh", "when you refresh",
            "each time you refresh", "you cast a tavern spell", "you cast a spell",
        )) for text in descriptions], catalog)
        self._lookup("spell_synergy", [any(s in text for s in (
            "you cast", "you play a spell", "each spell", "after a spell", "armor",
            "tavern spell you", "spells you've cast", "you've cast",
        )) for text in descriptions], catalog)
        self._lookup("refresh_synergy", [any(s in text for s in (
            "you refresh", "you reroll", "refreshes", "tavern is refreshed",
        )) for text in descriptions], catalog)
        self._lookup("on_spell", [any(s in text for s in (
            "you cast a tavern spell", "you cast a spell", "you play a spell",
            "you play a card", "you cast spells", "each spell you cast",
        )) for text in descriptions], catalog)
        self._lookup("on_spend", [any(s in text for s in (
            "after you spend", "whenever you spend", "you buy a tavern spell", "you buy a spell",
        )) for text in descriptions], catalog)
        self._lookup("fodder", ["fodder" in text for text in descriptions], catalog)
        self._lookup("demon", [bool({"DEMON", "ALL"}.intersection(card.get("races", ()))) for card in catalog], catalog)
        names = {tg.action_name(i): i for i in range(tg.N_ACTIONS)}
        self.register_buffer("recruit_effects", torch.tensor([
            i for name, i in names.items() if name.startswith(("HeroPower(", "Activate(", "DarkGift"))
        ], dtype=torch.long), persistent=False)
        self.register_buffer("sell", torch.tensor([
            i for name, i in names.items() if name.startswith("Sell(")
        ], dtype=torch.long), persistent=False)
        for attr, pattern, zone in (
            ("play", "Play {{ hand: {}, pos: 0 }}", "hand"),
            ("buy", "Buy({})", "shop"),
        ):
            self.register_buffer(attr, torch.tensor([
                names[pattern.format(i)] for i in range(self.groups[zone][2])
            ]), persistent=False)
        self.refresh = names["Refresh"]
        self.end = names["EndTurn"]
        self.upgrade = names["Upgrade"]
        self.freeze = names["Freeze"]
        for attr, ids in (
            ("delayed_actions", [self.end, self.refresh, self.upgrade]),
            ("refresh_slot", [self.refresh]),
            ("end_slot", [self.end]),
        ):
            self.register_buffer(attr, torch.tensor(ids), persistent=False)
        self.net = nn.Sequential(nn.Linear(52, 64), nn.SiLU(), nn.Linear(64, len(LESSONS)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[5:7].fill_(-4)
            self.net[-1].bias[8:11].fill_(-4)

    def _lookup(self, name, flags, catalog):
        values = torch.zeros(tg.N_CARDS, dtype=torch.bool)
        values[torch.tensor([card["cid"] + 1 for card in catalog])] = torch.tensor(flags)
        self.register_buffer(name, values, persistent=False)

    @torch.no_grad()
    def inherit_opening(self, legacy):
        """Warm-start the five opening outputs inside the shared network."""
        self.net[0].weight[:32].zero_()
        self.net[0].weight[:32, :14].copy_(legacy.net[0].weight)
        self.net[0].bias[:32].copy_(legacy.net[0].bias)
        self.net[-1].weight[:5, :32].copy_(legacy.net[-1].weight[:5])
        self.net[-1].bias[:5].copy_(legacy.net[-1].bias[:5])

    def context(self, x, cards, legal, base_logits, *, gate_override=None, gate_eligibility=False,
                gate_details=False):
        x = x.float()
        legal = legal.bool()
        board, hand, shop = (cards[:, self.groups[zone][1]].long() for zone in ("board", "hand", "shop"))
        visible = torch.cat((board, *(cards[:, span].long() for span in self.global_cards)), dim=1)
        shop_span, _, shop_n, shop_width = self.groups["shop"]
        hand_span, _, hand_n, hand_width = self.groups["hand"]
        offers = x[:, shop_span].reshape(-1, shop_n, shop_width)
        held = x[:, hand_span].reshape(-1, hand_n, hand_width)
        cost = (offers[:, :, 2] * 5).round().int()
        gold = (x[:, 7] * 10).round().int()
        armor = (x[:, 6] * 20).round().int()
        turn = (x[:, 0] * 20).round().int()
        board_count = (board > 0).sum(1)
        hand_count = (hand > 0).sum(1)
        hand_battlecries = self.battlecry[hand]
        playable_battlecries = (hand_battlecries & (held[:, :, 3] == 0)).sum(1)
        old_synergy = self.legacy_synergy[board].sum(1) + self.legacy_synergy[cards[:, :3].long()].sum(1)
        spells = self.spell_synergy[visible].sum(1)
        refreshes = self.refresh_synergy[visible].sum(1)
        buy_legal = legal[:, self.buy]
        play_legal = legal[:, self.play]
        buys_minion = offers[:, :, 1] > 0
        gold_purchase = (shop != 0) & (offers[:, :, -1] == 0)
        unlock = gold_purchase & (cost == gold[:, None] + 1) & ~buy_legal
        owned = torch.cat((board, hand), dim=1)
        pair = ((shop.unsqueeze(-1) == owned.unsqueeze(1)) & (shop.unsqueeze(-1) != 0)).any(-1)
        affordable_minions = (buy_legal & buys_minion).sum(1)
        unlock_minions = (unlock & buys_minion).sum(1)
        unlock_pairs = (unlock & buys_minion & pair).sum(1)
        unlock_spells = (unlock & ~buys_minion).sum(1)
        potential_power = ((x[:, 16] > 0) & ((x[:, 17] * 5).round() == gold + 1)) | (
            (x[:, 19] > 0) & ((x[:, 20] * 5).round() == gold + 1)
        )
        apple = shop == self.ids["apple"]
        crew = shop == self.ids["crew"]
        whelp = shop == self.ids["whelp"]
        owns_crew = (owned == self.ids["crew"]).any(1)
        owns_whelp = (owned == self.ids["whelp"]).sum(1)
        t1 = turn == 1
        t3 = turn == 3
        early = (turn <= 4) & (turn >= 2)
        boot = t1 & (gold == 3) & apple.any(1) & crew.any(1) & (board_count == 0) & (hand_count == 0)
        after_apple = t1 & (gold == 2) & crew.any(1) & ~apple.any(1) & (board_count == 0) & (hand_count == 0)
        opening_apple = (hand == self.ids["apple"]) & t1[:, None] & (crew.any(1) | owns_crew)[:, None]
        opening_play = opening_apple & ~owns_crew[:, None]
        independent_spell = ~self.on_spell[visible].any(1)
        independent_buy = independent_spell & ~self.on_spend[visible].any(1)
        armor_buy = (shop == self.ids["armor"]) & (armor >= 5)[:, None] & independent_buy[:, None]
        armor_play = (hand == self.ids["armor"]) & (armor >= 5)[:, None] & independent_spell[:, None]
        first_turn_empty_coin = self.extended_scope & t1 & (gold == 0) & independent_spell & (
            (unlock_minions + unlock_spells == 0) & ~potential_power
            & ((x[:, 11] * 10).round() != 1)
        )
        coin_play = (hand == self.ids["coin"]) & (
            (early & (gold <= 2)) | first_turn_empty_coin
        )[:, None]
        useful_refresh = (refreshes > 0) | (self.demon[board].any(1) & self.fodder[visible].any(1))
        refresh_turn = early | (self.extended_scope & t1)
        free = legal[:, self.refresh] & (x[:, 14] > 0) & (gold == 0) & refresh_turn & ~useful_refresh
        after_upgrade = gold - (x[:, 11] * 10).round().int()
        minion_after_upgrade = (gold_purchase & buys_minion & (cost <= after_upgrade[:, None])).any(1)
        # Resolve an affordability ambiguity using the base policy's own alternatives.
        # Selling to make a purchase can make an apple useful even at current zero buy capacity.
        uncorrected = base_logits.detach().float().masked_fill(~legal, -10000)
        top_sale = uncorrected[:, self.sell].amax(1)
        top_purchase = uncorrected[:, self.buy].amax(1)
        delayed = uncorrected[:, self.delayed_actions].amax(1)
        sale_possible = unlock_minions > 0
        upgrade_turn = (turn >= 2) & (turn <= 6) if self.extended_scope else (turn == 2)
        upgrade_possible = upgrade_turn & legal[:, self.upgrade] & ~minion_after_upgrade
        if gate_override is None:
            sale_purchase_line = sale_possible & (top_sale > delayed)
            upgrade_constrained = upgrade_possible & (uncorrected[:, self.upgrade] >= top_purchase)
        else:
            sell, upgrade = gate_override
            sale_purchase_line = sale_possible & sell
            upgrade_constrained = upgrade_possible & upgrade
        no_affordable_minion = affordable_minions == 0
        apple_can_wait = (no_affordable_minion & ~sale_purchase_line) | upgrade_constrained
        apple_candidate = (hand == self.ids["apple"]) & ~opening_play
        apple_play = apple_candidate & apple_can_wait[:, None]
        actionable_battlecry = (playable_battlecries > 0) | (buy_legal & self.battlecry[shop]).any(1)
        brann = (hand == self.ids["brann"]) & ~actionable_battlecry[:, None]
        unrelated_play = play_legal & ~(armor_play | coin_play | brann)
        other_play = (unrelated_play & ~apple_play).any(1)
        other_purchase = (buy_legal & ~armor_buy).any(1)
        other_effect = legal[:, self.recruit_effects].any(1) | (useful_refresh & legal[:, self.refresh])
        can_reserve = (gold == 0) & (hand_count < 10) & ~other_purchase & ~other_effect
        reserve_without_apple = (
            (armor_play & play_legal).any(1) | (coin_play & play_legal).any(1) | free
            | (brann & play_legal).any(1)
        )
        reserve = can_reserve & ~other_play & (reserve_without_apple | (apple_play & play_legal).any(1))
        exact_minion = buys_minion & gold_purchase & buy_legal & (cost == gold[:, None])
        followup = exact_minion & (
            (crew & (gold == 2)[:, None]) | (pair & (gold == 3)[:, None])
        ) & (early & (board_count < 5))[:, None]
        support = (
            apple & (boot | (t1 & (gold == 1) & owns_crew))[:, None],
            crew & (boot | after_apple)[:, None],
            opening_play,
            crew & (t3 & (gold >= 2) & (((gold == 5) & (owns_whelp == 1) & (whelp.sum(1) >= 2))
                    | ((gold == 2) & (owns_whelp >= 2))))[:, None],
            whelp & (t3 & (gold == 3) & (owns_whelp > 0) & owns_crew)[:, None],
            armor_buy, armor_play, coin_play,
            free[:, None], apple_play, brann, reserve[:, None], followup,
        )
        vector = torch.stack((
            # The first 14 inputs retain the legacy opening coordinate system.
            x[:, 0], x[:, 5], x[:, 6], x[:, 7], x[:, 11], x[:, 12], x[:, 14], board_count / 7,
            hand_count / 10, hand_battlecries.sum(1) / 4, old_synergy / 4, owns_crew.float(),
            owns_whelp / 3, whelp.sum(1) / 3,
            x[:, 9], x[:, 10], x[:, 13], x[:, 15], x[:, 16], x[:, 19], x[:, 24], x[:, 35],
            x[:, 39], x[:, -2], spells / 4, refreshes / 4, playable_battlecries / 4,
            (buy_legal & self.battlecry[shop]).sum(1) / 4, affordable_minions / 5,
            (buy_legal & ~buys_minion).sum(1) / 4, (buy_legal & pair).sum(1) / 4,
            unlock_minions / 5, unlock_pairs / 4, unlock_spells / 4, potential_power.float(),
            ((x[:, 11] * 10).round() == gold + 1).float(), legal[:, self.upgrade].float(),
            legal[:, self.freeze].float(), upgrade_constrained.float(),
            (held[:, :, 4] > 0).sum(1) / 4, (gold == 0).float(), (gold == 1).float(),
            (gold == 2).float(), (armor == 5).float(), (armor > 5).float(),
            (hand_count >= 9).float(), (board_count >= 7).float(), (x[:, 14] > 0).float(),
            (exact_minion & crew).any(1).float(), (exact_minion & pair).sum(1) / 4,
            (unlock & crew).any(1).float(), other_play.float(),
        ), dim=1)
        if gate_details:
            return vector, support, (sale_possible, upgrade_possible, no_affordable_minion, apple_candidate,
                (unrelated_play & ~apple_candidate).any(1), (unrelated_play & apple_candidate).any(1),
                (play_legal & apple_candidate).any(1), can_reserve, reserve_without_apple)
        if gate_eligibility:
            return vector, support, sale_possible, upgrade_possible
        return vector, support

    def revise(self, output_logits, vector, support, legal):
        weights = self.offsets(vector)
        delta = torch.zeros_like(output_logits, dtype=torch.float32)
        slots = (
            self.buy, self.buy, self.play, self.buy, self.buy, self.buy, self.play,
            self.play, self.refresh_slot, self.play, self.play, self.end_slot, self.buy,
        )
        for index, (actions, applicable) in enumerate(zip(slots, support, strict=True)):
            scale = 0.85 if index in (3, 4) else 1.0
            delta[:, actions] += weights[:, index:index + 1] * scale * applicable
        return output_logits.float() + delta.clamp(-62, 62).masked_fill(~legal.bool(), 0)

    def offsets(self, vector):
        outputs = self.net(vector)
        # Resource-saving outputs act as a penalty only. The approval of a
        # previously correct cast comes from the base model when this tends to zero.
        keep = -62 * outputs[:, 5:7].sigmoid()
        later = -62 * outputs[:, 8:11].sigmoid()
        return torch.cat((62 * outputs[:, :5].tanh(), keep, 62 * outputs[:, 7:8].tanh(),
                          later, 62 * outputs[:, 11:].tanh()), dim=1)

    def apply(self, output, features, cards, legal):
        with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
            vector, support = self.context(features, cards, legal, output.logits)
            correction = self.revise(torch.zeros_like(output.logits, dtype=torch.float32), vector, support, legal)
        return output._replace(logits=output.logits.float() + correction)

    def explain(self, features, cards, legal, base_logits):
        with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
            vector, support = self.context(features, cards, legal, base_logits)
            values = self.offsets(vector).cpu()
            total = self.revise(torch.zeros_like(base_logits, dtype=torch.float32), vector, support, legal).cpu()
        slots = (
            self.buy.tolist(), self.buy.tolist(), self.play.tolist(), self.buy.tolist(), self.buy.tolist(),
            self.buy.tolist(), self.play.tolist(), self.play.tolist(), [self.refresh], self.play.tolist(),
            self.play.tolist(), [self.end], self.buy.tolist(),
        )
        legal = legal.bool().cpu()
        reports = [{} for _ in range(len(features))]
        totals = [{} for _ in range(len(features))]
        for i, (name, ids, active) in enumerate(zip(LESSONS, slots, support, strict=True)):
            active = active.cpu() & legal[:, ids]
            scale = 0.85 if i in (3, 4) else 1.0
            for row, column in active.nonzero().tolist():
                action_id = ids[column]
                action = tg.action_name(action_id)
                details = reports[row].setdefault(action, {})
                details[name] = float(values[row, i]) * scale
                totals[row][action] = float(total[row, action_id])
        return [{"actions": details, "total": applied}
                for details, applied in zip(reports, totals, strict=True)]


class UnifiedPolicy(nn.Module):
    def __init__(self, base, head):
        super().__init__()
        self.base = base
        self.head = head.requires_grad_(False)

    def forward(self, features, cards, legal):
        return self.head.apply(self.base(features, cards, legal), features, cards, legal)


def load_head(base, policy):
    head = UnifiedEconomy(base, policy["schema"]).to(next(base.parameters()).device)
    head.load_state_dict(policy["economy"], strict=True)
    return head.eval().requires_grad_(False)
