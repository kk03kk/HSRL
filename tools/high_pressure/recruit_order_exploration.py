"""Widen the conditional action distribution for contested recruit orders in PPO."""

import json
import math

import torch


BUFFS = frozenset({"BG33_817", "BG33_812", "BG28_168"})
ECONOMY = frozenset({"BG28_810", "BG28_805", "BG33_815"})


class RecruitOrderExploration:
    def __init__(self, model, catalog, *, mixture, widening, temperature):
        if not (0 < mixture < 1 and widening > 1 and temperature > 0):
            raise ValueError("Invalid conditional exploration settings")
        self.log_original = math.log1p(-mixture)
        self.log_widened = math.log(mixture)
        self.widening = widening
        self.temperature = temperature
        self.layout = model.layout
        self.hand = model.groups["hand"]
        ids = {card["id"]: card["cid"] + 1 for card in catalog}
        device = next(model.parameters()).device
        self.card_types = torch.zeros(model.card_id.num_embeddings, dtype=torch.int8, device=device)
        for group, cards in enumerate((BUFFS, ECONOMY), 1):
            self.card_types[[ids[key] for key in cards]] = group

    def actions(self, features, cards, legal):
        layout = self.layout
        hand_features, hand_cards, slots, size = self.hand
        minions = features[:, hand_features].reshape(-1, slots, size)[:, :, 1].ne(0)
        types = self.card_types[cards[:, hand_cards].long()]
        legal = legal.bool()
        play = legal[:, layout["A_PLAY"]:layout["A_MAGNETIZE"]].reshape(-1, slots, layout["N_POS"])
        magnetize = legal[:, layout["A_MAGNETIZE"]:layout["A_MOVE"]]
        purchase = legal[:, layout["A_BUY"]:layout["A_SELL"]]
        buff = play & types.eq(1).unsqueeze(2)
        gold = play & types.eq(2).unsqueeze(2)
        develop = play & minions.unsqueeze(2)
        use_buff = buff.flatten(1).any(1) & (develop.flatten(1).any(1) | magnetize.any(1))
        use_gold = ~use_buff & gold.flatten(1).any(1) & purchase.any(1)
        group = torch.zeros_like(legal)
        group[:, layout["A_BUY"]:layout["A_SELL"]] = purchase & use_gold[:, None]
        group[:, layout["A_PLAY"]:layout["A_MAGNETIZE"]] = (
            ((buff | develop) & use_buff[:, None, None]) | (gold & use_gold[:, None, None])
        ).flatten(1)
        group[:, layout["A_MAGNETIZE"]:layout["A_MOVE"]] = magnetize & use_buff[:, None]
        return group

    def transform(self, logits, group):
        # Work on finite numbers even for padded/all-illegal rows. Only members
        # of a nonempty legal group receive new logits.
        scaled = logits.float().masked_fill(~group, -1.e20) / self.temperature
        normalizer = torch.logsumexp(scaled, dim=1, keepdim=True)
        widened = scaled / self.widening
        wide_normalizer = torch.logsumexp(widened, dim=1, keepdim=True)
        relative = torch.logaddexp(
            scaled - normalizer + self.log_original,
            widened - wide_normalizer + self.log_widened,
        )
        return torch.where(group, (relative + normalizer) * self.temperature, logits.float())

def install(ctx, settings):
    import taverngym as tg

    exploration = RecruitOrderExploration(ctx.model, json.loads(tg.catalog_json()),
        mixture=settings["mixture"], widening=settings["widening"], temperature=ctx.arguments.temperature)
    forward = ctx.trainer.model_output

    def model_output(model, features, cards, legal, precision):
        output = forward(model, features, cards, legal, precision)
        group = exploration.actions(features, cards, legal)
        return output._replace(logits=exploration.transform(output.logits, group))

    ctx.trainer.model_output = model_output
