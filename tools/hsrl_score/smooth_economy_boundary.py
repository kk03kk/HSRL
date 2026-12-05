"""Experimental continuous variants of the two base-logit economic gates."""

from itertools import product

import torch
from torch import nn

UPGRADE_CONTEXT = 38
OTHER_PLAY_CONTEXT = 51


class SmoothEconomyBoundary(nn.Module):
    def __init__(self, head, width, *, compact=False):
        super().__init__()
        if width <= 0:
            raise ValueError("The soft boundary width must be positive")
        self.head = head.requires_grad_(False)
        self.width = width
        self.compact = compact
        if compact:
            groups = (head.buy, head.play, head.refresh_slot, head.end_slot)
            ids = torch.cat(groups)
            assert ids.unique().numel() == ids.numel()
            self.register_buffer("correction_actions", ids, persistent=False)
            offsets = [0]
            for group in groups:
                offsets.append(offsets[-1] + group.numel())
            buy, play, refresh, end = (slice(a, b) for a, b in zip(offsets, offsets[1:]))
            self.correction_slots = (buy, buy, play, buy, buy, buy, play, play, refresh, play, play, end, buy)

    @property
    def play(self):
        return self.head.play

    def probabilities(self, logits, legal, sale_possible, upgrade_possible):
        head = self.head
        legal = legal.bool()
        scores = logits.float().masked_fill(~legal, -10000)
        sale_margin = scores[:, head.sell].amax(1) - scores[:, head.delayed_actions].amax(1)
        upgrade_margin = scores[:, head.upgrade] - scores[:, head.buy].amax(1)
        sale = (0.5 + sale_margin / (2 * self.width)).clamp(0, 1)
        upgrade = (0.5 + upgrade_margin / (2 * self.width)).clamp(0, 1)
        return sale * (sale_possible & legal[:, head.sell].any(1)), upgrade * upgrade_possible

    def apply_logits_reference(self, features, cards, legal, logits):
        head = self.head
        deltas = []
        zeros = torch.zeros_like(logits, dtype=torch.float32)
        with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
            for sell, upgrade in product((False, True), repeat=2):
                vector, support, sale_possible, upgrade_possible = head.context(
                    features, cards, legal, logits, gate_override=(sell, upgrade),
                    gate_eligibility=True,
                )
                deltas.append(head.revise(zeros, vector, support, legal))
        sale, upgrade = self.probabilities(logits, legal, sale_possible, upgrade_possible)
        weights = torch.stack(((1-sale)*(1-upgrade), (1-sale)*upgrade, sale*(1-upgrade), sale*upgrade))
        correction = (torch.stack(deltas) * weights.unsqueeze(-1)).sum(0)
        return logits.float() + correction

    def compact_deltas(self, vector, support, legal):
        weights = self.head.offsets(vector)
        delta = weights.new_zeros((len(vector), self.correction_actions.numel()))
        for i, (slots, applies) in enumerate(zip(self.correction_slots, support, strict=True)):
            scale = 0.85 if i in (3, 4) else 1.0
            delta[:, slots] += weights[:, i:i + 1] * scale * applies
        return delta.clamp(-62, 62).masked_fill(~legal.repeat(4, 1), 0)

    def apply_logits(self, features, cards, legal, logits):
        head = self.head
        with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
            vector, support, details = head.context(features, cards, legal, logits, gate_details=True)
            sale_possible, upgrade_possible, no_affordable_minion, apple_candidate, unrelated, apple_other, \
                apple_legal, can_reserve, reserve_without_apple = details
            vectors, apple_cases, reserve_cases = [], [], []
            for sell, upgrade in product((False, True), repeat=2):
                effective_upgrade = upgrade_possible & upgrade
                wait = (no_affordable_minion & ~(sale_possible & sell)) | effective_upgrade
                other_play = unrelated | (apple_other & ~wait)
                current = vector.clone()
                current[:, UPGRADE_CONTEXT] = effective_upgrade
                current[:, OTHER_PLAY_CONTEXT] = other_play
                vectors.append(current)
                apple_cases.append(apple_candidate & wait[:, None])
                reserve_cases.append((can_reserve & ~other_play & (reserve_without_apple | (apple_legal & wait)))[:, None])
            applied_support = [part.repeat(4, 1) for part in support]
            applied_support[9] = torch.cat(apple_cases)
            applied_support[11] = torch.cat(reserve_cases)
            if self.compact:
                adjusted_legal = legal[:, self.correction_actions].bool()
                deltas = self.compact_deltas(torch.cat(vectors), applied_support, adjusted_legal)
                deltas = deltas.view(4, len(logits), -1)
            else:
                zeros = torch.zeros_like(logits, dtype=torch.float32).repeat(4, 1)
                deltas = head.revise(zeros, torch.cat(vectors), applied_support, legal.repeat(4, 1)).view(4, *logits.shape)
        sale, upgrade = self.probabilities(logits, legal, sale_possible, upgrade_possible)
        weights = torch.stack(((1-sale)*(1-upgrade), (1-sale)*upgrade, sale*(1-upgrade), sale*upgrade))
        correction = (deltas * weights.unsqueeze(-1)).sum(0)
        if self.compact:
            revised = logits[:, self.correction_actions].float() + correction
            return logits.float().index_copy(1, self.correction_actions, revised)
        return logits.float() + correction

    def apply(self, output, features, cards, legal):
        return output._replace(logits=self.apply_logits(features, cards, legal, output.logits))
