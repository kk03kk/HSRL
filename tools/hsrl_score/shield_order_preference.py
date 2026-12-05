"""An isolated research readout for competing orders around the BG33_817 spell."""
import numpy as np


def action_features(features, cards, legal, layout, hand, board, shop, spell_id):
    """Describe directly visible shield gains and purchases that may merge shields."""
    batch = len(features)
    hs, hc, nh, item_width = hand
    bs, bc, nb, minion_width = board
    _, sc, ns, _ = shop
    h = features[:, hs].reshape(batch, nh, item_width)
    b = features[:, bs].reshape(batch, nb, minion_width)
    hand_ids, board_ids, shop_ids = cards[:, hc], cards[:, bc], cards[:, sc]
    # The native item starts with nine item fields followed by the minion features.
    shield_hand = (h[:, :, 1] != 0) & (h[:, :, 16] > 0)
    shield_board = b[:, :, 7] > 0
    play = slice(layout["A_PLAY"], layout["A_MAGNETIZE"])
    mag = slice(layout["A_MAGNETIZE"], layout["A_MOVE"])
    cast = np.zeros_like(legal, dtype=bool)
    cast[:, play] = np.broadcast_to((hand_ids == spell_id)[:, :, None],
        (batch, nh, layout["N_POS"])).reshape(batch, -1)
    cast &= legal.astype(bool)
    result = np.zeros((*legal.shape, 3), dtype=np.float32)
    result[:, play, 0] = np.broadcast_to(shield_hand[:, :, None],
        (batch, nh, layout["N_POS"])).reshape(batch, -1)
    result[:, mag, 1] = (shield_hand[:, :, None] & ~shield_board[:, None, :]).reshape(batch, nh * nb)
    for i in range(ns):
        cid = shop_ids[:, i, None]
        board_copies = (board_ids == cid) & (b[:, :, 5] == 0)
        hand_copies = (hand_ids == cid) & (h[:, :, 1] != 0) & (h[:, :, 14] == 0)
        result[:, layout["A_BUY"]+i, 2] = ((cid[:, 0] > 0) & ((board_copies & shield_board).sum(1) > 0)
                                          & ((board_copies.sum(1) + hand_copies.sum(1)) >= 2))
    result *= (legal.astype(bool) & cast.any(1)[:, None])[:, :, None]
    return result, cast


def greedy(logits, descriptors, cast, weights):
    """Reconsider only a raw top choice involved in a supported comparison."""
    natural = logits.argmax(1)
    rows = np.arange(len(natural))
    supported = descriptors.any(2) | cast
    adjusted = np.where(supported, logits + descriptors @ weights, -np.inf)
    active = supported[rows, natural] & descriptors.any(axis=(1, 2)) & cast.any(1)
    return np.where(active, adjusted.argmax(1), natural)
