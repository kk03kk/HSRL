"""Replay the V2.1 desktop turn-five Reborn decision, using public board information.

The opponent in the recorded fight is used only for the retrospective replay.
An optional training bank supplies a separate panel available before targeting.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import taverngym as tg


LOBBY = ["ABERRATION", "DEMON", "DRAGON", "MECHANICAL", "UNDEAD"]
OWN = [("BG29_611", 1, 1), ("BG35_150", 3, 4), ("BG_TTN_401", 9, 7),
       ("BG_TTN_401", 9, 7), ("BG31_177", 3, 1)]
OPPONENT = [("BG33_924", 1, 5), ("BG32_237", 4, 5), ("BG34_500", 14, 18),
            ("BGS_004", 1, 3), ("BG21_015", 4, 4)]
TRAIN_SHA256 = "087454ea81f57ab32da9a66ca668056a42bff432c41b8c46f2e5a3aaa664fae0"


def debug(game, command, **fields):
    return json.loads(game.debug(json.dumps(dict(cmd=command, **fields))))


def initial_state(target):
    rules = json.loads(tg.hsrl_config_json())
    rules["lobby_types"] = LOBBY
    game = tg.Game(372005, json.dumps(rules))
    debug(game, "set_turn", turn=5)
    for seat, (board, hero, armor) in enumerate([
        (OWN, "TB_BaconShop_HERO_22", 9), (OPPONENT, "TB_BaconShop_HERO_16", 12),
    ]):
        debug(game, "set_hero", p=seat, hero=hero)
        debug(game, "set_player", p=seat, tier=3, health=30, armor=armor)
        for slot, (card, atk, hp) in enumerate(board):
            debug(game, "add_minion", p=seat, zone="board", card=card, atk=atk, hp=hp)
            flags = ["DIVINE_SHIELD"] if (seat, slot) == (0, 0) else []
            if (seat, slot) == (0, target):
                flags.append("REBORN")
            debug(game, "edit_minion", p=seat, zone="board", index=slot, keywords=flags)

    state = json.loads(game.state_json())
    player = state["players"][0]
    # Both Automatons were played. Their visible 9/7 already includes the
    # other summon's +3/+2. A later combat summon must apply only the delta.
    player["stats"]["automaton_summons"] = 2
    for slot in (2, 3):
        player["board"][slot].update(counter=1, pbonus_atk=3, pbonus_hp=2)
    game = tg.Game.from_json(json.dumps(state))
    for seat, expected in enumerate((OWN, OPPONENT)):
        view = json.loads(game.view(seat))
        assert set(view["lobby_races"]) == set(LOBBY)
        board = view["me"]["board"]
        assert [(m["id"], m["atk"], m["hp"]) for m in board] == expected
        assert [i for i, m in enumerate(board) if "REBORN" in m["keywords"]] == ([target] if seat == 0 else [])
    return state


def trials(state, n, **options):
    game = tg.Game.from_json(json.dumps(state))
    result = debug(game, "combat_preview", a=0, b=1, n=n, details=True, **options)
    rows = result["trials"]
    if len(rows) != n or any(row["truncated"] for row in rows):
        raise ValueError("Incomplete combat preview")
    return np.array([[row["winner"] == k for k in (0, 1, 2)] for row in rows], dtype=float)


def observed(states, n):
    results = []
    for state in states:
        sides = [trials(state, n, after_start=True, first_attacker=i) for i in (0, 1)]
        results.append(dict(win_loss_tie=np.concatenate(sides).mean(0).tolist(),
                            win_by_first_attacker=[float(sample[:, 0].mean()) for sample in sides]))
    return results


def donor_panel(states, bank, n, *, expected_sha256=TRAIN_SHA256):
    with bank.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("Opponent bank does not match its registered digest")
    with bank.open(encoding="utf8") as stream:
        header = json.loads(next(stream))
        assert header["schema"] == 5 and header["patch"] == "37.2-hsrl"
        donors = [d for line in stream if (d := json.loads(line))["turn"] == 5]
    assert len(donors) == len({d["seed"] for d in donors}) == 300
    outcomes = []
    # This is the board-replay contract. Donors contribute their board and tier.
    for donor in donors:
        row = []
        for state in states:
            branch = deepcopy(state)
            enemy = branch["players"][1]
            board = [dict(m, eid=branch["next_eid"] + 1 + i) for i, m in enumerate(donor["board"])]
            branch["next_eid"] += len(board)
            enemy.update(board=board, last_board=board, tier=donor["tier"])
            branch["seed"] = donor["seed"]
            row.append(trials(branch, n).mean(0))
        outcomes.append(row)
    scores = np.array(outcomes)
    # Select a target on one donor fold, then measure it only on the other.
    # Hash donor IDs so the source ordering of the bank cannot decide the split.
    order = sorted(range(len(donors)), key=lambda i: hashlib.sha256(str(donors[i]["seed"]).encode()).digest())
    folds = [order[::2], order[1::2]]
    validation = []
    for train, test in (folds, folds[::-1]):
        slot = int(scores[train, :, 0].mean(0).argmax())
        difference = scores[test, slot, 0] - scores[test, 0, 0]
        rng = np.random.default_rng(372005)
        sample = rng.choice(difference, size=(10000, len(test)), replace=True)
        validation.append(dict(selected_slot=slot + 1, held_out=len(test), win_gain=float(difference.mean()),
                               donor_ci95=np.quantile(sample.mean(1), [.025, .975]).tolist()))
    return dict(boards=len(donors), trials_each=n, win_loss_tie=scores.mean(0).tolist(), cross_validation=validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, help="Registered train.jsonl for opponent-blind target selection")
    parser.add_argument("--bank-sha256", default=TRAIN_SHA256, help="Expected digest for the selected opponent bank")
    parser.add_argument("--trials", type=int, default=4000, help="Per target and opening side on the observed boards")
    parser.add_argument("--donor-trials", type=int, default=64)
    args = parser.parse_args()
    if not all(1 <= n <= 5000 for n in (args.trials, args.donor_trials)):
        parser.error("Native combat preview supports 1–5000 trials per call")
    states = [initial_state(i) for i in range(len(OWN))]
    result = dict(engine=tg.build_info()["source_hash"], own=OWN, observed=observed(states, args.trials),
                  trials_per_first_attacker=args.trials)
    if args.bank:
        result["development_opponents"] = donor_panel(states, args.bank, args.donor_trials,
                                                      expected_sha256=args.bank_sha256)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
