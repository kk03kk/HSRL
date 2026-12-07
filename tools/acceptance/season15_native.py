"""Exercise the installed release wheel against the frozen HSRL rules and layout."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import taverngym as tg


def main(source, old_layout):
    cfg = json.loads(tg.hsrl_config_json())
    dims = [tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS, tg.N_CARDS]
    contract = {"dimensions": dims, "rules": tg.server_rules_version(), "layout": dict(tg.layout())}
    assert contract == json.loads(old_layout.read_bytes())
    assert contract["rules"] == "37.2-hsrl" and cfg["num_players"] == 8 and cfg["hsrl_actions"]
    assert cfg["turn_action_caps"] == [150] and cfg["max_actions_per_turn"] == 150
    assert cfg["freeze_presses_per_turn"] == 1 and cfg["timewarp_purchase_only"]
    info = tg.build_info()
    assert info["profile"] == "release" and tg.build_is_current(source)
    card_path = source / "crates/taverngym/data/cards-37.2.json"
    card_bytes = card_path.read_bytes()
    ids = [c["id"] for c in json.loads(card_bytes)["cards"]]
    assert all(tg.card_info(i)[0] == expected for i, expected in enumerate(ids, 1))

    slots = 12
    seed = 374203
    serial = tg.BatchEnv(slots, seed=seed, config=cfg, threads=1)
    parallel = tg.BatchEnv(slots, seed=seed, config=cfg, threads=4)
    restored = tg.BatchEnv(slots, seed=seed, config=cfg, threads=3)
    rng = np.random.default_rng(seed)
    rejected = 0
    terminal_samples = 0
    actions = 0
    disabled = [i for i in range(tg.N_ACTIONS) if tg.action_name(i).startswith(("Cancel", "Move"))]
    assert len(disabled) == 50
    pending_kinds = set()

    for step in range(1100):
        if step in {0, 37, 99, 217, 603}:
            for slot in range(slots):
                snap = serial.save(slot)
                for menu in json.loads(snap)["game"]["players"][0]["pending"]:
                    pending_kinds.update(menu)
                restored.load(slot, snap)
                assert restored.save(slot) == snap
        a, b, c = serial.observe(), parallel.observe(), restored.observe()
        assert all(np.array_equal(a[k], b[k]) and np.array_equal(a[k], c[k]) for k in a)
        mask = a["action_mask"]
        assert not mask[:, disabled].any()
        choice = np.zeros(slots, dtype=np.int64)
        for slot in np.flatnonzero(a["ready"]):
            legal = np.flatnonzero(mask[slot])
            choice[slot] = 0 if 0 in legal and rng.random() < 0.24 else rng.choice(legal)
        actions += int(a["ready"].sum())
        x, y, z = serial.step(choice), parallel.step(choice), restored.step(choice)
        for i in (0, 1):
            assert np.array_equal(x[i], y[i]) and np.array_equal(x[i], z[i])
        for k in x[2]:
            assert np.array_equal(x[2][k], y[2][k]) and np.array_equal(x[2][k], z[2][k])
        rejected += int(x[2]["rejected"].sum())
        terminal_samples += int(x[1].sum())

    assert rejected == 0 and terminal_samples >= slots
    saves = [serial.save(slot) for slot in range(slots)]
    assert saves == [parallel.save(slot) for slot in range(slots)]
    assert saves == [restored.save(slot) for slot in range(slots)]
    save = json.loads(saves[0])
    card_fingerprint = save["game"]["card_table"]
    save["game"]["card_table"] ^= 1
    try:
        restored.load(0, json.dumps(save))
    except ValueError as err:
        assert "card table" in str(err)
    else:
        raise AssertionError("snapshot with a foreign card table was accepted")
    assert restored.save(0) == saves[0]

    print(json.dumps({
        **contract, "client_data": tg.game_version(), "native": info,
        "card_table_fingerprint": card_fingerprint,
        "card_table_sha256": hashlib.sha256(card_bytes).hexdigest(),
        "ordered_card_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "actions": actions, "terminals": terminal_samples, "rejected": rejected,
        "threads": [1, 3, 4], "snapshot_pending_types": sorted(pending_kinds),
        "trajectory_sha256": hashlib.sha256("\n".join(saves).encode()).hexdigest(),
    }, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
