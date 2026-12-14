"""Require the full continuation and every training iteration to pass before chaining."""

import os
import sys
from pathlib import Path

d = Path(os.environ["SLURM_SUBMIT_DIR"])
v = Path(os.environ["V"])
n = Path(os.environ["N"])
sys.path[:0] = [str(d), str(n)]
from bind import check, manifest, read, save, sha
from research_cycle import anchor_weights, inspect_iteration

parent = Path((d / "parent").read_text().strip())
m, b = check(parent)
ep, new = check(d)
r = read(d / "release.json")
cfg = read(d / "recipe.json")
con = read(d / "continuation.json")
entry = read(d / "resume-entry.json")
health = read(d / "course-health.json")
assert all(r[k] == x for k, x in m.items()) and all(r["policy"][k] == x for k, x in b.items())
assert r["arena"] == read(v / "package" / (d / "curve").read_text().strip() / "arena.json")
assert r["arena"]["engine"] == read(d / "endpoint.json")["config"]["source"]
assert con["parent_sha256"] == entry["parent_sha256"] == m["checkpoint_sha256"]
assert (
    entry["optimizer_states"] == 127
    and entry["rng_restored"]
    and entry["verified_before_first_batch"]
)
assert entry["optimizer_updates"] == entry["sampled_games"] == 0
assert int(con["next_game_seed"]) == m["next_game_seed"] and con["iteration"] == m["iteration"]
assert health["elapsed_seconds"] >= 180 and health["turn_limit_replacements"] == 0
assert cfg["natural_ppo"] == read(n / "sAnchor13/recipe.json")["natural_ppo"]
assert cfg["reward_mode"] == "linear-rank" and cfg["temperature"] == 3
assert cfg["train_reward"] == [(9 - 2 * k) / 7 for k in range(1, 9)]
assert read(d / "endpoint.json")["execution"]["kl_anchor_sha256"] == sha(d / "kl_anchor.py")
contract = {
    "anchor_policy_sha256": b["sha256"],
    "anchor_coefficient": 0.02,
    "temperature": 3,
    "next_game_seed": m["next_game_seed"],
    "parent_iteration": m["iteration"],
}
weights = anchor_weights(contract, r, cfg)
first, counts = None, []
for i in range(m["iteration"] + 1, ep["iteration"] + 1):
    step = read(d / "training" / f"iteration-{i}.json")
    q = inspect_iteration(step, contract, weights)
    assert i == q["iteration"] and q["cutoff"] <= 4
    if first is None:
        first = dict(**q, rollout=step["sampling"]["rollout_sha256"])
    counts.append(q)
assert len(counts) >= 12 and sum(q["decisions"] for q in counts) == health["decisions"]
assert sum(q["cutoff"] for q in counts) == health["combat_cutoff_replacements"]
assert max(q["kl"] for q in counts) == health["max_final_kl"]
if (d / "mode").read_text().strip() == "first":
    smoke = read(Path((d / "smoke").read_text().strip()) / "verified.json")
    assert smoke["first"]["rollout"] == first["rollout"]
    assert smoke["parent"] == m and smoke["train"] == r["arena"]["train_bank_sha256"]
receipt = {
    "parent": m,
    "endpoint": ep,
    "policy": new["sha256"],
    "train": r["arena"]["train_bank_sha256"],
    "first": first,
    "decisions": health["decisions"],
    "gps": health["games_per_second"],
    "iterations": len(counts),
    "max_kl": health["max_final_kl"],
    "cutoffs": health["combat_cutoff_replacements"],
}
save(d / "verified.json", receipt)
manifest(
    d / "verified.sha256",
    [
        d / f
        for f in (
            "verified.json",
            "course-health.json",
            "endpoint.json",
            "final-policy.pt",
            "training/latest.pt",
            "continuation.sha256",
            "static.sha256",
            "inputs.sha256",
        )
    ],
)
print(receipt)
print("SMOKE_ALL_OK" if (d / "mode").read_text().strip() == "smoke" else "SEGMENT_OK")
