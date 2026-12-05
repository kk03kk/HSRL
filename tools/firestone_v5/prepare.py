"""Freeze evaluation splits and carry the audited PPO contract forward."""

from collections import Counter
import json
from pathlib import Path

from bank_receipt import publish


root = Path.cwd()
baseline = root.parent / "37.2-firestone-v4-prep-20261203"
plan = json.loads((baseline / "plan.json").read_bytes())
plan.update(separate_production_checkpoint=True, approved_plan_reward="B")
publish(root / "plan.json", plan)
publish(root / "reward-assessment.json", {
    "selected": "B", "basis": "analytical", "short_training_started": False,
    "reference": "matched v4-1880 cohort and three historical high-ladder scenarios",
    "adjacent_first_to_eighth_tradeoff": {"A": 3.844, "B": 1.208},
    "reward_mean": {"A": 0.2811, "B": 0.2813}, "reward_std": {"A": 0.3851, "B": 0.3876},
})

source = json.loads((baseline / "dev-seeds.json").read_bytes())
seen = Counter()
panel = []
for row in source:
    lobby = row["lobby"]
    if seen[lobby] < 8:
        panel.append(row)
        seen[lobby] += 1
assert len(panel) == 2016 and set(seen.values()) == {8}
publish(root / "reward-seeds.json", panel)

target = root / "evaluation/bank"
target.mkdir(parents=True, exist_ok=True)
pointer = target / "v4-1880"
if not pointer.exists():
    pointer.symlink_to(baseline / "evaluation/bank/v4-1880", target_is_directory=True)
