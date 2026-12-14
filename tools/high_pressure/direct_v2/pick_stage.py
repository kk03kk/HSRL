"""Choose once on tracking panels. The final and control panels use new seeds."""

import json
import os
import subprocess
from pathlib import Path

d = Path(os.environ["SLURM_SUBMIT_DIR"])
read = lambda p: json.loads(p.read_bytes())
rows = []
for index in range(1, 5):
    pair = {}
    for phase in ("selection", "legacy"):
        p = d.parent / f"{phase}{index}"
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "receipts.sha256", "frozen.sha256"], cwd=p, check=True
        )
        pair[phase] = read(p / "results.json")
    normal, legacy = pair["selection"], pair["legacy"]
    assert normal["policy"] == legacy["policy"] and normal["target"] == legacy["target"]
    assert normal["bank"] != legacy["bank"]
    assert all(o["all"]["n"] == 3000 for o in pair.values())

    # Equal weight to the two different environments. Correlated panels, no pooled CI.
    def mean_delta(k, pair=pair):
        return sum(z["all"][k]["delta"][0] for z in pair.values()) / 2

    warning = any(
        z["all"]["tail"]["delta"][1] > 0
        or z["all"]["win"]["delta"][2] < 0
        or any(z[group]["gain"]["delta"][2] < 0 for group in ("all", "mech", "other"))
        for z in pair.values()
    )
    rows.append(
        {
            "stage": index,
            "warning": warning,
            "gain": mean_delta("gain"),
            "high": mean_delta("high_win"),
            "wins": mean_delta("win"),
            "policy": normal["policy"],
            "target": normal["target"],
        }
    )
selected = max(rows, key=lambda z: (not z["warning"], z["gain"], z["high"], z["wins"]))
with (d / "selected.json").open("x") as f:
    json.dump(dict(**selected, candidates=rows, auto_promote=False), f, indent=2)
print("SELECTED_FOR_TEST", selected["stage"], selected["policy"])
