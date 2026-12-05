"""Admit a timed execution path after exact replay and update checks."""

import argparse
import json
from pathlib import Path

from compare_headless_benchmarks import compare
from evaluate_v13 import read, sha


def main(work, execution):
    work = work.resolve()
    baseline = work / "serial-baseline.json"
    result = work / f"serial-{execution}.json"
    comparison = compare(read(baseline), read(result))
    assert comparison["exact"] and comparison["candidate"]["mode"] == execution
    assert comparison["throughput_change"] > 0
    entry_path = work / "resume-entry.json"
    preflight_path = work / f"preflight-{execution}.json"
    entry, preflight = read(entry_path), read(preflight_path)
    assert entry["iteration"] == preflight["iteration"] == 5513 and preflight["optimizer_updates"] == 0
    assert preflight["source_checkpoint_sha256"] == entry["checkpoint_sha256"] == sha(work / "training/latest.pt")
    assert entry["configuration"]["branch"]["policy_mode"] == "main-model-only"
    arm = preflight["arms"][execution]
    source = work / "v13_performance.py"
    chosen = dict(mode=execution, sha256=sha(source))
    if execution == "microbatch-graph":
        chosen["microbatch_sha256"] = sha(work / "ppo_microbatch_graph.py")
    assert arm["execution"] == read(result)["execution"] == chosen
    assert arm["terminal_events"] == 256 and arm["replay"]["log_ratio_rms"] < 1e-5
    receipt = work / "admission.json"
    assert not receipt.exists()
    payload = dict(iteration=5513, execution=execution, preflight=preflight_path.name,
                   branch="main-model-only", timings=comparison)
    receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    files = (receipt, entry_path, preflight_path, baseline, result, work / "inputs.sha256")
    with (work / "admission.sha256").open("x", encoding="utf-8") as stream:
        stream.writelines(f"{sha(path)}  {path.name}\n" for path in files)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("execution", choices=("core-graph", "core-cache", "microbatch-graph"))
    args = parser.parse_args()
    main(args.work, args.execution)
