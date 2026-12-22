"""Read the active experiment and journal each wake. No submission or client input."""
import argparse
import datetime as dt
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "runs/autonomy"
REGISTRY = ROOT / "deploy/37.2.2-direct-v1.json"


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def run(*args, timeout=40):
    return subprocess.check_output(args, cwd=ROOT, encoding="utf-8", timeout=timeout).strip()


def anchor_weights(cfg, release, recipe):
    """Use the registered frozen parent, separately from the legacy BC penalty."""
    anchor = release["training"].get("kl_anchor")
    if "anchor_coefficient" not in cfg:
        require(anchor is None, "unregistered KL anchor")
        return None
    policy = release["policy"]
    coef = cfg["anchor_coefficient"]
    # ppo_contract describes the checkpoint being loaded. The trainer applies
    # natural_ppo only after that check, before collecting the first rollout.
    weights = dict(recipe["ppo_contract"]["recipe"])
    current = recipe.get("natural_ppo", weights)
    entropy = current["entropy"]
    require(math.isfinite(entropy) and entropy >= 0
            and entropy == cfg.get("entropy_coefficient", weights["entropy"]),
            "entropy coefficient contract")
    weights.update(entropy=entropy, temperature=current["temperature"])
    require(math.isfinite(coef) and coef > 0 and policy["sha256"] == cfg["anchor_policy_sha256"]
            and weights["temperature"] == cfg["temperature"]
            and recipe["ppo_contract"]["root"]["bc_kl_scale"] == 0
            and anchor == dict(policy=policy["path"], policy_sha256=policy["sha256"],
                               coef=coef, temperature=cfg["temperature"]), "KL anchor contract")
    return weights


@lru_cache(maxsize=1)
def lift_lobby_mask():
    """Use the same frozen ten-tribe draw in the repo and standalone audit."""
    import runpy
    path = ROOT / "tools/high_pressure/lobby_course.py"
    if not path.is_file():
        path = Path(__file__).resolve().with_name("lobby_course.py")
    require(digest(path) == "84762f138800378939c72d3456b7e7da4da714be40b01f008294644ab0c73a9a",
            "lift lobby draw changed")
    return runpy.run_path(str(path))["mask"]


def check_mixed_starts(s, curriculum=None):
    field = s["fields"]["seven"]
    forks = field["forks"]
    high, normal = (field["starts"][key] for key in ("high", "normal"))
    require(len(forks) == len({f[0] for f in forks}) == len({f[1] for f in forks})
            == sum(high["ranks"]), "mixed origin count")
    expected_no_mech = len(forks)
    if (curriculum or {}).get("version") in ("lift14", "link14"):
        mask = lift_lobby_mask()
        # A retry may change the future salt, never the logical lobby.
        lobbies = [mask(f[0], 10) for f in forks]
        require(lobbies == [mask(f[1], 10) for f in forks], "mixed lobby mismatch")
        expected_no_mech = sum(not (lobby & 16) for lobby in lobbies)
    require(high["no_mech"] == expected_no_mech, "mixed origin count")
    require(len(forks) + sum(normal["ranks"]) == s["terminal_events"]
            and normal["discarded_prefix"] == 0
            and sum(f[3] for f in forks) == high["discarded_prefix"]
            and sum(f[4] for f in forks) == high["decisions"]
            and normal["decisions"] + high["decisions"] == s["decisions"], "mixed decision count")
    require(all(f[0] in range(*s["seed_range"]) and f[0] % 8 == f[1] % 8 == f[2] % 8
                and f[3] > 0 and f[4] > 0 and 1 <= f[5] <= 8 for f in forks)
            and high["ranks"] == [sum(f[5] == rank for f in forks) for rank in range(1, 9)],
            "mixed seat or rank")
    return dict(forks=len(forks), decisions=high["decisions"], discarded=high["discarded_prefix"])


def check_actor_tiers(s, curriculum):
    """Count all current-tier choices, including games played from turn one."""
    lo, hi = curriculum["policy_advantage_weights"]
    threshold = curriculum["tier_threshold"]
    t = s["actor_tiers"]
    counts = t["counts"]
    require(len(counts) == 8 and counts[0] == 0 and all(type(n) is int and n >= 0 for n in counts)
            and sum(counts) == s["decisions"] and 1 < threshold < len(counts)
            and sum(counts[threshold:]) == t["high"] and 0 < t["high"] < s["decisions"],
            "actor tier counts")
    require(0 < lo < hi and math.isfinite(hi) and abs(t["pre_rms"] - 1) < 1e-4
            and lo * t["pre_rms"] <= t["post_rms"] <= hi * t["pre_rms"], "actor advantage scale")
    return dict(high=t["high"], counts=counts, post_rms=t["post_rms"])


def check_training_reward(s, rewards):
    field = s["fields"]["seven"]
    groups = [g["ranks"] for g in field["by_lobby"].values()]
    require(len(rewards) == 8 and all(math.isfinite(v) for v in rewards)
            and all(len(g) == 8 and all(type(n) is int and n >= 0 for n in g) for g in groups)
            and sum(map(sum, groups)) == s["terminal_events"], "reward rank counts")
    total = sum(sum(counts) * reward for counts, reward in zip(zip(*groups), rewards, strict=True))
    require(abs(s["reward_sum"] - total) < .001
            and abs(field["utility"] * s["terminal_events"] - total) < .001, "training reward sum")
    return total


def inspect_iteration(row, cfg, weights=None):
    s, o = row["sampling"], row["optimization"]
    before, after = o["before"]["kl"], o["after"]["kl"]
    require(o["stop"] == "all_minibatches" and math.isfinite(before) and math.isfinite(after)
            and abs(before) < 1e-6 and 0 <= after < .03, "optimization or KL")
    seed = int(cfg["next_game_seed"]) + 256 * (row["iteration"] - cfg["parent_iteration"] - 1)
    require(s["seed_range"] == [seed, seed + 256] and s["terminal_events"] == 256
            and s["decisions"] == o["updated_decisions"] > 0, "seed range or sample count")
    result = dict(iteration=row["iteration"], decisions=s["decisions"], kl=after,
                  cutoff=len(s["combat_cutoff_replacements"]), turn_limit=len(s["turn_limit_replacements"]))
    if "curriculum" in cfg:
        result["curriculum"] = check_mixed_starts(s, cfg["curriculum"])
    if "train_reward" in cfg:
        result["reward_sum"] = check_training_reward(s, cfg["train_reward"])
    if "policy_advantage_weights" in cfg.get("curriculum", {}):
        result["actor_tiers"] = check_actor_tiers(s, cfg["curriculum"])
    else:
        require("actor_tiers" not in s, "unregistered actor weighting")
    if "anchor_coefficient" in cfg:
        require(weights is not None and o["anchor"] == 0 and math.isfinite(o["max_grad_norm"])
                and math.isfinite(o["anchor_kl"]) and o["anchor_kl"] > 0, "KL anchor metrics")
        loss = (o["policy"] + weights["value"] * o["value"] + weights["placement"] * o["placement"]
                - weights["entropy"] * o["entropy"] + cfg["anchor_coefficient"] * o["anchor_kl"])
        if "upgrade_marginal_kl" in cfg:
            contract = cfg["upgrade_marginal_kl"]
            require(contract == dict(coefficient=.18, tier=4, turns=[7, 10],
                                     reduction="all_rows", direction="parent_to_current"),
                    "upgrade KL contract")
            extra = o.get("upgrade_kl")
            require(type(extra) in (float, int) and math.isfinite(extra) and extra >= -1e-7,
                    "upgrade KL metric")
            loss += contract["coefficient"] * extra
            result["upgrade_kl"] = extra
        else:
            require("upgrade_kl" not in o, "unregistered upgrade KL")
        require(abs(o["loss"] - loss) < 2e-6, "KL anchor loss")
        result["anchor_kl"] = o["anchor_kl"]
    return result


def check_replacements(original, paired, changes):
    """Follow each paired retry, including retries of a replacement seed."""
    require(len(original) == len(set(original)) == len(paired), "original seed count")
    expected = list(original)
    seen = set(expected)
    for side, old, new in changes:
        require(side in ("a", "b") and type(old) is int and type(new) is int
                and old in expected and new not in seen and new % 8 == old % 8, "paired replacement")
        expected[expected.index(old)] = new
        seen.add(new)
    require(expected == paired, "unexplained paired seed change")


def check_comps(summary):
    ranks = summary["ranks"]
    require(len(ranks) == 8 and all(type(n) is int and n >= 0 for n in ranks), "rank counts")
    totals = [0, 0, 0]
    for counts in summary["comps"].values():
        line = [counts[k] for k in ("games", "top2", "wins")]
        require(all(type(n) is int for n in line) and line[0] >= line[1] >= line[2] >= 0,
                "composition counts")
        totals = [n + m for n, m in zip(totals, line)]
    require(totals == [sum(ranks), sum(ranks[:2]), ranks[0]], "composition totals")


def panel(folder, spec, policy, bank, evaluation_engine=None):
    rows = read(folder / "comparison.json")["all"]
    stats = read(folder / "stats.json")
    paired = folder / "paired.json"
    seeds = read(paired)
    require(len(set(seeds)) == len(seeds) == spec["n"], "paired seed count")
    changes = read(folder / "replacements.json")
    if "seeds_sha256" in spec:
        original = folder.parent / spec["seeds"]
        require(digest(original) == spec["seeds_sha256"], "original seed manifest")
        check_replacements(read(original), seeds, changes)
    result = {}
    classifier = None
    for side, key in (("a", "before"), ("b", "after")):
        if evaluation_engine is not None:
            arena = read(folder / side / (side + ".json"))["arena"]
            require(arena["engine"] == evaluation_engine and arena["holdout_bank_sha256"] == bank,
                    "evaluation arena")
        summary = read(folder / side / "final-comps/summary.json")
        check_comps(summary)
        if side == "a":
            classifier = summary["classifier_sha256"]
        require(classifier and classifier == summary["classifier_sha256"], "composition classifier")
        ranks = summary["ranks"]
        expected = spec["reference"] if side == "a" else policy["iteration"]
        require(summary["iteration"] == expected and summary["policy_sha256"] ==
                (spec["reference_sha256"] if side == "a" else policy["policy_sha256"]),
                "evaluated model does not match registration")
        require(summary["seed_manifest"] == digest(paired) and summary["bank_sha256"] == bank,
                "seed manifest or bank")
        require(len(ranks) == 8 and sum(ranks) == rows[key]["n"] == stats[side]["all"]["n"]
                == spec["n"] and ranks == rows[key]["ranks"], "rank receipts")
        result[side] = ranks
    result["replacements"] = len(changes)
    return result


def trace_probe(base, spec, policy):
    folder = base / spec["root"]
    require(digest(folder / "frozen.sha256") == spec["inputs_sha256"], "trace inputs")
    expected = read(folder / "prior.json")
    actual = read(folder / "new.json")
    require(actual["policy_sha256"] == policy["policy_sha256"]
            and expected and all(actual[k] == v for k, v in expected.items()), "trace replay")
    baseline = expected[spec["baseline"]]["actions"]
    actions = actual[spec["candidate"]]["actions"]
    require(len(actions) == len(baseline) == spec["decisions"], "trace action count")
    return dict(n=len(actions), changed=sum(a != b for a, b in zip(actions, baseline)))


def check_lesson_review(base, spec, jobs, audit_id):
    """A separate review may consume completed shards from a failed reducer."""
    old = spec["recovered_from"]
    require(old["afterok"] == audit_id and jobs.get(audit_id, {}).get("state") == "COMPLETED"
            and jobs.get(old["job"], {}).get("state") == "FAILED", "lesson recovery jobs")
    src, dest = base / old["root"], base / spec["root"]
    require(digest(src / "frozen.sha256") == old["inputs_sha256"]
            and digest(dest / "receipts.sha256") == spec["receipts_sha256"], "lesson recovery inputs")
    receipts = (dest / "receipts.sha256").read_text().splitlines()
    for i in range(8):
        name = f"dev-{i}.json"
        require((src / name).samefile(dest / name) and f"{digest(src / name)}  {name}" in receipts,
                "lesson recovery shard")
    require(f"{digest(dest / 'mismatch.json')}  mismatch.json" in receipts, "lesson mismatch receipt")
    excluded = read(dest / "summary.json")["meta"]["excluded"]
    require(len(excluded) <= 8 and {row[1] for row in read(dest / "mismatch.json")} <= set(excluded),
            "lesson history exclusions")


def lesson_report(report, spec, endpoint):
    meta = report["meta"]
    require(meta["policy"] == endpoint["policy_sha256"] and meta["candidate"] == endpoint["iteration"],
            "lesson endpoint")
    excluded = meta["excluded"]
    require(len(set(excluded)) == len(excluded) and meta["origins"] + len(excluded) == spec["origins"]
            and meta["salts"] == spec["salts"], "lesson sample")
    n = meta["origins"] * meta["salts"]
    require(n > 0, "empty lesson sample")
    result = {}
    kind = spec.get("kind")
    paired = kind in ("lift14", "link14")
    label = "link" if kind == "link14" else "lift"
    names = ["free", "paid"] if paired else ["normal", "ready", "hand", "partial"]
    require(spec.get("conditions", names) == names, "lesson conditions")
    if paired:
        require(meta["parent"] == spec["reference_sha256"] and len(excluded) <= 8,
                f"{label} parent or exclusions")
    for name in names:
        group = report[name]
        if paired:
            require(group["n"] == meta["origins"] and
                    group["n"] == report[name + "_mech"]["n"] + report[name + "_other"]["n"],
                    f"{label} lobby count")
        means = []
        for side in ("parent", "candidate"):
            ranks = group[side]["ranks"]
            require(len(ranks) == 8 and all(type(v) is int and v >= 0 for v in ranks)
                    and sum(ranks) == sum(group[side]["comp"].values()) == n, "lesson ranks")
            means.append(sum(i * v for i, v in enumerate(ranks, 1)) / n)
            if paired:
                parts = [report[name + suffix] for suffix in ("_mech", "_other")]
                require(all(sum(part[side]["ranks"]) == part["n"] * meta["salts"] for part in parts)
                        and ranks == [sum(v) for v in zip(*(p[side]["ranks"] for p in parts), strict=True)],
                        f"{label} lobby ranks")
        if kind == "lift14" and name == "paid":
            require(group["up"]["means"] == [1, 1], "lift paid upgrade")
        if kind == "link14":
            # The paid prefix ends after buying. Never count that as a policy decision.
            for metric in ("bought", "field", "end", "next_end"):
                values = group[metric]["means"]
                require(len(values) == 2 and all(0 <= v <= 1 for v in values), "link rate")
            require(all(e <= f for e, f in zip(group["end"]["means"], group["field"]["means"])),
                    "link field presence")
            if name == "paid":
                require(group["bought"]["means"] == [1, 1], "link paid purchase")
        gain = group["rank"]["gain"]
        require(len(gain) == 3 and gain[1] <= gain[0] <= gain[2]
                and abs(means[0] - means[1] - gain[0]) < 0.000006, "lesson rank gain")
        result[name] = gain
    return result


def transfer_report(report, spec, endpoint):
    meta = report["meta"]
    excluded = meta["excluded"]
    require(meta["policy"] == endpoint["policy_sha256"] and meta["candidate"] == endpoint["iteration"],
            "transfer endpoint")
    require(len(excluded) == len(set(excluded)) and meta["origins"] + len(excluded) == spec["origins"]
            and meta["pairs"] == meta["origins"] * spec["salts"], "transfer count")
    for split in ("dev", "novel", "both"):
        require(report[split + "_all"]["n"] == sum(report[split + "_" + t]["n"] for t in ("high", "ordinary")),
                "transfer starts")
        for track in ("all", "high", "ordinary"):
            group = report[split + "_" + track]
            if split == "both":
                require(group["n"] == sum(report[k + "_" + track]["n"] for k in ("dev", "novel")),
                        "transfer split")
            for side in ("parent", "candidate"):
                rows = group[side]
                require(len(rows["ranks"]) == 8 and
                        sum(rows["ranks"]) == sum(rows["comp"].values()) == group["n"] * spec["salts"],
                        "transfer ranks")
    require(report["both_all"]["n"] == meta["origins"], "transfer total")
    return dict(origins=meta["origins"], pairs=meta["pairs"], excluded=len(excluded),
                high=report["both_high"]["rank"], ordinary=report["both_ordinary"]["rank"],
                novel_high=report["novel_high"]["rank"])


def route_report(data, endpoint, engine, panel_ids, panels):
    require(data["policy"] == endpoint["policy_sha256"] and data["iteration"] == endpoint["iteration"]
            and data["engine"] == engine, "route endpoint")
    require(set(data["panels"]) == set(panel_ids), "route panel names")
    result = {}
    for title, job in panel_ids.items():
        groups = data["panels"][title]
        for label, side in (("before", "a"), ("after", "b")):
            counts = [0] * 8
            for lobby in ("全体", "有机械", "无机械"):
                routes = groups[lobby]["routes"]
                require(set(routes) == {"早升", "晚升", "未升"}, "route labels")
                ranks = [sum(v) for v in zip(*(r[label] for r in routes.values()), strict=True)]
                require(len(ranks) == 8 and sum(ranks) == groups[lobby]["n"], "route count")
                if lobby == "全体":
                    require(ranks == panels[job][side], "route ranks")
                else:
                    counts = [a + b for a, b in zip(counts, ranks)]
            require(counts == panels[job][side], "route lobby split")
        result[title] = {k: groups[k]["rank"] for k in ("全体", "有机械", "无机械")}
    return result


def check_archived_smoke(work, job, jobs, history, live):
    """A purged Slurm ID cannot be an afterok target. Verify the pinned receipt instead."""
    name = job["verified_smoke"]
    smoke = jobs[name]
    key = str(smoke["job"])
    require(job["key"] == "train" and smoke["key"] == "smoke"
            and not job["afterok"] and smoke["parent"] == job["parent"]
            and key not in live and history.get(key, [])[:2] == ["COMPLETED", "0:0"],
            "archived smoke status")
    manifest = work.parent / name / "verified.sha256"
    sha = digest(manifest)
    require(sha == smoke.get("verified_manifest_sha256") == job["archived_smoke_sha256"]
            and f"{sha}  ../{name}/verified.sha256" in (work/"frozen.sha256").read_text().splitlines()
            and (work/"mode").read_text().strip() == "first"
            and Path((work/"smoke").read_text().strip()) == manifest.parent,
            "archived smoke binding")


def resolve_launches(root, registered, live):
    """Resolve IDs published after a smoke test. Only the registry defines the graph."""
    jobs = dict(registered)
    for name, launch in registered.items():
        if launch["key"] != "launch" or str(launch["job"]) in live:
            continue
        path = root / name / "jobs.json"
        require(path.is_file(), name + " missing launch receipt")
        if "jobs_sha256" in launch:
            require(digest(path) == launch["jobs_sha256"], name + " launch receipt changed")
        ids, plan = read(path), launch["planned"]
        require(isinstance(ids, dict) and ids.keys() == plan.keys() and not jobs.keys() & plan.keys()
                and all(isinstance(i, str) and i.isascii() and i.isdigit() and str(int(i)) == i
                        and int(i) > 0 for i in ids.values()), name + " launch IDs")
        resolved = {key: item["job"] for key, item in jobs.items()}
        resolved.update({key: int(i) for key, i in ids.items()})
        for child, template in plan.items():
            jobs[child] = dict(template, job=resolved[child],
                               afterok=[resolved[k] for k in template["requires"]])
    return jobs


def training_bank(spec, job, release, recipe):
    """Pin each optional training variant without changing the default or the exam."""
    if "training_variant" not in job:
        return spec["train_sha256"]
    variant = spec["training_variants"][job["training_variant"]]
    expected = variant["train_sha256"]
    require(expected != spec["holdout_sha256"]
            and release["arena"]["pool_root"] == variant["pool_root"]
            and release["arena"]["pool_manifest_sha256"] == variant["manifest_sha256"]
            and recipe["train_bank_sha256"] == expected
            and recipe["previous_train_bank_sha256"] == job["previous_train_sha256"],
            "training variant binding")
    return expected


def check_chain(spec, live):
    """Read only the declared job graph and small receipts. Never bind or submit."""
    root = ROOT / spec["root"]
    jobs = resolve_launches(root, spec["jobs"], live)
    ids = {str(job["job"]): name for name, job in jobs.items()}
    require(len(ids) == len(jobs), "duplicate chain job")
    lines = run("sacct", "-XnP", "-j", ",".join(ids),
                "-o", "JobIDRaw,State,ExitCode,ElapsedRaw").splitlines()
    history = {row[0]: row[1:] for row in (line.split("|") for line in lines)}
    report = {}
    for name, job in jobs.items():
        work = root / name
        key = str(job["job"])
        queue = live.get(key)
        state, code, elapsed = history.get(key, ("UNKNOWN", "", "0"))
        require(digest(work / "frozen.sha256") == job["frozen_sha256"], name + " frozen")
        ledger = job.get("ledger", job["key"])
        require(ledger == job["key"] or (job["key"], ledger) == ("review", "study"),
                name + " submission role")
        require((work / ".jobs" / (ledger + ".job")).read_text().strip() == key, name + " ledger")
        if "archived_smoke_sha256" in job:
            check_archived_smoke(work, job, jobs, history, live)
        entry = report[name] = dict(job=job["job"], state=queue["state"] if queue else state)
        if queue:
            require(queue["reason"] not in ("JobHeldUser", "DependencyNeverSatisfied", "JobHeldAdmin"),
                    name + " held")
            for parent in job["afterok"]:
                if str(parent) in live and live[str(parent)]["state"] != "COMPLETING":
                    require(f"afterok:{parent}(" in queue["dependency"], name + " missing dependency")
        else:
            require(state == "COMPLETED" and code == "0:0", name + " " + state + " " + code)
        if entry["state"] in ("PENDING", "CONFIGURING", "COMPLETING"):
            continue
        if job["key"] == "launch":
            if not queue:
                entry["submitted"] = len(job["planned"])
            continue
        if job["key"] == "review":
            if not queue:
                if "receipts_sha256" in job:
                    require(digest(work / "receipts.sha256") == job["receipts_sha256"],
                            name + " review manifest")
                files = {line.split()[1] for line in (work / "receipts.sha256").read_text().splitlines()}
                require(files == {panel + side + ".gz" for panel in job["requires"] for side in "ab"},
                        name + " incomplete paired summaries")
            continue
        if job["key"] in ("train", "smoke"):
            if not (work / "continuation.json").exists() and queue and int(elapsed) < 360:
                continue
            parent = ROOT / job["parent"]
            prev = read(parent / "endpoint.json")
            release = read(work / "release.json")
            resume = read(work / "continuation.json")
            require(prev["checkpoint_sha256"] == release["checkpoint_sha256"] == resume["parent_sha256"]
                    and prev["iteration"] == resume["iteration"]
                    and int(prev["next_game_seed"]) == int(resume["next_game_seed"])
                    and release["policy"]["sha256"] == prev["policy_sha256"], name + " continuation")
            if name in (spec["smoke"], "segment1"):
                require(prev["checkpoint_sha256"] == spec["parent_sha256"]
                        and prev["iteration"] == spec["parent_iteration"]
                        and int(prev["next_game_seed"]) == int(spec["next_game_seed"]), name + " origin")
            recipe = read(work / "recipe.json")
            expected_bank = training_bank(spec, job, release, recipe)
            require(release["arena"]["engine"] == spec["engine"]
                    and release["arena"]["native_sha256"] == spec["native_sha256"]
                    and release["arena"]["wheel_sha256"] == spec["wheel_sha256"]
                    and release["arena"]["train_bank_sha256"] == expected_bank
                    and release["arena"]["holdout_bank_sha256"] == spec["holdout_sha256"],
                    name + " field")
            cfg = dict(parent_iteration=prev["iteration"], next_game_seed=resume["next_game_seed"],
                       anchor_coefficient=.02, anchor_policy_sha256=prev["policy_sha256"], temperature=3)
            cfg["entropy_coefficient"] = job.get("entropy_coefficient", .003)
            if "upgrade_marginal_kl" in recipe or "upgrade_marginal_kl" in job:
                require("upgrade_marginal_kl" in job and
                        recipe.get("upgrade_marginal_kl") == job["upgrade_marginal_kl"],
                        name + " upgrade KL recipe")
                cfg["upgrade_marginal_kl"] = job["upgrade_marginal_kl"]
            weights = anchor_weights(cfg, release, recipe)
            objective = recipe.get("entropy_objective", "action")
            require(objective == job.get("entropy_objective", "action"), name + " entropy objective")
            if objective != "action" or "graph_sha256" in job:
                require(objective in ("action", "play-group-v1") and
                        digest(work / "ppo_microbatch_graph.py") == job.get("graph_sha256"),
                        name + " loss implementation")
            first = work / "training" / f"iteration-{prev['iteration']+1}.json"
            if not first.exists() and queue and int(elapsed) < 360:
                continue
            row = read(first)
            if "training_variant" in job:
                require(row["sampling"]["train_bank_sha256"] == expected_bank
                        and prev["config"]["branch"]["arena_plan"]["seven"]["bank_sha256"]
                        == job["previous_train_sha256"], name + " sampled variant")
            entry["first"] = inspect_iteration(row, cfg, weights)
            if "first_rollout_sha256" in job:
                require(row["sampling"]["rollout_sha256"] == job["first_rollout_sha256"]
                        and digest(work / "continuation.sha256") == job["continuation_manifest_sha256"]
                        and digest(work / "start.sha256") == job["start_manifest_sha256"],
                        name + " replay")
            if name == "segment1" or "verified_smoke" in job:
                smoke_name = spec["smoke"] if name == "segment1" else job["verified_smoke"]
                if "archived_smoke_sha256" not in job:
                    require(jobs[smoke_name]["job"] in job["afterok"], name + " missing smoke dependency")
                smoke = read(root / smoke_name / "verified.json")
                require(row["sampling"]["rollout_sha256"] == smoke["first"]["rollout"]
                        and smoke["train"] == expected_bank
                        and smoke["parent"]["checkpoint_sha256"] == prev["checkpoint_sha256"],
                        "first rollout")
            if queue:
                last = max(first.parent.glob("iteration-*.json"), key=lambda f: int(f.stem.split("-")[1]))
                require(time.time()-last.stat().st_mtime < 600, name + " stalled")
                entry["recent"] = inspect_iteration(read(last), cfg, weights)
            else:
                receipt = work / "verified.json"
                if "verified_manifest_sha256" in job:
                    require(digest(work / "verified.sha256") == job["verified_manifest_sha256"],
                            name + " verified manifest")
                require(any(line.split()[0] == digest(receipt) and line.endswith("/verified.json")
                            for line in (work/"verified.sha256").read_text().splitlines()), name + " receipt")
                verified = read(receipt)
                end = read(work/"endpoint.json")
                require(verified["policy"] == end["policy_sha256"] and
                        verified["endpoint"]["checkpoint_sha256"] == end["checkpoint_sha256"]
                        and verified["max_kl"] < .03, name + " endpoint")
                entry.update(end=end["iteration"], gps=verified["gps"], decisions=verified["decisions"])
        elif not queue:
            filename = {"check": "outcomes.json", "pick": "selected.json", "eval": "results.json"}[job["key"]]
            if "receipts_sha256" in job:
                require(digest(work / "receipts.sha256") == job["receipts_sha256"],
                        name + " receipts manifest")
            require(f"{digest(work/filename)}  {filename}" in
                    (work/"receipts.sha256").read_text().splitlines(), name + " receipt")
            result = read(work / filename)
            if job["key"] == "check":
                base = job["panel"]
                require(job["afterok"] == [jobs[base]["job"]], name + " panel dependency")
                paired = read(root / base / "results.json")
                require(result["a"]["iteration"] == spec["parent_iteration"]
                        and result["b"]["iteration"] == paired["candidate"], name + " models")
                sides = [result[k]["groups"]["all"] for k in ("a", "b")]
                require([s["early_wins"] for s in sides] == paired["all"]["early_win"]["totals"],
                        name + " early wins")
                entry.update(early_retained_wins=[s["early_retained_wins"] for s in sides],
                             late_hammer_wins=[s["late_hammer_wins"] for s in sides])
            elif name == "pick":
                entry["selected"] = result["stage"]
            else:
                if "target" in job:
                    require(Path(result["target"]) == ROOT / job["target"], name + " target")
                require(result["all"]["n"] == 3000 and result["bank"] == job["bank_sha256"]
                        and result["policy"] == read(Path(result["target"])/"endpoint.json")["policy_sha256"],
                        name + " panel")
                if "reference" in job:
                    check_chain_reference(work, job, result)
                entry.update(candidate=result["candidate"], gain=result["all"]["gain"]["delta"],
                             wins=result["all"]["win"]["totals"], high=result["all"]["high_win"]["totals"])
    return report


def check_chain_reference(work, job, result):
    """Confirm the nominated parent and the original starts, including paired retries."""
    ref = read(ROOT / job["reference"] / "endpoint.json")
    before = read(work / "guides/a/summary.json")
    require(before["iteration"] == ref["iteration"]
            and before["policy_sha256"] == ref["policy_sha256"]
            and before["bank_sha256"] == result["bank"]
            and before["ranks"] == result["ranks"]["a"], "chain reference")
    seeds = work / "seeds.json"
    paired = work / "scores/paired.json"
    require(digest(seeds) == job["seeds_sha256"]
            and digest(paired) == before["seed_manifest"] == result["seed_sha256"],
            "chain seed manifest")
    check_replacements(read(seeds), read(paired), read(work / "scores/replacements.json"))


def check_champion(spec, chain):
    """Verify the explicit recommendation against checked jobs. Never rank by iteration."""
    pick = spec["champion"]
    root = ROOT / spec["root"]
    run_name = pick["run"]
    work = root / run_name
    review = spec[pick["review"]]
    require(review.get("promotion") is True and (ROOT / review["report"]).is_file(),
            "champion review")
    require(chain[run_name]["state"] == "COMPLETED", "champion unfinished")
    end = read(work / "endpoint.json")
    it = review.get("iteration", review.get("candidate"))
    require(chain[run_name]["end"] == end["iteration"] == it
            and all(end[k] == review[k] for k in ("policy_sha256", "checkpoint_sha256")),
            "champion identity")
    # Login nodes only inspect manifests and file presence. Rehash weights on compute before use.
    verified = (work / "verified.sha256").read_text().splitlines()
    for filename, sha in (("final-policy.pt", end["policy_sha256"]),
                          ("training/latest.pt", end["checkpoint_sha256"])):
        path = work / filename
        require(path.is_file() and path.stat().st_size > 0 and f"{sha}  {path}" in verified,
                "champion artifact " + filename)
    panels = {}
    for field in ("neutral", "base"):
        name = pick[field]
        row = chain[name]
        require(row["state"] == "COMPLETED" and row["candidate"] == it, "champion panel state")
        result = read(root / name / "results.json")
        require(Path(result["target"]) == work and result["policy"] == end["policy_sha256"]
                and (result["bank"] == spec["holdout_sha256"]) == (field == "neutral"),
                "champion panel identity")
        panels[field] = dict(panel=name, gain=row["gain"], wins=row["wins"])
    return dict(iteration=it, run=run_name, policy_sha256=end["policy_sha256"],
                report=review["report"], panels=panels)


def server():
    reg = read(REGISTRY)
    cfg = reg[reg["active_cycle"]]
    base = ROOT / reg["private_root"]
    folder = base / cfg["root"]
    train = cfg["train"]
    probe = cfg.get("decision_probe")
    traces = dict(cfg.get("additional_traces", {}))
    if "trace_probe" in cfg:
        require("trace" not in traces, "duplicate trace key")
        traces["trace"] = cfg["trace_probe"]
    children = [j["job"] for j in cfg["evaluations"]] + ([probe["job"]] if probe else [])
    children.extend(trace["job"] for trace in traces.values())
    audit = cfg.get("endpoint_audit")
    if audit:
        children.append(audit["job"])
    transfer = cfg.get("transfer")
    if transfer:
        require(audit and transfer["afterok"] == audit["job"], "transfer dependency")
        children.append(transfer["job"])
    dependencies = {job: [train] for job in children}
    if transfer:
        dependencies[transfer["job"]] = [transfer["afterok"]]
    lesson = cfg.get("lesson_evaluation")
    recovered = (lesson or {}).get("recovered_from")
    if lesson:
        require(audit and (recovered or lesson)["afterok"] == audit["job"], "lesson dependency")
        children.append(lesson["job"])
        if not recovered:
            dependencies[lesson["job"]] = [audit["job"]]
    report = cfg.get("panel_audit")
    if report:
        eval_ids = {j["job"] for j in cfg["evaluations"]}
        require(audit and set(report["panels"].values()) == eval_ids and
                set(report["afterok"]) == eval_ids | {audit["job"]}, "panel audit dependency")
        children.append(report["job"])
        dependencies[report["job"]] = report["afterok"]
    held = cfg.get("held_by_user_request", [])
    ids = [train, *children, *held]
    require(len(ids) == len(set(ids)) and all(type(i) is int for i in ids), "job registry")
    query_ids = ids + ([recovered["job"]] if recovered else [])
    lines = run("sacct", "-XnP", "-j", ",".join(map(str, query_ids)),
                "-o", "JobIDRaw,State,ExitCode,ElapsedRaw").splitlines()
    jobs = {}
    for line in lines:
        job, state, code, age = line.split("|")
        jobs[int(job)] = dict(state=state, code=code, seconds=int(age))
    live = {}
    for line in run("squeue", "-h", "-u", os.environ["USER"], "-o", "%i|%T|%r|%E").splitlines():
        job, state, reason, dep = line.split("|")
        live[job] = dict(state=state, reason=reason, dependency=dep)
    errors = []
    result = dict(cycle=reg["active_cycle"], commit=run("git", "rev-parse", "HEAD"),
                  jobs=jobs, live=live, errors=errors, panels={})
    result["outside_cycle"] = sorted(set(live) - set(map(str, ids)))
    for i in ids:
        q = live.get(str(i))
        if i in held:
            if not q or q["reason"] != "JobHeldUser":
                errors.append(f"check held job {i}")
            continue
        if not q and jobs.get(i, {}).get("state") != "COMPLETED":
            errors.append(f"missing or failed job {i}")
        if q and (q["reason"] in ("JobHeldUser", "DependencyNeverSatisfied", "JobHeldAdmin")
                  or any(str(p) in live and f"afterok:{p}(" not in q["dependency"]
                         for p in dependencies.get(i, []))):
            errors.append(f"check queue {i}")
    result["phase"] = "queued"
    try:
        require(digest(folder / "inputs.sha256") == cfg["inputs_manifest_sha256"], "inputs manifest")
        recipe = read(folder / "recipe.json")
        release = read(folder / "release.json")
        require(digest(folder / "recipe.json") == release["training"]["recipe_sha256"]
                and recipe["temperature"] == recipe["natural_ppo"]["temperature"] == cfg["temperature"]
                and recipe["parent_sha256"] == cfg["parent_sha256"] == release["checkpoint_sha256"]
                and release["arena"]["engine"] == recipe["engine"] == cfg.get("engine", reg["engine"]), "recipe")
        if "curriculum" in cfg:
            require(release["training"]["curriculum"] == cfg["curriculum"]
                    and digest(folder / "panel.json") == cfg["curriculum"]["panel"]
                    and digest(folder / "bridge.py") == cfg["curriculum"]["bridge"]
                    and release["arena"]["native_sha256"] == cfg["native_sha256"]
                    == read(folder / "runtime/wheel.json")["native_sha256"], "mixed training inputs")
        if "train_reward" in cfg or recipe.get("reward_mode") == "rank-plus-win":
            require(cfg.get("train_reward") == recipe["train_reward"]
                    and cfg.get("reward_mode") == recipe["reward_mode"]
                    and release["evaluation"]["score_weights"] == [(9 - 2*i)/7 for i in range(1, 9)],
                    "training and evaluation reward contracts")
        weights = anchor_weights(cfg, release, recipe)
        job = jobs.get(train, {})
        if job.get("state") in ("RUNNING", "COMPLETED") or (folder / "continuation.json").exists():
            result["phase"] = "starting"
            files = sorted((folder / "training").glob("iteration-*.json"), key=lambda x: int(x.stem.split("-")[1]))
            if files or job.get("seconds", 0) > 300 or job.get("state") == "COMPLETED":
                c = read(folder / "continuation.json")
                require(c["iteration"] == cfg["parent_iteration"] and c["parent_sha256"] == cfg["parent_sha256"]
                        and int(c["next_game_seed"]) == int(cfg["next_game_seed"]), "continuation")
                require(files, "first iteration missing")
                if "first_rollout_sha256" in cfg:
                    first = read(files[0])
                    require(first["iteration"] == cfg["parent_iteration"] + 1 and
                            first["sampling"]["rollout_sha256"] == cfg["first_rollout_sha256"],
                            "first rollout mismatch")
                    result["first"] = inspect_iteration(first, cfg, weights)
                result["recent"] = [inspect_iteration(read(f), cfg, weights) for f in files[-3:]]
                result["phase"] = "running"
                if job.get("state") == "RUNNING":
                    require(time.time() - files[-1].stat().st_mtime < 600, "iteration stalled")
        if job.get("state") == "COMPLETED":
            end, health = (read(folder / f) for f in ("endpoint.json", "course-health.json"))
            if weights is not None:
                require(end["execution"]["kl_anchor"] == end["config"]["branch"]["kl_anchor"]
                        == release["training"]["kl_anchor"] and end["execution"]["kl_anchor_sha256"]
                        == digest(folder / "kl_anchor.py"), "KL anchor endpoint")
            require(all(end[k] == health[k] for k in ("iteration", "checkpoint_sha256", "policy_sha256"))
                    and end["iteration"] == result["recent"][-1]["iteration"]
                    and health["max_final_kl"] < .03 and health["games"] ==
                    256 * (end["iteration"] - cfg["parent_iteration"]) > 0
                    and int(end["next_game_seed"]) == int(cfg["next_game_seed"]) + health["games"], "endpoint")
            result["phase"] = "evaluating"
            if audit and jobs.get(audit["job"], {}).get("state") == "COMPLETED":
                location = base / audit["root"]
                require(digest(location / "frozen.sha256") == audit["inputs_sha256"], "audit inputs")
                if "receipts_sha256" in audit:
                    require(digest(location / "receipts.sha256") == audit["receipts_sha256"]
                            and f"{digest(location/'checked.json')}  checked.json" in
                            (location / "receipts.sha256").read_text().splitlines(), "audit receipt")
                    for field in ("iteration", "checkpoint_sha256", "policy_sha256"):
                        if field in audit:
                            require(audit[field] == end[field], "registered endpoint " + field)
                checked = read(location / "checked.json")["end"]
                require(all(checked[k] == health[k] for k in (
                    "iteration", "checkpoint_sha256", "policy_sha256", "games", "decisions",
                    "next_game_seed", "max_final_kl", "stops")), "endpoint audit mismatch")
                result["audited_decisions"] = checked["decisions"]
            if lesson and jobs.get(lesson["job"], {}).get("state") == "COMPLETED":
                location = base / lesson["root"]
                if recovered:
                    check_lesson_review(base, lesson, jobs, audit["job"])
                require(digest(location / "frozen.sha256") == lesson["inputs_sha256"], "lesson inputs")
                receipts = (location / "receipts.sha256").read_text().splitlines()
                for name in ("summary.json", "review.log"):
                    require(f"{digest(location / name)}  {name}" in receipts, "lesson receipt")
                version = cfg.get("curriculum", {}).get("version")
                if version in ("lift14", "link14"):
                    require(lesson.get("kind") == version and lesson["reference_sha256"] ==
                            release["policy"]["sha256"], "lesson reference")
                marker = {"lift14": "LIFT_DEV_OK", "link14": "LINK_DEV_OK"}.get(lesson.get("kind"), "KIT_DEV_OK")
                require(marker in (location / "review.log").read_text().splitlines(), "lesson review")
                result["lesson"] = lesson_report(read(location / "summary.json"), lesson, end)
            if transfer and jobs.get(transfer["job"], {}).get("state") == "COMPLETED":
                location = base / transfer["root"]
                require(digest(location / "frozen.sha256") == transfer["inputs_sha256"], "transfer inputs")
                require((digest(location / "summary.json") + "  summary.json") in
                        (location / "receipts.sha256").read_text().splitlines(), "transfer receipt")
                result["transfer"] = transfer_report(read(location / "summary.json"), transfer, end)
            if "verified_endpoint" in cfg:
                require(all(str(health[k]) == str(v) for k, v in cfg["verified_endpoint"].items()),
                        "registered endpoint mismatch")
            result["endpoint"] = {k: health[k] for k in ("iteration", "policy_sha256", "games", "games_per_second",
                                                          "turn_limit_replacements", "combat_cutoff_replacements")}
            for spec in cfg["evaluations"]:
                if jobs.get(spec["job"], {}).get("state") == "COMPLETED":
                    result["panels"][spec["job"]] = panel(base / spec["root"], spec, end,
                                                           release["arena"]["holdout_bank_sha256"],
                                                           cfg.get("evaluation_engine"))
            if report and jobs.get(report["job"], {}).get("state") == "COMPLETED":
                location = base / report["root"]
                require(digest(location / "frozen.sha256") == report["inputs_sha256"], "panel audit inputs")
                receipts = (location / "receipts.sha256").read_text().splitlines()
                for name in ("routes.json", "panels.md", "comps.md", "check.log"):
                    require(f"{digest(location / name)}  {name}" in receipts, "panel audit receipt")
                require("ANALYSIS_PASS" in (location / "check.log").read_text().splitlines(), "panel analysis")
                engine = cfg.get("evaluation_engine", release["arena"]["engine"])
                result["routes"] = route_report(read(location / "routes.json"), end, engine,
                                                report["panels"], result["panels"])
            if probe and jobs.get(probe["job"], {}).get("state") == "COMPLETED":
                test = read(base / probe["receipt"])
                require(test["policy_sha256"] == end["policy_sha256"] and test["iteration"] == end["iteration"]
                        and test["panel_sha256"] == probe["panel_sha256"] and test["n"] == probe["n"], "probe")
                result["probe"] = test
            for key, trace in traces.items():
                if jobs.get(trace["job"], {}).get("state") == "COMPLETED":
                    checked = trace_probe(base, trace, end)
                    if key == "trace":
                        result["trace"] = checked
                    else:
                        result.setdefault("traces", {})[key] = checked
            if all(jobs.get(i, {}).get("state") == "COMPLETED" for i in children):
                result["phase"] = "review"
    except (OSError, ValueError, IndexError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    try:
        if reg.get("direct_v2", {}).get("monitor"):
            chain = check_chain(reg["direct_v2"], live)
            result["direct_v2"] = chain
            result["champion"] = check_champion(reg["direct_v2"], chain)
            states = {row["state"] for row in chain.values()}
            result["direct_v2_phase"] = ("review" if states == {"COMPLETED"}
                                         else "running" if "RUNNING" in states else "scheduled")
            known = {str(row["job"]) for row in chain.values()}
            result["outside_cycle"] = sorted(set(result["outside_cycle"]) - known)
    except (OSError, ValueError, IndexError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        errors.append("direct_v2 " + str(exc))
    if errors:
        result["phase"] = "investigate"
    return result


def desktop():
    check = json.loads(run(sys.executable, "desktop/hsrl_live.py", "--check", timeout=120))
    reg = read(REGISTRY)["windows_research"]
    require(check["policy_sha256"] == reg["policy_sha256"] and check["engine"] == reg["engine"]
            and check["installed"] == reg["client"], "Windows deployment")
    result = {k: check[k] for k in ("model", "engine", "installed", "policy_sha256")}
    result["window"] = bool(check["client_window"])
    matches = sorted((ROOT / "runs/live/client/artifacts/runs").glob("*/match-*/decisions-full.jsonl.gz"))
    for trace in reversed(matches):
        folder = trace.parent
        if not (folder / "exit.json").exists():
            continue
        if read(folder / "session.json").get("checkpoint_sha256") != reg["policy_sha256"]:
            continue
        replay = json.loads(run(sys.executable, "tools/replay_desktop_decisions.py", str(folder), timeout=240))
        require(replay["mode"] == "original-policy-replay" and
                replay["decisions"] == replay["identical_inputs"] == replay["same_actions"] > 0, "replay drift")
        result.update(trace=trace.relative_to(ROOT).as_posix(), decisions=replay["decisions"],
                      rebuilt=replay["rebuilt_public_views"], changed_logits=replay["changed_logits"])
        break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--desktop", action="store_true")
    parser.add_argument("--note")
    args = parser.parse_args()
    if args.server:
        print(json.dumps(server()))
        return
    STATE.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    record = dict(utc=now.isoformat(), commit=run("git", "rev-parse", "HEAD"))
    if args.note:
        record["note"] = args.note
    elif (STATE / "PAUSE").exists():
        record["paused"] = True
    else:
        try:
            remote = json.loads(run("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", os.environ.get("HSRL_NUS_HOST") or (ROOT / "runs/nus-tunnel/host.txt").read_text().strip(),
                                    "cd ~/projects/HSRL && python3 tools/nus/research_cycle.py --server"))
            record["nus"] = remote
            require(record["commit"] == remote["commit"], "git divergence")
            require(not remote["errors"], "review Slurm and receipts")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            record["remote_error"] = str(exc)
        if args.desktop:
            try:
                record["desktop"] = desktop()
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                record["desktop_error"] = str(exc)
    with (STATE / "journal.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return int("remote_error" in record or "desktop_error" in record)


if __name__ == "__main__":
    sys.exit(main())
