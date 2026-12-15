"""Bind only a completed, verified full checkpoint. Executes on the allocated node."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import taverngym as tg
from taverngym._core import WarbandBank

v, n = (Path(os.environ[k]) for k in ("V", "N"))
sys.path.insert(0, str(n))
from bind import check, manifest, read, rel, save, sha, x


def verify(folder, *files):
    subprocess.run(["sha256sum", "--quiet", "-c", *files], cwd=folder, check=True)


def bind_parent_entropy(cfg, previous, endpoint):
    """The load contract describes the saved optimizer run, not the next loss."""
    import math

    value = previous["natural_ppo"]["entropy"]
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid parent entropy")
    for section in ("recipe", "branch"):
        if endpoint["config"][section]["entropy"] != value:
            raise ValueError("Parent entropy disagrees with " + section)
    for section in ("recipe", "branch"):
        cfg["ppo_contract"][section]["entropy"] = value


def bind_segment(parent, d, curve, smoke):
    package = v / "package"
    root = x / "tier"
    base = n / "sAnchor13"
    rt = v / "build/candidate/runtime"
    pool = package / curve
    assert curve in ("base", "bridge", "crest")
    assert not any(
        (d / f).exists()
        for f in ("training", "release.json", "recipe.json", "resume-entry.json", "endpoint.json")
    )
    verify(base, "static.sha256", "inputs.sha256")
    verify(parent, "static.sha256", "inputs.sha256", "continuation.sha256")
    for path in (v / "build", v / "checks", package, v / "trainB", v / "holdoutB"):
        verify(path, "frozen.sha256", "receipts.sha256")
    m, b = check(parent)
    if parent == n / "sKit14":
        assert b["sha256"] == "d29160ac0f2f78455c15383997f4ca38a5fd50186ecdba316c4aec78107e7789"
    else:
        verify(parent, "verified.sha256")
    wheel = read(rt / "wheel.json")
    a = read(pool / "arena.json")
    assert a["engine"] == wheel["engine"] == tg.build_info()["source_hash"] and tg.build_is_current(
        rt / "source"
    )
    assert sha(Path(tg.build_info()["file"])) == a["native_sha256"] == wheel["native_sha256"]
    assert hashlib.sha256(tg.hsrl_config_json().encode()).hexdigest() == a["rules_sha256"]
    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) == (4707, 130, 335)
    assert any(tg.Game(372214, tg.hsrl_config_json()).legal_mask(0))
    assert a["pool_manifest_sha256"] == sha(pool / "pools/manifest.json")
    assert read(pool / "pools/manifest.json")["origin_overlap"] == 0
    for k in ("train", "holdout"):
        path = pool / a[k]
        assert sha(path) == a[k + "_bank_sha256"]
        WarbandBank(str(path))
    for f in base.glob("*.py"):
        shutil.copyfile(f, d / f.name)
        compile(f.read_bytes(), str(f), "exec")
    for key, source in (("project", root), ("runtime", rt)):
        (d / key).symlink_to(source, target_is_directory=True)
    r = read(base / "release.json")
    assert r["training"]["lobby_course"]["size"] == r["evaluation"]["course_size"] == 10
    assert r["training"]["train_pool_fraction"] == 1 and a["replay_seats"] == 7
    loader = root / r["policy"]["loader_dir"] / "train.py"
    assert "def same_state(" in loader.read_text()
    r.update(m, arena=a, artifacts=rel(pool), purpose="Direct v2 " + curve + " " + d.name)
    r["policy"].update(b)
    plan = read(base / "train-arena.json")
    plan["seven"]["bank"] = str(pool / a["train"])
    save(d / "train-arena.json", plan)
    cfg = read(base / "recipe.json")
    old = read(parent / "endpoint.json")["config"]["branch"]["arena_plan"]["seven"]
    if parent != n / "sKit14":
        assert old["bank_sha256"] == a["train_bank_sha256"]
    cfg.update(
        parent_iteration=m["iteration"],
        next_game_seed=m["next_game_seed"],
        parent_sha256=m["checkpoint_sha256"],
        engine=a["engine"],
        wheel_sha256=a["wheel_sha256"],
        previous_train_bank_sha256=old["bank_sha256"],
        train_bank_sha256=a["train_bank_sha256"],
    )
    assert cfg["slurm_window_seconds"] == 10800 and cfg["reward_mode"] == "linear-rank"
    if parent != n / "sKit14":
        bind_parent_entropy(cfg, read(parent / "recipe.json"), read(parent / "endpoint.json"))
    if smoke:
        cfg["slurm_window_seconds"] = 900
    save(d / "recipe.json", cfg)
    # The frozen PPO loader accepts integers for selection, but expects
    # records for protected seeds. Keep the original manifest immutable.
    seeds_raw = read(package / "protected.json")
    assert all(type(seed) is int for seed in seeds_raw)
    protect = d / "protected.json"
    save(protect, [{"seed": seed} for seed in seeds_raw])
    r["training"].update(
        package=rel(d),
        recipe_sha256=sha(d / "recipe.json"),
        arena_plan_sha256=sha(d / "train-arena.json"),
        protected_seed_manifest={"path": rel(protect), "sha256": sha(protect)},
        kl_anchor={
            "policy": b["path"],
            "policy_sha256": b["sha256"],
            "coef": 0.02,
            "temperature": 3,
        },
    )
    seeds = package / "selection.json"
    r["evaluation"].update(
        seeds=str(seeds),
        seed_manifest=str(seeds),
        seeds_sha256=sha(seeds),
        seed_manifest_sha256=sha(seeds),
    )
    save(d / "release.json", r)
    audits = root / "artifacts/audits"
    extra = [
        audits / "37.2-firestone-night-20261203/ppo_train.frozen.py",
        audits / "37.2-firestone-v5-20261203/ppo_firestone_night.py",
        loader,
        rt / "package/taverngym/entity_policy.py",
        rt / "package/taverngym/_core.abi3.so",
        pool / a["train"],
        pool / a["holdout"],
        Path(wheel["wheel"]),
        protect,
        seeds,
    ]
    manifest(
        d / "static.sha256",
        sorted(d.glob("*.py"))
        + [
            d / "run.sh",
            d / "train-arena.json",
            rt / "wheel.json",
            rt / "run.sh",
            pool / "pools/manifest.json",
        ]
        + extra,
    )
    manifest(
        d / "inputs.sha256",
        [
            d / "release.json",
            d / "recipe.json",
            d / "static.sha256",
            parent / "training/latest.pt",
            parent / "final-policy.pt",
            parent / "endpoint.json",
            parent / "course-health.json",
        ],
    )
    verify(d, "static.sha256", "inputs.sha256")
    print(
        "BIND_OK", d.name, m["iteration"], m["next_game_seed"], sha(d / "inputs.sha256"), flush=True
    )


if __name__ == "__main__":
    d = Path(os.environ["SLURM_SUBMIT_DIR"])
    bind_segment(
        Path((d / "parent").read_text().strip()),
        d,
        (d / "curve").read_text().strip(),
        (d / "mode").read_text().strip() == "smoke",
    )
