"""Qualify legacy entity-policy weights on the installed release engine."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import taverngym as tg
from taverngym.entity_policy import EntityPolicy


STATIC = ("static_cards", "rule_cards")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def engine_contract():
    ordered_ids = "\n".join(tg.card_info(i)[0] for i in range(1, tg.N_CARDS))
    return {
        "engine": tg.build_info()["source_hash"], "rules": tg.server_rules_version(),
        "rules_sha256": hashlib.sha256(tg.hsrl_config_json().encode()).hexdigest(),
        "layout": dict(tg.layout()), "observations": [tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS, tg.N_CARDS],
        "ordered_card_ids_sha256": hashlib.sha256(ordered_ids.encode()).hexdigest(),
    }


def migrate(spec):
    assert digest(spec["path"]) == spec["sha256"], spec["path"]
    saved = torch.load(spec["path"], map_location="cpu", weights_only=False)
    meta = saved["meta"]
    assert meta["source"] == spec["native"]
    model = EntityPolicy(**meta["model"]).eval()
    native = model.state_dict()
    original = saved["model"]
    assert native.keys() == original.keys()
    assert all(native[key].shape == value.shape and native[key].dtype == value.dtype for key, value in original.items())
    changes = {
        key: {tg.card_info(index)[0]: torch.nonzero(native[key][index] != original[key][index]).flatten().tolist()
              for index in torch.nonzero((native[key] != original[key]).any(dim=1)).flatten().tolist()}
        for key in STATIC
    }
    allowed = {"BGFYM_002t", "BGFYM_002t_G"}
    for card in ("BG34_Giant_209", "BG34_Giant_362", "BG34_Giant_608", "BG34_Giant_618"):
        allowed.update((card, card + "_G"))
    assert all(change.keys() <= allowed for change in changes.values()), changes
    model.load_state_dict({**original, **{key: native[key] for key in STATIC}}, strict=True)
    assert all(torch.equal(model.state_dict()[key], original[key]) for key in original.keys() - STATIC)
    return model, meta["model"], changes


def opening_probe(model, seed):
    game = tg.Game(seed, tg.hsrl_config_json())
    numeric, cards = game.observe(0)
    mask = np.frombuffer(game.legal_mask(0), dtype="u1").astype(bool)
    arrays = [np.frombuffer(numeric, dtype="<f4").copy(), np.frombuffer(cards, dtype="<i4").copy(), mask]
    with torch.inference_mode():
        logits = model(*(torch.from_numpy(value[None]) for value in arrays)).logits[0].numpy()
    assert np.isfinite(logits[mask]).all()
    return int(np.where(mask, logits, -np.inf).argmax())


def prepare(root, inputs, bootstrap):
    from manifest import focus_assignment

    contract = engine_contract()
    historical = read(inputs / "preflight.json")
    smoke = read(bootstrap / "smoke.json")
    source_commit = next(line.split("=", 1)[1] for line in (bootstrap / "build.txt").read_text().splitlines() if line.startswith("commit="))
    assert source_commit == (root / "source-commit.txt").read_text().strip()
    assert contract["engine"] == smoke["build"]["source_hash"] and contract["rules"] == historical["rules"]
    assert len(smoke["games"]) == 16
    assert contract["observations"] == historical["dimensions"]
    assert contract["ordered_card_ids_sha256"] == "4ee540c7b2f7379ead7b47d588522ab44d4af40e7c0af84d327253680dd1f8a4"
    expected, wheel = (bootstrap / "wheels.sha256").read_text().split()
    assert digest(bootstrap / wheel) == expected
    assert Path(tg.__file__).resolve().is_relative_to(bootstrap.resolve())
    cohorts = {}
    used_seeds = set()
    for cohort in ("selection", "confirmation"):
        manifest = inputs / cohort / "manifest.json"
        assert digest(manifest) == historical["cohorts"][cohort]["manifest_sha256"]
        plan = read(manifest)
        count = 2 if cohort == "selection" else 4
        for panel in ("mirror", "warband"):
            seen = Counter()
            specs = []
            for spec in plan[panel]:
                seen[spec["lobby"]] += 1
                if seen[spec["lobby"]] <= count:
                    specs.append(spec)
            assert len(seen) == 252 and set(seen.values()) == {4}
            if panel == "mirror" and count == 2:
                specs = focus_assignment([(spec["seed"], spec["lobby"], None) for spec in specs])
                assert set(Counter(spec["seat"] for spec in specs).values()) == {63}
            seeds = {row["seed"] for row in specs}
            assert len(specs) == len(seeds) == count * 252 and not seeds & used_seeds
            used_seeds.update(seeds)
            for spec in specs:
                game = tg.Game(spec["seed"], tg.hsrl_config_json())
                state = json.loads(game.state_json())
                assert state["lobby_races"] == spec["lobby"] and state["players"][spec["seat"]]["pending"]
            plan[panel] = specs
        out = root / cohort
        out.mkdir(exist_ok=True)
        target = out / "manifest.json"
        write(target, plan)
        cohorts[cohort] = {"manifest_sha256": digest(target), "source_manifest_sha256": digest(manifest),
                           "games_per_panel": count * 252}
    roster = {}
    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    for label, spec in historical["roster"].items():
        model, model_args, changes = migrate(spec)
        output = model_dir / (label + ".pt")
        pending = output.with_suffix(".tmp")
        torch.save(model.state_dict(), pending)
        output_digest = digest(pending)
        pending.replace(output)
        roster[label] = {"model": model_args, "from": spec, "sha256": output_digest, "changes": changes,
                         "opening_actions": [opening_probe(model, seed) for seed in range(372, 380)]}
        print(label, output_digest, changes, flush=True)
    write(root / "qualification.json", {**contract, "source_commit": source_commit, "wheel_sha256": expected, "roster": roster,
                                        "historical_preflight_sha256": digest(inputs / "preflight.json"),
                                        "cohorts": cohorts})


def load_model(root, receipt, label, device):
    contract = engine_contract()
    assert all(receipt[key] == value for key, value in contract.items())
    spec = receipt["roster"][label]
    model = EntityPolicy(**spec["model"])
    path = root / "models" / (label + ".pt")
    assert digest(path) == spec["sha256"]
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert all(torch.equal(state[key], getattr(model, key)) for key in STATIC)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def score(root, inputs, cohort, label, panel):
    from score import mirror

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    receipt = read(root / "qualification.json")
    model = load_model(root, receipt, label, device)
    champion = model if label == "2713" else load_model(root, receipt, "2713", device)
    manifest = root / cohort / "manifest.json"
    assert digest(manifest) == receipt["cohorts"][cohort]["manifest_sha256"]
    specs = read(manifest)[panel]
    assert panel == "mirror"
    out = root / cohort / panel
    out.mkdir(parents=True, exist_ok=True)
    identity = {"cohort": cohort, "field": panel, "label": label, "engine": receipt["engine"],
                "qualification_sha256": digest(root / "qualification.json"), "manifest_sha256": digest(manifest),
                "checkpoint_sha256": receipt["roster"][label]["sha256"],
                "opponent_sha256": receipt["roster"]["2713"]["sha256"],
                "device": torch.cuda.get_device_name(device), "torch": torch.__version__}
    results = []
    for start in range(0, len(specs), 252):
        batch = specs[start:start + 252]
        partial = out / f"{label}-{start:04d}.json"
        if partial.exists():
            existing = read(partial)
            assert all(existing[key] == value for key, value in identity.items())
            rows = existing["rows"]
        else:
            rows = mirror(batch, champion, model, device)
            write(partial, {**identity, "rows": rows})
        for spec, row in zip(batch, rows, strict=True):
            assert all(row[key] == value for key, value in spec.items()) and row["initial_choice"]
            assert sorted(row["ranks"]) == list(range(1, 9)) and row["ranks"][spec["seat"]] == row["rank"]
        results.extend(rows)
        print(cohort, panel, label, len(results), flush=True)
    write(out / (label + ".json"), {**identity, "rows": results})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("prepare")
    evaluate = commands.add_parser("score")
    for command in (preflight, evaluate):
        command.add_argument("root", type=Path)
        command.add_argument("inputs", type=Path)
    preflight.add_argument("bootstrap", type=Path)
    evaluate.add_argument("cohort", choices=("selection", "confirmation"))
    evaluate.add_argument("label")
    evaluate.add_argument("panel", choices=("mirror",))
    args = vars(cli.parse_args())
    entry = {"prepare": prepare, "score": score}[args.pop("command")]
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    entry(**args)


if __name__ == "__main__":
    main()
