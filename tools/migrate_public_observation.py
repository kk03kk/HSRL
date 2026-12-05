"""Transfer a qualified 258741 policy and its AdamW state to the public-counter inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import taverngym as tg
from taverngym.entity_policy import EntityPolicy
from taverngym.ppo_train import MODEL

from release_policy import digest, engine_contract, read, write


# Original column coordinates in the expanded projection. All added columns
# start with zero weight and zero Adam moments.
COLUMNS = {
    "global_projection.weight": [*range(56), *range(61, 78)],
    "minion_projection.weight": list(range(34)),
    "item_projection.weight": [*range(43), 45, 46],
    "opponent_projection.weight": list(range(9)),
}


def expand(name, tensor, shape):
    if shape == tensor.shape:
        return tensor
    columns = COLUMNS[name]
    if len(shape) != 2 or tuple(tensor.shape) != (shape[0], len(columns)):
        raise ValueError(f"Unknown old shape for {name}: {tensor.shape}")
    result = tensor.new_zeros(shape)
    result[:, columns] = tensor
    return result


def old_inputs(new):
    blocks = [(1, 61, list(range(56))), (1, 15, list(range(15))),
              (7, 36, COLUMNS["minion_projection.weight"]),
              (40, 49, COLUMNS["item_projection.weight"]),
              (7, 11, COLUMNS["opponent_projection.weight"]),
              (49, 36, COLUMNS["minion_projection.weight"]), (1, 2, [0, 1])]
    parts, start = [], 0
    for n, stride, idx in blocks:
        end = start + n * stride
        parts.append(new[start:end].reshape(n, stride)[:,idx].reshape(-1))
        start = end
    assert start == len(new) == 4131
    return np.concatenate(parts)


@torch.inference_mode()
def parity(old, new, samples):
    errors = []
    for raw, cards, mask in samples:
        def forward(model, vector):
            args = [torch.from_numpy(a[None].copy()) for a in (vector, cards, mask)]
            return model(*args)
        a, b = forward(old, old_inputs(raw)), forward(new, raw)
        for left, right in zip(a, b, strict=True):
            valid = torch.isfinite(left)
            assert torch.equal(valid, torch.isfinite(right))
            torch.testing.assert_close(left[valid], right[valid], rtol=2e-5, atol=2e-5)
            errors.append((left[valid]-right[valid]).abs().max().item())
        assert a.logits.argmax().item() == b.logits.argmax().item()
    return max(errors)


def probes():
    game = tg.Game(372209, tg.hsrl_config_json())
    inputs = []
    for _ in range(1000):
        for seat in range(8):
            if game.needs_action(seat):
                if seat == 0 and len(inputs) < 32:
                    floats, cards = game.observe(seat)
                    inputs.append((np.frombuffer(floats, "<f4"), np.frombuffer(cards, "<i4"),
                                   np.frombuffer(game.legal_mask(seat), "u1").astype(bool)))
                game.step(seat, game.bot_action(seat))
        if len(inputs) == 32:
            return inputs
    raise ValueError("Unable to produce opening and recruit probes")


def transfer_optimizer(checkpoint, new):
    opt = checkpoint["optimizer"]
    names = list(new.named_parameters())
    ids = [index for group in opt["param_groups"] for index in group["params"]]
    assert len(set(ids)) == len(ids) == len(names) and set(ids) == set(opt["state"])
    for index, (name, param) in zip(ids, names, strict=True):
        moment = opt["state"][index]
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in moment:
                assert moment[key].shape == checkpoint["model"][name].shape
                moment[key] = expand(name, moment[key], param.shape)


def prepare(release, out):
    source = read(release/"qualification.json")
    assert source["observations"][:3] == [3840, 130, 335]
    current = engine_contract()
    assert current["observations"][:3] == [4131, 130, 335]
    for key in ("rules_sha256", "ordered_card_ids_sha256"):
        assert source[key] == current[key]
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    new = EntityPolicy(**MODEL).eval()
    with patch("taverngym.entity_policy.layout", return_value=source["layout"]):
        old = EntityPolicy(**MODEL).eval()
    samples = probes()
    admission = read(release/"ppo-inputs/admission.json")
    endpoint = read(release/"endpoint.json")
    roster = source["roster"]
    lineage = {"BC": (release/"ppo-inputs/BC.pt", admission["sha256"]),
               "B24": (Path(roster["B24"]["from"]["path"]), roster["B24"]["from"]["sha256"]),
               "B312-R2": (release/endpoint["checkpoint"], endpoint["checkpoint_sha256"])}
    report = {"contract": current, "old_engine": source["engine"], "models": {}, "probe_count":len(samples)}
    for label, (path, checksum) in lineage.items():
        assert digest(path) == checksum
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint["model"]
        if label == "B24":
            release_model = release/"models/B24.pt"
            assert digest(release_model) == roster[label]["sha256"]
            deployed = torch.load(release_model, map_location="cpu", weights_only=True)
            assert all(torch.equal(state[k], deployed[k]) for k in dict(new.named_parameters()))
            state = deployed
        old.load_state_dict(state, strict=True)
        for key in ("static_cards", "rule_cards"):
            assert torch.equal(new.state_dict()[key], state[key])
        expanded = {key: expand(key, state[key], value.shape) for key,value in new.state_dict().items()}
        new.load_state_dict(expanded, strict=True)
        error = parity(old, new, samples)
        if label != "BC":
            transfer_optimizer(checkpoint, new)
            checkpoint["meta"]["initial_sha256"] = report["models"]["BC"]["sha256"]
        checkpoint["model"] = expanded
        checkpoint["meta"]["source"] = current["engine"]
        target = out / (label + ".pt")
        temp = target.with_suffix(".partial")
        torch.save(checkpoint, temp)
        temp.replace(target)
        report["models"][label] = dict(source_sha256=checksum, sha256=digest(target), maximum_difference=error,
             learned_tensors=len(list(new.parameters())), optimizer_preserved=label!="BC")
        if label == "BC":
            write(out/"admission.json", {**admission, "native_source":current["engine"], "sha256":digest(target),
                                        "migration_from":checksum})
    write(out/"migration.json", report)
    print(json.dumps(report["models"]), flush=True)


def carry_forward(previous, out):
    """Retain the first four PPO iterations across a mechanics-only native correction."""
    prior = read(previous / "parents/migration.json")
    old, current = prior["contract"], engine_contract()
    assert old["engine"] != current["engine"]
    assert all(current[k] == old[k] for k in current.keys() - {"engine","rules_sha256"})
    if old["rules_sha256"] != current["rules_sha256"]:
        config = tg.hsrl_config_json()
        cards = json.loads(config)["excluded_cards"]
        assert set(cards) == {"BG36_MagicItem_412", "BG36_MagicItem_412t2", "BG34_HeroPowerSpell_017", "PRE15_136304"}
        historical = config.replace('"excluded_cards":' + json.dumps(cards,separators=(",",":")), '"excluded_cards":[]')
        assert hashlib.sha256(historical.encode()).hexdigest() == old["rules_sha256"]
    out.mkdir(exist_ok=True)
    new = EntityPolicy(**MODEL).eval()
    report = dict(contract=current, old_engine=old["engine"], models={}, inherited_public_iterations=4,
                  qualification_iteration=1, prior_migration_sha256=digest(previous / "parents/migration.json"))
    for label in ("BC", "reference", "B24", "B312-R2"):
        if label in ("BC", "reference"):
            parent = label if label == "BC" else "B24"
            src = previous / "parents" / (parent + ".pt")
            assert digest(src) == prior["models"][parent]["sha256"]
        else:
            src = previous / "training" / label / "snapshot-004.pt"
        state = torch.load(src, map_location="cpu", weights_only=False)
        assert state["meta"]["source"] == old["engine"]
        if label in ("B24", "B312-R2"):
            assert state["iteration"] == 4 and state["optimizer"]["state"]
            assert state["meta"] == read(src.parent / "summary.json")["config"]
            assert len(state["rollout_history"]) == 4
            assert state["meta"]["branch"]["parent_sha256"] == prior["models"][label]["sha256"]
        for key in ("static_cards", "rule_cards"):
            native, before = getattr(new, key), state["model"][key]
            if not torch.equal(native, before):
                assert key == "static_cards" and native.shape == before.shape
                changed = torch.nonzero((native != before).any(dim=1)).flatten().tolist()
                permitted = {"BG34_320","BG34_171","BG34_682","BG34_HeroPowerSpell_017","PRE15_136304"}
                assert all(tg.card_info(i)[0] in permitted for i in changed)
                state["model"][key] = native.clone()
        new.load_state_dict(state["model"], strict=True)
        state["meta"]["source"] = current["engine"]
        if label != "BC":
            state["meta"]["initial_sha256"] = report["models"]["BC"]["sha256"]
        path = out / (label + ".pt")
        temp = path.with_suffix(".partial")
        torch.save(state, temp)
        temp.replace(path)
        report["models"][label] = dict(source_sha256=digest(src), sha256=digest(path),
                                      learned_tensors=len(list(new.parameters())), optimizer_preserved=label!="BC")
    admission = read(previous / "parents/admission.json")
    write(out / "admission.json", dict(admission, native_source=current["engine"],
                                       sha256=report["models"]["BC"]["sha256"], migration_from=admission["sha256"]))
    write(out / "migration.json", report)


def carry_new_banks(previous, out):
    """Retain every fitted parameter and Adam moment when the opponent bank changes."""
    prior = read(previous / "parents/migration.json")
    current = engine_contract()
    assert current == prior["contract"]
    completed = prior["qualification_iteration"]
    out.mkdir(exist_ok=True)
    report = dict(contract=current, old_engine=current["engine"], models={},
                  inherited_public_iterations=prior["inherited_public_iterations"]+completed,
                  qualification_iteration=1, prior_migration_sha256=digest(previous/"parents/migration.json"),
                  prior_bank_sha256=digest(previous/"banks.sha256"))
    for label in ("BC", "reference", "B24", "B312-R2"):
        if label in ("BC", "reference"):
            source = previous / "parents" / (label+".pt")
            assert digest(source) == prior["models"][label]["sha256"]
        else:
            directory = previous / "training" / label
            source = directory / f"snapshot-{completed:03}.pt"
            trained = torch.load(source, map_location="cpu", weights_only=False)
            assert trained["iteration"] == completed and len(trained["rollout_history"]) == completed
            assert trained["optimizer"]["state"] and trained["meta"] == read(directory/"summary.json")["config"]
            assert trained["meta"]["branch"]["parent_sha256"] == prior["models"][label]["sha256"]
            assert trained["meta"]["source"] == current["engine"] and trained["meta"]["initial_sha256"] == prior["models"]["BC"]["sha256"]
        target = out / (label+".pt")
        if not target.exists():
            target.hardlink_to(source)
        checksum = digest(source)
        assert digest(target) == checksum
        report["models"][label] = dict(sha256=checksum,source_sha256=checksum,optimizer_preserved=label!="BC",
                                      learned_tensors=prior["models"][label]["learned_tensors"])
    write(out/"admission.json",read(previous/"parents/admission.json"))
    write(out/"migration.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--carry-forward", action="store_true")
    parser.add_argument("--carry-new-banks", action="store_true")
    args = parser.parse_args()
    (carry_new_banks if args.carry_new_banks else carry_forward if args.carry_forward else prepare)(args.release.resolve(), args.out.resolve())
