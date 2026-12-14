"""Load a Windows inference bundle tied to the NUS release contract."""

from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from live_session import B24, CLIENT_BUILD, ROOT, SUPPORTED_BUILDS


OFFICIAL = ROOT / "runs/deployment/37.2-official"
MAIN_POLICIES = ("main-model-only", "research-mean-only")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def mean_policy_state(state, spec):
    """Parameter averages carry a source manifest instead of a training iteration."""
    expected = dict(name=spec["mean_name"], sources=spec["sources_sha256"],
                    source=spec["training_engine"], policy_only=True)
    if (set(state) != {"model", "meta"} or state["meta"] != expected
            or state["meta"].get("policy_only") is not True or spec.get("iteration") is not None):
        raise ValueError("平均策略的来源清单或推理标记与登记不一致")
    return state["model"]


def verified_policy_module(root, filename, expected, module_name):
    if Path(filename).name != filename or not filename.endswith(".py"):
        raise ValueError("策略头加载器须位于本机发布目录内")
    path = (root / filename).resolve()
    if path.parent != root.resolve() or digest(path) != expected:
        raise ValueError("策略头加载器指纹不一致")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class OfficialDeployment:
    root: Path
    windows: dict
    release: dict
    local_models: dict | None = None

    @classmethod
    def open(cls, root=None, *, include_local_models=True):
        root = OFFICIAL if root is None else root
        active = root / "active.json"
        if active.is_file():
            pointer = read(active)
            folder = (root / pointer["directory"]).resolve()
            if (folder.parent != root.resolve() or folder == root.resolve()
                    or digest(folder / "windows.json") != pointer["windows_sha256"]):
                raise ValueError("当前发布目录与本机安装回执不一致")
            root = folder
        windows = read(root / "windows.json")
        filename = windows.get("qualification_file", "qualification.json")
        if Path(filename).name != filename or filename in ("", ".", ".."):
            raise ValueError("模型合同须位于本机发布目录内")
        qualification = root / filename
        if (windows["client_build"] not in SUPPORTED_BUILDS or digest(qualification) != windows["qualification_sha256"]):
            raise ValueError("Windows 发布回执和服务器模型合同不一致")
        release = read(qualification)
        if release["engine"] != windows["engine"]:
            raise ValueError("Windows 发布回执的原生指纹与服务器不一致")
        local_path = root / "desktop-roster.json"
        local_models = read(local_path) if include_local_models and local_path.is_file() else None
        if local_models is not None:
            roster = local_models["roster"]
            if (local_models.get("schema") != 1 or local_models.get("engine") != release["engine"]
                    or local_models.get("qualification_sha256") != windows["qualification_sha256"]
                    or local_models.get("default") not in roster or not roster
                    or any(Path(name).name != name or spec.get("engine") != release["engine"]
                           or not (root / f"{name}.pt").is_file() for name, spec in roster.items())):
                raise ValueError("桌面候选模型清单与当前发布包不一致")
        return cls(root, windows, release, local_models)

    def models(self):
        roster = self.local_models["roster"] if self.local_models else self.release["roster"]
        return tuple(label for label in roster if (self.root / f"{label}.pt").is_file())

    def model_spec(self, name):
        if self.local_models and name in self.local_models["roster"]:
            return self.local_models["roster"][name]
        return self.release["roster"].get(name)

    def default_model(self):
        if self.local_models:
            return self.local_models["default"]
        pointer = self.root / "deployment.json"
        if not pointer.is_file():
            return None
        decision = read(pointer)
        label = decision["model"]
        payload = (self.root / "confirmation-summary.json").read_bytes()
        summary = json.loads(payload)
        if (label not in self.models() or decision.get("client_build") != self.windows.get("client_build", CLIENT_BUILD)
                or decision.get("source_commit") != self.release["source_commit"]
                or decision.get("qualification_sha256") != self.windows["qualification_sha256"]
                or decision["engine"] != self.release["engine"]
                or decision["checkpoint_sha256"] != self.release["roster"][label]["sha256"]
                or decision["catalog_sha256"] != self.windows["catalog_sha256"]
                or hashlib.sha256(payload).hexdigest() != decision["confirmation_sha256"]
                or summary["deployment"] != label or summary["cohort"] != "confirmation"
                or summary["engine"] != self.release["engine"] or summary["wheel_sha256"] != self.release["wheel_sha256"]
                or summary["manifest_sha256"] != self.release["cohorts"]["confirmation"]["manifest_sha256"]):
            raise ValueError("默认模型与服务器晋级权重不一致")
        return label


class ReleasePolicy(B24):
    def __init__(self, name, deployment):
        import numpy as np
        import torch

        directory = deployment.windows.get("package", "python")
        if Path(directory).name != directory or directory in ("", ".", ".."):
            raise ValueError("原生引擎须位于本机发布目录内")
        package = deployment.root / directory
        for filename, expected in deployment.windows.get("python_sha256", {}).items():
            path = (package / filename).resolve()
            if not path.is_relative_to(package.resolve()) or digest(path) != expected:
                raise ValueError("Windows 推理包文件与正式发布回执不一致")
        if str(package) not in sys.path:
            sys.path.insert(0, str(package))
        import taverngym as engine
        from taverngym.entity_policy import EntityPolicy

        contract = deployment.release
        native = engine.build_info()
        binary = Path(native["file"]).resolve()
        if (native["source_hash"] != contract["engine"] or not binary.is_relative_to(package.resolve())
                or digest(binary) != deployment.windows["binary_sha256"]):
            raise ValueError("Windows 原生引擎与正式发布回执不一致")
        ordered_ids = "\n".join(engine.card_info(i)[0] for i in range(1, engine.N_CARDS))
        if (engine.server_rules_version() != contract["rules"] or dict(engine.layout()) != contract["layout"]
                or hashlib.sha256(engine.hsrl_config_json().encode()).hexdigest() != contract["rules_sha256"]
                or hashlib.sha256(ordered_ids.encode()).hexdigest() != contract["ordered_card_ids_sha256"]):
            raise ValueError("Windows 规则、动作布局或卡牌顺序与服务器不一致")
        spec = deployment.model_spec(name)
        if spec is None or not (deployment.root / f"{name}.pt").is_file():
            raise ValueError(f"{name} 尚未同步到本机")
        checkpoint = deployment.root / f"{name}.pt"
        if digest(checkpoint) != spec["sha256"]:
            raise ValueError(f"{name} 权重指纹不一致")
        torch.set_num_threads(4)
        model = EntityPolicy(**spec["model"]).eval()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        schema = spec.get("policy_schema")
        if schema == "research-mean-only":
            state = mean_policy_state(state, spec)
        elif schema:
            policy = state["policy"]
            if (policy["schema"] != schema or state["iteration"] != spec["iteration"]
                    or state["meta"]["source"] != spec["training_engine"]):
                raise ValueError(f"{name} 权重与训练登记不一致")
            if schema in ("main-model-only", "main-with-shield-order"):
                if policy != spec.get("policy_lineage"):
                    raise ValueError(f"{name} 模型来源与登记不一致")
            elif policy["source_sha256"] != spec["snapshot_sha256"]:
                raise ValueError(f"{name} 训练断点与策略头合同不一致")
            state = state["model"]
        for key in ("static_cards", "rule_cards"):
            if not torch.equal(state[key], getattr(model, key)):
                raise ValueError(f"{name} 的静态特征与正式引擎不一致")
        model.load_state_dict(state, strict=True)
        self.shield_order = None
        if schema == "main-with-shield-order":
            module = verified_policy_module(deployment.root, spec["order_module"], policy["module_sha256"],
                                            "hsrl_desktop_shield_order")
            weights = np.asarray(policy["order_weights"], dtype=np.float64)
            if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError(f"{name} 圣盾顺序参数不符合推理合同")
            spell = next(c["cid"] + 1 for c in json.loads(engine.catalog_json()) if c["id"] == "BG33_817")
            self.shield_order = (module, weights, spell)
        elif schema and schema not in MAIN_POLICIES:
            module = verified_policy_module(deployment.root, spec["economy_module"], spec["economy_module_sha256"],
                                            "hsrl_desktop_economy")
            model = module.UnifiedPolicy(model, module.load_head(model, policy)).eval()
        self.name = name
        self.policy_schema = spec.get("policy_schema")
        precision = spec.get("inference_precision")
        if precision not in (None, "cpu-bf16", "cpu-fp32"):
            raise ValueError(f"{name} 的推理精度登记无效")
        legacy_bf16 = precision is None and spec.get("training_engine") == "94e161e04efe2e96"
        self.panel_bf16 = schema in MAIN_POLICIES and (precision == "cpu-bf16" or legacy_bf16)
        self.model = model
        self.engine = engine
        self.torch = torch
        self.np = np

    def scores(self, features, cards, mask, *, cpu_bf16=False):
        scores = super().scores(features, cards, mask, cpu_bf16=cpu_bf16)
        if self.shield_order is None:
            return scores
        module, weights, spell = self.shield_order
        hand_cards = self.model.groups["hand"][1]
        if spell not in cards[hand_cards]:
            return scores
        groups = [self.model.groups[g] for g in ("hand", "board", "shop")]
        descriptors, cast = module.action_features(features[None], cards[None], mask[None],
                                                    self.model.layout, *groups, spell)
        selected = int(module.greedy(scores.numpy()[None], descriptors, cast, weights)[0])
        if selected == int(scores.argmax()):
            return scores
        adjusted = scores + self.torch.as_tensor(descriptors[0] @ weights, dtype=scores.dtype)
        # A float32 conversion can round two distinct readout scores to the same value.
        if int(adjusted.argmax()) != selected:
            adjusted[selected] = self.torch.nextafter(adjusted.max(), adjusted.new_tensor(self.torch.inf))
        return adjusted
