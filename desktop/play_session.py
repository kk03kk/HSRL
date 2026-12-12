"""Local play session driven by the project's own native engine."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import secrets
from pathlib import Path
from tempfile import NamedTemporaryFile

RULES = "37.2-hsrl"
ROOT = Path(__file__).resolve().parent
OPPONENTS = {"scripted": "原版脚本", "warped": "Warped Empire"}


def load_engine():
    from release_deployment import OFFICIAL, OfficialDeployment, digest

    if (OFFICIAL / "active.json").is_file() or (OFFICIAL / "windows.json").is_file():
        deployment = OfficialDeployment.open()
        package = (deployment.root / deployment.windows["package"]).resolve()
        if package.parent != deployment.root.resolve():
            raise ValueError("正式引擎目录无效")
        binary = package / "taverngym" / "_core.pyd"
        if digest(binary) != deployment.windows["binary_sha256"]:
            raise ValueError("练习场原生引擎指纹不一致")
        loader = importlib.machinery.ExtensionFileLoader("_core", str(binary))
        spec = importlib.util.spec_from_file_location("_core", binary, loader=loader)
        engine = importlib.util.module_from_spec(spec)
        loader.exec_module(engine)
        if engine.build_info()[0] != deployment.release["engine"] or not engine.server_rules_version().startswith("37.2"):
            raise ValueError("练习场引擎与正式模型合同不一致")
        return engine
    candidates = (
        ROOT / "_core.pyd",
        ROOT.parent / "target" / "release" / "_core.dll",
        ROOT.parent / "target" / "debug" / "_core.dll",
    )
    errors = []
    for path in candidates:
        if not path.is_file():
            continue
        try:
            loader = importlib.machinery.ExtensionFileLoader("_core", str(path))
            spec = importlib.util.spec_from_file_location("_core", path, loader=loader)
            engine = importlib.util.module_from_spec(spec)
            loader.exec_module(engine)
            if engine.server_rules_version() == RULES and hasattr(
                engine.Game, "season15_bot_action"
            ):
                return engine
            errors.append(f"{path}: {engine.server_rules_version()}")
        except (ImportError, OSError) as exc:
            errors.append(str(exc))
    detail = "\n".join(errors)
    raise RuntimeError(
        "找不到可用的 HSRL 37.2 原生引擎。\n\n"
        "请从项目目录构建\n"
        "cargo build --release --locked -p taverngym-py --features season15"
        + (f"\n\n{detail}" if detail else "")
    )


def card_name(card, fallback="—"):
    return (card.get("name_zh") or card.get("name") or fallback) if card else fallback


def card_text(card):
    return card.get("text_zh") or card.get("text") or ""


def atomic_text(path, text):
    temp = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temp = Path(stream.name)
            stream.write(text)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class Session:
    def __init__(self, engine, opponents="scripted", training=False, seed=None):
        if opponents not in OPPONENTS:
            raise ValueError("未知的对手类型。")
        self.engine = engine
        self.opponents = opponents
        cfg = json.loads(engine.hsrl_config_json())
        cfg["record_log"] = True
        if not training:
            # Keep the research budget and enable the engine's interactive actions.
            cfg["hsrl_actions"] = False
            cfg["turn_action_caps"] = cfg.get("turn_action_caps") or [100]
        self.game = engine.Game(secrets.randbits(64) if seed is None else seed, json.dumps(cfg))
        self.update()

    def update(self):
        self.view = json.loads(self.game.view(0))
        self.me = self.view["me"]
        self.mask = self.view["mask"]
        self.actions = self.view["actions"]
        self.replay = next((c for c in self.view["combats"] if 0 in (c["a"], c["b"])), None)

    @property
    def finished(self):
        return self.game.is_over() or not self.me["alive"]

    def legal(self, action):
        return action is not None and 0 <= action < len(self.mask) and bool(self.mask[action])

    def choice(self, index):
        return self.actions["CHOOSE"] + index

    def hint(self):
        return self.game.season15_bot_action(0) if not self.finished else None

    def act(self, action):
        if not self.legal(action) or self.finished:
            raise ValueError("当前状态无法执行这个操作。")
        self.game.step(0, action)
        if not self.game.is_over() and not self.game.needs_action(0):
            self.finish_bot_actions()
        self.update()

    def finish_bot_actions(self):
        # Complete the current choice or recruit round, then yield to the human seat.
        for _ in range(500):
            if self.game.is_over() or self.game.needs_action(0):
                return
            progressed = False
            for seat in range(1, self.game.num_players):
                if self.game.is_over() or self.game.needs_action(0):
                    return
                if not self.game.needs_action(seat):
                    continue
                action = (
                    self.game.season15_bot_action(seat)
                    if self.opponents == "warped"
                    else self.game.bot_action(seat)
                )
                mask = self.game.legal_mask(seat)
                if action is None or not (0 <= action < len(mask) and mask[action]):
                    raise RuntimeError(f"对手席位 {seat + 1} 无法继续行动。")
                self.game.step(seat, action)
                progressed = True
            if not progressed:
                return
            if self.game.is_over() or self.game.health()[0] <= 0:
                return
        raise RuntimeError("本回合对手行动超出上限。")

    def locate_targets(self):
        ids = {}
        for zone in ("shop", "board", "hand"):
            for index, card in enumerate(self.me[zone]):
                key = {"board": "eid", "shop": "sid", "hand": "hid"}[zone]
                if card.get(key) is not None:
                    ids[card[key]] = (zone, index)
        pending = self.me["pending"] or {}
        return [ids.get(target) for target in pending.get("targets", [])]

    def save(self, path):
        payload = {
            "format": "hsrl-play-1",
            "rules": self.engine.server_rules_version(),
            "opponents": self.opponents,
            "state": json.loads(self.game.state_json()),
        }
        atomic_text(path, json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    @classmethod
    def load(cls, engine, path):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or payload.get("format") != "hsrl-play-1":
            raise ValueError("请选择 HSRL 酒馆练习场的存档。")
        if payload.get("rules") != engine.server_rules_version():
            raise ValueError("存档使用了不同的引擎规则版本。")
        if payload.get("opponents") not in OPPONENTS or "state" not in payload:
            raise ValueError("存档缺少对局数据。")
        session = cls.__new__(cls)
        session.engine = engine
        session.opponents = payload["opponents"]
        session.game = engine.Game.from_json(json.dumps(payload["state"]))
        session.game.set_record_log(True)
        session.update()
        return session
