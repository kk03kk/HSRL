"""Windows control panel for the qualified 37.2 policy deployment."""

import argparse
from datetime import datetime
import json
from queue import Empty, SimpleQueue
import secrets
from statistics import median
from threading import Event, Thread
from time import monotonic, perf_counter_ns
import tkinter as tk
from tkinter import ttk

from client_window import ClientWindow, installation_build
from live_capture import CaptureJournal, capture_client
from live_session import B24, GAME_DIR, LiveLog, ROOT
from release_deployment import OfficialDeployment, ReleasePolicy


BACKGROUND = "#111821"
PANEL = "#1b2733"
TEXT = "#f1f4f7"
MUTED = "#aab9c6"
GOLD = "#eabb72"
FONT = "Microsoft YaHei UI"
CLIENT = "实机日志监看"
LIVE = "实机对局"
PRACTICE = "模拟练习"
OPENING = "实机开局验收"
CONNECTION_LABELS = {"connecting": "连接中", "reconnecting": "重连中", "restoring": "同步中",
                     "connected": "已连接", "disconnected": "连接已断开", "closed": "对局连接已结束"}
TERMINAL_CAPTURE_TIMEOUT = 15


class Runner:
    def __init__(self, messages, deployment=None):
        self.messages = messages
        self.pause = Event()
        self.stop = Event()
        self.policy = None
        self.deployment = deployment

    def publish(self, value):
        if self.messages is not None:
            self.messages.put(value)

    def gate(self):
        if self.pause.is_set():
            self.publish({"status": "已暂停"})
            while self.pause.is_set() and not self.stop.wait(.1):
                pass
        return not self.stop.is_set()

    def run(self, mode, continuous, game_dir, model=None, games=None):
        try:
            status = None
            if mode == LIVE:
                from client_match import play
                status = play(self, game_dir, self.model_name(model), games if games is not None else int(not continuous))
            elif mode == CLIENT:
                status = self.watch(game_dir, continuous=continuous)
            elif mode == OPENING:
                result = self.queue_test(game_dir, model)
                status = {"opening_confirmed": "匹配及模型选英雄已确认，已到首个招募回合"}.get(result["status"], result["status"])
            else:
                self.practice(continuous, model, games=games)
            self.publish({"status": "已停止" if self.stop.is_set() else status or "已完成", "done": True})
        except Exception as error:
            self.publish({"status": f"运行异常 · {type(error).__name__}: {error}", "done": True})

    @staticmethod
    def evidence_path(mode):
        out = ROOT / "runs/live/desktop-session"
        out.mkdir(parents=True, exist_ok=True)
        return out / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + f"-{mode}.jsonl")

    def watch(self, game_dir, *, continuous=True):
        log = self.new_log(game_dir)
        client = ClientWindow(game_dir)
        installed = installation_build(game_dir)
        self.publish({"status": "正在启动实机日志监看"})
        latest = None
        tracked = None
        closed_at = None
        can_inspect_choices = True
        path = self.evidence_path("live-watch")
        journal = CaptureJournal(path.with_name(path.stem + "-frames"))
        with path.open("x", encoding="utf-8") as evidence:
            while self.gate():
                frame = client.current()
                receipt = None
                if frame is None:
                    current = {"status": "等待本机炉石窗口", "build": installed}
                else:
                    current = log.poll()
                    current["build"] = current.get("build") or installed
                    current["window_size"] = f"{frame['width']}×{frame['height']}"
                    binding = log.capture_binding(refresh=False)
                    if not continuous and binding is not None:
                        identity = binding.stream, binding.match
                        terminal = current.get("terminal_log_confirmed", False)
                        if tracked is None and not terminal:
                            tracked = identity
                        if tracked != identity:
                            binding = None
                            if terminal and tracked is None:
                                current["status"] = "等待下一局开始"
                        elif terminal and closed_at is None:
                            closed_at = monotonic()
                    layout = log.capture_layout(binding) if binding is not None and binding.phase == "recruit" else None
                    hero_offer = False
                    discover_offer = False
                    if can_inspect_choices and binding is not None and binding.phase == "choice" and log.current is not None:
                        from hero_selection import owned_hero_offer
                        from recruit_inputs import discover_source

                        hero_offer = owned_hero_offer(log.current)
                        discover_offer = discover_source(log.state, log.current, log.index, log.definitions) is not None
                    if journal.due(binding, viewport=frame, rendered_zones=layout, choice_offer=hero_offer or discover_offer):
                        capture, reason = capture_client(client, log, binding)
                        current["capture_status"] = reason
                        if capture is not None:
                            portraits = ()
                            discover_hits = None
                            if (hero_offer or discover_offer) and log.current is not None:
                                try:
                                    if hero_offer:
                                        from hero_screen import HeroPortraits

                                        portraits = HeroPortraits.read(capture, log.current).boxes
                                    elif discover_offer:
                                        from discover_screen import discover_frame

                                        discover_hits = discover_frame(capture, log.current).regions
                                except ValueError:
                                    pass
                                except ImportError:
                                    can_inspect_choices = False
                            try:
                                receipt = journal.save(capture, hero_portraits=portraits, discover_regions=discover_hits)
                            except OSError:
                                journal.full = True
                                current["capture_status"] = "capture_receipt_unwritable"
                    if journal.count:
                        current["paired_frames"] = journal.count
                if current != latest or receipt is not None:
                    row = {"observed_at": datetime.now().isoformat(timespec="milliseconds"), **current, **(receipt or {})}
                    evidence.write(json.dumps(row, ensure_ascii=False) + "\n")
                    evidence.flush()
                    latest = current
                self.publish(current)
                if closed_at is not None:
                    if receipt is not None and binding.phase == "game_over":
                        return "单局监看完成，已保存配对结算画面"
                    if journal.full or monotonic() - closed_at >= TERMINAL_CAPTURE_TIMEOUT:
                        return "单局日志已确认结束，未取得配对结算画面"
                self.stop.wait(.5)

    def drive_control(self, control, prepare_scene, *, continuous):
        """Manage guarded input for a caller with qualified live scene recognition."""
        active_match = None
        completed = set()
        resume_requested = control.controller.paused
        last_status = None

        def apply_pause_request():
            nonlocal resume_requested
            if self.pause.is_set():
                if not control.controller.paused:
                    control.pause()
                resume_requested = True
            elif resume_requested and control.controller.pending is None:
                control.resume()
                resume_requested = False

        while not self.stop.is_set():
            apply_pause_request()
            status = control.log.poll()
            binding = control.log.capture_binding(refresh=False)
            terminal = status.get('terminal_log_confirmed')
            if (binding is not None and active_match is None and binding.phase in ('choice', 'recruit', 'combat')
                    and not terminal and binding.match not in completed):
                active_match = binding.match
                last_status = None
            in_match = binding is not None and binding.match == active_match
            if in_match and terminal:
                control.observe_pending()
                if control.controller.pending is not None:
                    return '本局结束，仍有一笔操作待核对'
                completed.add(active_match)
                active_match = None
                self.publish({'status': '实机对局日志已确认结束', 'match': len(completed), 'outcome': binding.outcome})
                if not continuous:
                    return '单局结束'
            elif in_match and (not control.controller.paused or control.controller.pending is not None):
                scene = prepare_scene(binding)
                if self.stop.is_set():
                    break
                apply_pause_request()
                if scene is not None and scene[0].match_token == active_match:
                    frame, evidence = scene
                    step = control.step(frame, **evidence)
                else:
                    step = control.observe_pending()
                latest = (step.state, step.detail)
                if latest != last_status:
                    self.publish({'status': '受控实机 · ' + step.state, 'control_detail': step.detail,
                                  'turn': binding.turn, 'control_paused': control.controller.paused})
                    last_status = latest
            else:
                control.observe_pending()
            if control.controller.paused and not resume_requested:
                self.pause.set()
                resume_requested = True
            self.stop.wait(.05)

        if not control.controller.paused:
            control.pause()
        control.observe_pending()
        return '已停止，操作回执待核对' if control.controller.pending is not None else '已停止'

    @staticmethod
    def opening_ocr():
        import sys

        from live_session import RELEASE

        site = str(RELEASE / 'ocr-site')
        if site not in sys.path:
            sys.path.append(site)
        from lobby_screen import load_ocr

        return load_ocr()

    def queue_test(self, game_dir, model=None):
        from live_session import ActionJournal, CLIENT_BUILD

        if installation_build(game_dir) != CLIENT_BUILD:
            return {'status': 'opening_installation_build_unverified'}
        window = ClientWindow(game_dir)
        if window.activate() is None:
            return {'status': 'opening_window_not_foreground'}
        log = self.new_log(game_dir)
        from hero_selection import owned_hero_offer
        from legacy_protocol.native_input import WindowsInput
        from opening_trial import queue_solo

        model = self.model_name(model)
        policy = self.load_policy(model)
        ocr = self.opening_ocr()
        path = self.evidence_path('queue-test')
        with path.open('x', encoding='utf-8') as evidence:
            journal = ActionJournal(evidence)
            journal.write('queue_test_start', model=model, engine=policy.engine.build_info()['source_hash'])
            transport = WindowsInput(journal)
            try:
                deadline = monotonic() + 8
                initial = None
                status = 'solo_lobby_not_idle'
                while self.gate() and monotonic() < deadline:
                    status, initial = queue_solo(window, log, ocr, transport, journal,
                                                 lambda: not self.stop.is_set() and not self.pause.is_set())
                    if initial is not None:
                        break
                    self.stop.wait(.1)
                if initial is None:
                    return {'status': 'opening_stopped' if self.stop.is_set() else status, 'evidence': str(path)}
            finally:
                transport.release()

            self.publish({'status': '已点击开始，等待新对局', 'model': model})
            deadline = monotonic() + 150
            while self.gate() and monotonic() < deadline:
                binding = log.capture_binding()
                current = log.current
                if binding is not None and current is not None and binding.match != initial[2]:
                    if owned_hero_offer(current):
                        journal.write('queued_match_witnessed', match=binding.match, cursor=binding.cursor)
                        return {**self.opening_test(game_dir, model, log=log, window=window, ocr=ocr), 'queue_evidence': str(path)}
                    if current.phase in ('recruit', 'combat'):
                        return {'status': 'queued_match_opening_missed', 'evidence': str(path)}
                self.stop.wait(.06)
            return {'status': 'opening_stopped' if self.stop.is_set() else 'queue_receipt_timeout', 'evidence': str(path)}

    def opening_test(self, game_dir, model=None, *, log=None, window=None, ocr=None):
        from live_session import ActionJournal, CLIENT_BUILD, LiveControl
        from opening_trial import opening_trial

        if installation_build(game_dir) != CLIENT_BUILD:
            return {'status': 'opening_installation_build_unverified'}
        log = self.new_log(game_dir) if log is None else log
        from hero_selection import owned_hero_offer
        from legacy_protocol.native_input import WindowsInput

        opened = log.capture_binding()
        deadline = monotonic() + 2
        while opened is None and getattr(log, 'replaying', False) and monotonic() < deadline:
            opened = log.capture_binding()
        if opened is None or log.current is None or not owned_hero_offer(log.current):
            return {'status': 'opening_not_available'}
        window = ClientWindow(game_dir) if window is None else window
        if window.activate() is None:
            return {'status': 'opening_window_not_foreground'}
        self.load_policy(self.model_name(model))
        ocr = self.opening_ocr() if ocr is None else ocr
        path = self.evidence_path('opening-test')
        with path.open('x', encoding='utf-8') as evidence:
            journal = ActionJournal(evidence)
            transport = WindowsInput(journal)
            control = LiveControl(log, self.policy, window, transport, audit=journal)

            def capture(binding):
                return capture_client(window, log, binding)

            try:
                result = opening_trial(control, capture, ocr, expected=opened, stopped=self.stop.is_set,
                                       allow_new=lambda: not self.pause.is_set(), wait=self.stop.wait)
            except KeyboardInterrupt:
                result = {'status': 'opening_stopped', 'receipt_pending': control.controller.pending is not None}
            finally:
                transport.release()
            journal.write('opening_test_result', **result)
        return {**result, 'evidence': str(path)}

    def new_log(self, game_dir):
        return LiveLog(game_dir) if self.deployment is None else LiveLog(game_dir, deployment=self.deployment)

    def model_name(self, model):
        if model is not None:
            return model
        return self.deployment.default_model() if self.deployment is not None else "B24"

    def load_policy(self, model):
        if self.deployment is None:
            if self.policy is None:
                self.policy = B24()
        elif self.policy is None or self.policy.name != model:
            self.policy = ReleasePolicy(model, self.deployment)
        return self.policy

    def practice(self, continuous, model=None, *, games=None):
        label = self.model_name(model)
        self.publish({"status": f"校验并加载 {label}"})
        self.load_policy(label)
        engine = self.policy.engine
        config = engine.hsrl_config_json()
        event_path = self.evidence_path("practice")
        with event_path.open("x", encoding="utf-8") as evidence:
            match = 0
            while self.gate():
                match += 1
                seed = secrets.randbits(64)
                game = engine.Game(seed, config)
                decisions = 0
                inference_ms = []
                while not game.is_over() and self.gate():
                    for seat in range(8):
                        if self.stop.is_set() or self.pause.is_set() or game.is_over():
                            break
                        if not game.needs_action(seat):
                            continue
                        if seat:
                            game.step(seat, game.bot_action(seat))
                            continue
                        started = perf_counter_ns()
                        action = self.policy.action(game, seat)
                        inference_ms.append((perf_counter_ns() - started) / 1_000_000)
                        game.step(seat, action)
                        decisions += 1
                        if decisions % 5 == 1:
                            self.publish({"status": f"{label} 正在模拟对局", "turn": game.turn,
                                          "decisions": decisions, "match": match})
                if not game.is_over():
                    break
                if (game.turn_limit_end or game.stopped_reason is not None or game.truncated_combats
                        or game.truncated_recruit_contexts or sorted(game.placements()) != list(range(1, 9))):
                    raise RuntimeError("模拟对局未通过自然终局校验")
                result = {"mode": "practice", "model": label, "match": match, "seed": seed,
                          "placement": game.placements()[0], "turn": game.turn, "decisions": decisions}
                if inference_ms:
                    ordered = sorted(inference_ms)
                    result["observe_and_model_ms"] = {"p50": round(median(ordered), 2),
                                                       "p95": round(ordered[int(.95 * (len(ordered) - 1))], 2)}
                evidence.write(json.dumps(result) + "\n")
                evidence.flush()
                self.publish({"status": "模拟局已自然结束", **result})
                if match == games or (games is None and not continuous):
                    break
                self.stop.wait(.5)


class Desktop:
    def __init__(self, window, game_dir, deployment=None, model=None, mode=LIVE):
        self.window = window
        self.game_dir = game_dir
        self.messages = SimpleQueue()
        self.runner = Runner(self.messages, deployment)
        self.deployment = deployment
        models = deployment.models() if deployment is not None else ("B24",)
        if not models:
            raise ValueError("没有已同步的模型")
        self.worker = None
        self.closing = False
        self.mode = tk.StringVar(value=mode)
        self.scope = tk.StringVar(value="单局")
        self.model = tk.StringVar(value=self.runner.model_name(model))
        self.status = tk.StringVar(value="就绪")
        self.detail = tk.StringVar()

        window.title("HSRL Desktop")
        window.geometry("650x425")
        window.minsize(605, 400)
        window.configure(bg=BACKGROUND)
        window.columnconfigure(0, weight=1)
        window.protocol("WM_DELETE_WINDOW", self.close)
        window.bind("<space>", self.space)
        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=TEXT,
                        bordercolor="#425365", lightcolor=PANEL, darkcolor=PANEL, padding=6,
                        font=(FONT, 10))
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)],
                  foreground=[("readonly", TEXT)], selectbackground=[("readonly", PANEL)])
        self.label(window, "HSRL Desktop", 24, TEXT, bold=True).grid(row=0, column=0, padx=26, pady=(20, 2), sticky="w")
        self.label(window, f"37.2.0.258741  ·  {mode}", 11, GOLD).grid(row=1, column=0, padx=28, pady=(0, 18), sticky="w")
        panel = tk.Frame(window, bg=PANEL, padx=16, pady=12, highlightthickness=1, highlightbackground="#334454")
        panel.grid(row=2, column=0, padx=26, sticky="ew")
        for column in range(3):
            panel.columnconfigure(column, weight=1)
        self.selectors = []
        selectors = (("模型", self.model, models), ("局数（可输入）", self.scope, ("单局", "3", "5", "10", "连续")))
        for column, (title, variable, values) in enumerate(selectors):
            self.label(panel, title, 10, MUTED, bg=PANEL).grid(row=0, column=column, padx=5, pady=(1, 5), sticky="w")
            widget = ttk.Combobox(panel, state="normal" if variable is self.scope else "readonly",
                                  textvariable=variable, values=values, width=18)
            widget.grid(row=1, column=column, padx=5, pady=(0, 11), sticky="ew")
            self.selectors.append(widget)
        self.select_mode()
        self.label(panel, "运行状态", 10, MUTED, bg=PANEL).grid(row=2, column=0, columnspan=3, padx=5, pady=(8, 3), sticky="w")
        tk.Label(panel, textvariable=self.status, bg=PANEL, fg=TEXT, anchor="w", wraplength=540,
                 justify="left", font=(FONT, 13, "bold")).grid(row=3, column=0, columnspan=3, padx=5, sticky="ew")
        tk.Label(panel, textvariable=self.detail, bg=PANEL, fg=MUTED, anchor="w", wraplength=540,
                 justify="left", font=(FONT, 10)).grid(row=4, column=0, columnspan=3, padx=5, pady=(6, 6), sticky="ew")

        buttons = tk.Frame(window, bg=BACKGROUND)
        buttons.grid(row=3, column=0, padx=26, pady=(13, 0), sticky="w")
        self.start_button = self.button(buttons, "启动", self.start, primary=True)
        self.pause_button = self.button(buttons, "暂停", self.toggle, state="disabled")
        self.stop_button = self.button(buttons, "停止", self.halt, state="disabled")
        self.hotkey_stop = Event()
        from desktop_hotkey import listen
        Thread(target=listen, args=(self.messages, self.hotkey_stop), daemon=True).start()
        window.after(100, self.receive)

    @staticmethod
    def label(parent, content, size, colour, bg=BACKGROUND, bold=False):
        return tk.Label(parent, text=content, font=(FONT, size, "bold" if bold else "normal"), fg=colour, bg=bg)

    def button(self, parent, content, callback, primary=False, state="normal"):
        button = tk.Button(parent, text=content, command=callback, state=state, relief="flat",
                           bg=GOLD if primary else PANEL, fg=BACKGROUND if primary else TEXT,
                           activebackground="#f3cf9b" if primary else "#354759", activeforeground=TEXT,
                           disabledforeground="#738392", padx=19, pady=5, font=(FONT, 11))
        button.pack(side="left", padx=(0, 8))
        button.bind("<space>", self.space)
        return button

    def start(self):
        if self.worker is not None and self.worker.is_alive():
            return
        scope = self.scope.get().strip()
        if scope not in ("单局", "连续") and not (scope.isascii() and scope.isdecimal() and 0 < len(scope) < 10 and int(scope) > 0):
            self.status.set("请输入正整数局数，或选择单局、连续")
            return
        games = 0 if scope == "连续" else 1 if scope == "单局" else int(scope)
        self.status.set("正在启动")
        self.detail.set("正在读取当前运行条件。")
        self.runner.pause.clear()
        self.runner.stop.clear()
        self.start_button["state"] = "disabled"
        self.pause_button["state"] = "normal"
        self.stop_button["state"] = "normal"
        for widget in self.selectors:
            widget["state"] = "disabled"
        self.worker = Thread(target=self.runner.run,
                             args=(self.mode.get(), games == 0, self.game_dir, self.model.get(), games), daemon=True)
        self.worker.start()

    def select_mode(self, _event=None):
        if self.mode.get() == LIVE:
            self.detail.set("在酒馆大厅启动。游戏中按 F7 暂停或恢复。")
        elif self.mode.get() == CLIENT:
            self.detail.set("读取当前客户端的日志。单局在确认结束后停止监看。")
        elif self.mode.get() == OPENING:
            self.detail.set("从单人大厅自动匹配一局，确认模型所选英雄后结束。")
        else:
            self.detail.set("使用所选模型与七个本地模拟对手完成对局。")

    def toggle(self):
        if self.worker is None or not self.worker.is_alive() or self.runner.stop.is_set():
            return
        if self.runner.pause.is_set():
            self.runner.pause.clear()
            self.pause_button["text"] = "暂停"
            self.status.set("正在恢复")
        else:
            self.runner.pause.set()
            self.pause_button["text"] = "恢复"
            self.status.set("等待当前操作完成")

    def space(self, event):
        if event.widget == self.window or event.widget.winfo_class() == "Button":
            self.toggle()
            return "break"

    def halt(self):
        self.runner.stop.set()
        self.status.set("正在停止")

    def close(self):
        self.closing = True
        self.hotkey_stop.set()
        self.halt()

    def receive(self):
        try:
            while True:
                value = self.messages.get_nowait()
                if value.get("hotkey"):
                    self.toggle()
                if "status" in value:
                    self.status.set(value["status"])
                names = {"model": "模型", "build": "客户端构建", "window_size": "客户端区域", "turn": "回合", "gold": "金币", "tier": "酒馆", "placement": "名次",
                         "match": "对局", "decisions": "决策", "lines": "日志行", "observed_actions": "可对齐候选",
                         "paired_frames": "配对截图"}
                fields = [f"{label} {value[key]}" for key, label in names.items() if value.get(key) is not None]
                connection = CONNECTION_LABELS.get(value.get("network"))
                if connection is not None:
                    fields.append(connection)
                if fields:
                    self.detail.set("   ·   ".join(fields))
                if value.get("done"):
                    self.start_button["state"] = "normal"
                    self.pause_button.configure(state="disabled", text="暂停")
                    self.stop_button["state"] = "disabled"
                    self.selectors[0]["state"] = "readonly"
                    self.selectors[1]["state"] = "normal"
        except Empty:
            pass
        if self.closing and (self.worker is None or not self.worker.is_alive()):
            self.window.destroy()
        else:
            self.window.after(100, self.receive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-dir", default=GAME_DIR, type=type(GAME_DIR))
    parser.add_argument("--model", help="Select a synchronized release model")
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument("--check", action="store_true")
    launch.add_argument("--practice", action="store_true", help="Open the controller in local simulator mode")
    launch.add_argument("--watch", action="store_true", help="Start the read-only client monitor on launch")
    launch.add_argument("--capture", action="store_true", help="Collect one client match without opening the control panel")
    launch.add_argument("--opening-test", action="store_true", help="Run a guarded hero-selection test in an already-open authorized match")
    launch.add_argument("--queue-test", action="store_true", help="Run one solo queue and hero-selection test")
    args = parser.parse_args()
    deployment = OfficialDeployment.open()
    models = deployment.models()
    default = deployment.default_model()
    model = args.model or default
    if model not in models:
        parser.error("The selected model is not installed")
    if args.opening_test:
        print(json.dumps(Runner(None, deployment).opening_test(args.game_dir, model), ensure_ascii=False))
        return
    if args.queue_test:
        print(json.dumps(Runner(None, deployment).queue_test(args.game_dir, model), ensure_ascii=False))
        return
    if args.check:
        runner = Runner(None, deployment)
        policy = runner.load_policy(model)
        game = policy.engine.Game(372, policy.engine.hsrl_config_json())
        action = policy.action(game)
        game.step(0, action)
        print(json.dumps({"model": model, "engine": policy.engine.build_info()["source_hash"],
                          "policy_schema": policy.policy_schema, "policy_sha256": deployment.model_spec(model)["sha256"],
                          "first_practice_action": action, "installed": installation_build(args.game_dir),
                          "client_window": ClientWindow(args.game_dir).current(), "live_probe": runner.new_log(args.game_dir).poll()},
                         ensure_ascii=False))
        return
    if args.capture:
        Runner(None, deployment).watch(args.game_dir, continuous=False)
        return
    from desktop_hotkey import open_console
    if not open_console():
        return
    window = tk.Tk()
    mode = CLIENT if args.watch else PRACTICE if args.practice else LIVE
    desktop = Desktop(window, args.game_dir, deployment, model, mode=mode)
    if args.watch:
        window.after(0, desktop.start)
    window.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import sys
        if sys.stderr is not None:
            raise
        from tkinter import messagebox
        messagebox.showerror("HSRL Desktop", str(exc))
