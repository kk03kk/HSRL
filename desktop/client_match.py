"""One desktop session owns the legacy transaction ledger and its operator mailbox."""
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
from time import monotonic, time
from types import SimpleNamespace
import sys
import traceback

from live_session import RELEASE, REPLAY_TOOLS, ROOT


def short_error(reason):
    for text, message in (
        ("observed client submission differs", "客户端执行了不同的操作"),
        ("input outcome unknown", "未能确认上一手操作"),
        ("return to Battlegrounds lobby", "未能确认返回大厅"),
        ("lobby return", "返回大厅时中断"),
        ("客户端构建", "客户端版本需要核对"),
        ("与模型包", "客户端与模型包版本不一致"),
        ("终局", "未能核实本局结算"),
        ("回执", "本局操作记录需要核对"),
    ):
        if text in reason:
            return message
    return "运行中断"


def status_text(status, *, elapsed=0):
    state = status["state"]
    states = {"starting":"正在准备", "running":"模型运行中", "paused":"已暂停", "pausing":"正在等待回执后暂停",
              "stopping":"正在结束并归档", "stopped":"已停止", "finished":"已完成", "reconnecting":"正在等待游戏连接"}
    waits = {"foreground":"等待炉石回到前台", "lobby":"正在确认单人大厅", "return_lobby":"正在返回大厅", "next_turn":"等待下一回合",
             "historical_receipt":"正在核对上一笔操作", "player150_budget":"已达到本回合操作上限",
             "match_finished":"对局已结束", "matchmaking":"正在匹配", "receipt":"正在等待操作回执",
             "receipt_overdue":"上一笔操作回执延迟，正在继续核对",
             "client state warning:gold_unknown":"等待客户端提供金币信息",
             "server snapshot or visual playback is pending":"等待客户端结算动画",
             "server block is still open":"等待卡牌效果结算",
             "not a decision phase":"等待进入招募",
             "waiting briefly for the refreshed tavern":"等待刷新后的商店就绪",
             "client combat playback has not reached server recruit; input paused":"等待战斗动画结束",
             "archiving_match":"对局已结束，正在保存本局记录",
             "auditing_match":"已返回大厅，正在核对本局记录",
             "choice_visibility":"正在确认发现选项的位置",
             "choice_delayed":"发现尚未就绪，正在重试",
             "action_retry":"等待当前动作可执行后重试",
             "this choice request already has a client submission":"已选牌，等待客户端结算",
             "waiting for tavern playback to finish before buying":"等待商店随从归位",
             "action slots changed during client playback":"等待移动中的卡牌归位",
             "choice_unsent_attempts_exhausted":"选牌多次未送出，可手动选择后继续"}
    if state == "running":
        actions = {"buy":"购买", "sell":"出售", "play":"出牌", "activate":"发动", "refresh":"刷新",
                   "magnetize":"磁力", "upgrade":"升级酒馆", "freeze":"冻结", "hero_power":"英雄技能",
                   "choose":"选择", "move":"调整站位", "target":"选择目标", "branch":"抉择"}
        return actions.get(status.get("detail"), "对局中")
    if state == "error":
        return short_error(status.get("detail") or "")
    if state == "waiting":
        text = waits.get(status.get("detail"), "正在核对客户端状态")
        if elapsed >= 5:
            return f"{text} · {int(elapsed)} 秒"
        return text
    return states.get(state, status.get("detail") or state)


def play(runner, game_dir, model, count, *, no_auto_focus=False):
    from client_window import installation_build
    installed = installation_build(game_dir)
    expected = runner.deployment.windows["client_build"]
    if installed != expected:
        raise ValueError(f"客户端 {installed} 与模型包 {expected} 不一致")
    ocr_site = str(RELEASE / "ocr-site")
    if ocr_site not in sys.path:
        sys.path.append(ocr_site)
    # The live policy imports the observation encoder before the deferred LiveLog is built.
    if str(REPLAY_TOOLS) not in sys.path:
        sys.path.insert(0, str(REPLAY_TOOLS))
    from legacy_client.live.policy import DesktopPolicy
    from legacy_client.live.practical import autoplay
    from legacy_client.live.runtime import save
    from legacy_client.live.operator_control import read_state

    def load_desktop_policy():
        return DesktopPolicy(runner.load_policy(model), runner.deployment, runner.new_log(game_dir))

    root = ROOT / "runs/live/client"
    folder = root / "artifacts/runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    args = SimpleNamespace(games=count, game_dir=game_dir, out=folder, checkpoint=runner.deployment.root / f"{model}.pt",
                           profile=Path(__file__).parent / "legacy_client/258741.json", player_id=None, device="cpu",
                           desktop_control=True, shadow=False, no_queue=False, no_auto_focus=no_auto_focus,
                           facts=None, seconds=0, timing="rapid", inference_threads=4,
                           preloaded_policy=None, load_desktop_policy=load_desktop_policy,
                           archive_run_root=root/"artifacts/runs")
    commands = folder / "command.json"
    def command():
        return "stop" if runner.stop.is_set() else "pause" if runner.pause.is_set() else "run"
    initial = command()
    save(commands, dict(command=initial, sequence=0, at=time()))
    ended = Event()
    errors = SimpleQueue()
    def heartbeat():
        prior = initial
        sequence = 0
        last_write = time()
        last_status = None
        since = next_read = monotonic()
        previous_text = None
        try:
            while not ended.wait(.025):
                current = command()
                if current != prior or time() - last_write > 1:
                    sequence += 1
                    save(commands, dict(command=current, sequence=sequence, at=time()))
                    prior, last_write = current, time()
                # Poll commands quickly, but read status at Tk's refresh rate.
                now = monotonic()
                if now < next_read:
                    continue
                next_read = now + .1
                status = read_state(folder / "control-status.json")
                if not status:
                    continue
                display = tuple(status.get(k) for k in ("state", "detail", "turn", "match", "completed"))
                if display != last_status:
                    since = now
                text = status_text(status, elapsed=now - since)
                if display != last_status or text != previous_text:
                    runner.publish({"status": text, "turn": status.get("turn"),
                                    "match": status.get("match"), "completed": status.get("completed", 0), "model": model})
                    last_status = display
                    previous_text = text
        except Exception as exc:
            errors.put(exc)
            (folder / "STOP").touch()
    thread = Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        code = autoplay(root, args)
    except Exception as exc:
        save(folder / "run-error.json", dict(error=type(exc).__name__, reason=str(exc),
                                           traceback=traceback.format_exc(), at=time()))
        raise
    finally:
        ended.set()
        thread.join()
    if not errors.empty():
        raise errors.get()
    report = read_state(folder / "batch-stop.json") or {}
    if code or (count and not runner.stop.is_set() and len([r for r in report.get("results", []) if (r.get("result") or {}).get("terminal")]) != count):
        raise RuntimeError(report.get("reason") or report.get("why") or "实机运行缺少完整终局回执")
    return "已返回大厅" if count and not runner.stop.is_set() else "已停止"
