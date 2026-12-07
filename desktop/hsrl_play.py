"""HSRL 37.2 local desktop practice table."""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from play_session import OPPONENTS, Session, card_name, card_text, load_engine

BG = "#101923"
PANEL = "#172635"
CARD = "#203448"
EDGE = "#354e64"
INK = "#f2f6fa"
DIM = "#a5bbcf"
MINT = "#77e4ba"
GOLD = "#ffc97b"
CORAL = "#ffad9b"
FONT = "Microsoft YaHei UI"

RACES = {
    "ABERRATION": "畸变",
    "BEAST": "野兽",
    "DEMON": "恶魔",
    "DRAGON": "龙",
    "ELEMENTAL": "元素",
    "MECHANICAL": "机械",
    "MURLOC": "鱼人",
    "NAGA": "纳迦",
    "PIRATE": "海盗",
    "QUILBOAR": "野猪人",
    "UNDEAD": "亡灵",
    "ALL": "全部",
}
KEYWORDS = {
    "TAUNT": "嘲讽",
    "DIVINE_SHIELD": "圣盾",
    "RESILIENT": "坚韧",
    "REBORN": "复生",
    "WINDFURY": "风怒",
    "VENOMOUS": "烈毒",
    "STEALTH": "潜行",
    "MAGNETIC": "磁力",
    "CLEAVE": "顺劈",
    "MEGA_WINDFURY": "超级风怒",
}
ZONES = {"shop": "酒馆", "board": "战团", "hand": "手牌"}
PENDING = {
    "hero": "选择英雄",
    "discover": "发现一张牌",
    "target": "选择目标",
    "timewarp": "时空扭曲酒馆",
    "choose_one": "选择一项效果",
    "hero_power": "选择英雄技能",
    "trinket": "选择饰品",
    "quest": "选择任务",
}


def label(parent, text, size=10, fg=INK, bg=None, bold=False, **kwargs):
    return tk.Label(
        parent,
        text=text,
        font=(FONT, size, "bold" if bold else "normal"),
        bg=bg or parent.cget("bg"),
        fg=fg,
        justify="left",
        anchor="w",
        **kwargs,
    )


def button(parent, text, callback, enabled=True, primary=False):
    color = MINT if primary else CARD
    foreground = BG if primary else INK
    return tk.Button(
        parent,
        text=text,
        command=callback,
        state="normal" if enabled else "disabled",
        font=(FONT, 10, "bold" if primary else "normal"),
        relief="flat",
        borderwidth=0,
        padx=10,
        pady=5,
        bg=color if enabled else PANEL,
        fg=foreground,
        activebackground=GOLD if primary else EDGE,
        activeforeground=foreground,
        disabledforeground=DIM,
        cursor="hand2",
        highlightthickness=1,
        highlightbackground=EDGE,
    )


def clear(parent):
    for widget in parent.winfo_children():
        widget.destroy()


def traits(card):
    races = [RACES.get(r, r) for r in card.get("races", [])]
    keywords = [KEYWORDS.get(k, k) for k in card.get("keywords", [])]
    return " · ".join(races + keywords)


def stats(card):
    if "atk" in card and (
        card.get("type") == "minion" or "max_hp" in card or card.get("kind") == "minion"
    ):
        return f"{card['atk']} / {card['hp']}"
    return ""


def card_tile(parent, item, subtitle="", selected=False, target=False, on_click=None):
    tint = MINT if target else GOLD if selected or item.get("golden") else EDGE
    frame = tk.Frame(
        parent, bg=CARD, highlightthickness=2 if target or selected else 1, highlightbackground=tint
    )
    title = card_name(item)
    if item.get("golden"):
        title = "★ " + title
    tier = f"{item['tier']} 本" if item.get("tier") else "卡牌"
    widgets = [
        label(frame, subtitle or tier, size=8, fg=MINT if target else DIM, bg=CARD),
        label(frame, title, size=10, bold=True, bg=CARD, wraplength=109),
        label(
            frame,
            stats(item) or traits(item) or " ",
            size=11,
            fg=tint if target else GOLD,
            bold=True,
            bg=CARD,
            wraplength=109,
        ),
    ]
    for i, widget in enumerate(widgets):
        widget.pack(fill="x", padx=8, pady=(6 if i == 0 else 1, 6 if i == 2 else 1))

    def wrap_to_tile(event):
        width = max(52, event.width - 19)
        for widget in widgets[1:]:
            if int(widget.cget("wraplength")) != width:
                widget.configure(wraplength=width)

    frame.bind("<Configure>", wrap_to_tile)
    if on_click:
        for widget in (frame, *widgets):
            widget.configure(cursor="hand2")
            widget.bind("<Button-1>", lambda _event: on_click())
    return frame


class ScrollPane:
    def __init__(self, parent, bg):
        self.shell = tk.Frame(parent, bg=bg)
        self.canvas = tk.Canvas(self.shell, bg=bg, highlightthickness=0, borderwidth=0)
        bar = ttk.Scrollbar(self.shell, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        self.body = tk.Frame(self.canvas, bg=bg)
        self.window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", self.resize)
        self.canvas.bind("<Configure>", self.resize)

    def resize(self, _event=None):
        self.canvas.itemconfigure(self.window, width=self.canvas.winfo_width())
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def to_top(self):
        self.canvas.yview_moveto(0)

    def scroll(self, delta):
        self.canvas.yview_scroll(delta, "units")


class PracticeTable:
    def __init__(self, root, engine, seed=None):
        self.root = root
        self.engine = engine
        self.session = Session(engine, seed=seed)
        self.selected = None
        self.target_buttons = {}
        self.dirty = False
        self.status = tk.StringVar(value="选择英雄开始对局。")

        root.title("HSRL 酒馆练习场")
        root.configure(bg=BG)
        root.geometry("1280x825")
        root.minsize(1030, 640)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.make_layout()
        root.bind("<MouseWheel>", self.on_scroll)
        self.render()

    def make_layout(self):
        mast = tk.Frame(self.root, bg=BG)
        mast.pack(fill="x", padx=24, pady=(12, 6))
        brand = tk.Frame(mast, bg=BG)
        brand.pack(side="left")
        label(brand, "HSRL 酒馆练习场", size=23, bold=True).pack(anchor="w")
        label(brand, "37.2 预览版   ·   单人对七席 Bot", size=10, fg=DIM).pack(anchor="w")
        for title, callback in reversed(
            [("新对局", self.new_game), ("读取存档", self.load), ("保存对局", self.save)]
        ):
            button(mast, title, callback).pack(side="right", padx=(7, 0), pady=2)

        self.summary = tk.Frame(self.root, bg=PANEL)
        self.summary.pack(fill="x", padx=24, pady=(0, 8))
        self.summary_text = label(self.summary, "", size=12, bold=True)
        self.summary_text.pack(side="left", padx=12, pady=9)
        self.mode_text = label(self.summary, "", size=9, fg=DIM)
        self.mode_text.pack(side="right", padx=12)

        content = tk.Frame(self.root, bg=BG)
        content.pack(fill="both", expand=True, padx=24)
        self.market = ScrollPane(content, BG)
        self.market.shell.pack(side="left", fill="both", expand=True, padx=(0, 10))

        side = tk.Frame(content, bg=PANEL, width=322)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        self.lobby = tk.Frame(side, bg=PANEL)
        self.lobby.pack(side="bottom", fill="x", padx=12, pady=(0, 9))
        self.inspector = ScrollPane(side, PANEL)
        self.inspector.shell.pack(fill="both", expand=True, padx=(12, 0), pady=(8, 8))

        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=24, pady=(6, 10))
        label(footer, "", fg=DIM, textvariable=self.status).pack(side="left", fill="x", expand=True)
        self.replay_button = button(footer, "观看上一战", self.open_replay)
        self.replay_button.pack(side="right")

    def on_scroll(self, event):
        widget = event.widget
        while widget is not None:
            for pane in (self.market, self.inspector):
                if widget in (pane.body, pane.canvas, pane.shell):
                    pane.scroll(-1 if event.delta > 0 else 1)
                    return
            widget = getattr(widget, "master", None)

    def render(self):
        s = self.session
        me = s.me
        hero = card_name(me["hero"], "待选英雄")
        self.summary_text.configure(
            text=f"{hero}    回合 {s.view['turn']}    {me['tier']} 本    "
            f"金币 {me['gold']} / {me['max_gold']}    生命 {max(0, me['health'])}    护甲 {me['armor']}"
        )
        training = s.view["config"].get("hsrl_actions", False)
        self.mode_text.configure(
            text=f"{'训练规则' if training else '自由站位'}  ·  "
            f"{OPPONENTS[s.opponents]}  ·  种子 {s.view['seed']}"
        )
        self.replay_button.configure(
            state="normal" if s.replay and s.replay["frames"] else "disabled"
        )
        self.target_buttons = {
            loc: s.choice(i)
            for i, loc in enumerate(s.locate_targets())
            if loc is not None and s.legal(s.choice(i))
        }
        market = self.market.body
        clear(market)
        tools = tk.Frame(market, bg=BG)
        tools.pack(fill="x", pady=(0, 8))
        for title, key in [
            (f"刷新  {me['refresh_price']} 金", "REFRESH"),
            ("解冻" if me["frozen"] else "冻结", "FREEZE"),
            (f"升本  {me['upgrade_price']} 金", "UPGRADE"),
        ]:
            idx = s.actions[key]
            button(tools, title, lambda a=idx: self.act(a), self.available(idx)).pack(
                side="left", padx=(0, 6)
            )
        button(tools, "策略提示", self.show_hint, not s.finished).pack(side="left")
        end = s.actions["END"]
        button(tools, "结束招募", lambda: self.act(end), self.available(end), primary=True).pack(
            side="right"
        )

        if s.view["phase"] == "hero_select" and me["pending"]:
            self.render_draft(market, me["pending"]["options"])
        else:
            for zone in ("shop", "board", "hand"):
                self.render_zone(market, zone)
        self.render_inspector()
        self.render_lobby()
        self.market.resize()
        self.inspector.resize()

    def render_draft(self, parent, options):
        label(parent, "选择英雄", size=22, fg=MINT, bold=True).pack(fill="x", pady=(12, 9))
        grid = tk.Frame(parent, bg=BG)
        grid.pack(fill="x")
        for i, hero in enumerate(options):
            grid.columnconfigure(i, weight=1, uniform="hero")
            sheet = tk.Frame(grid, bg=PANEL, highlightthickness=1, highlightbackground=EDGE)
            sheet.grid(row=0, column=i, sticky="nsew", padx=(0, 8))
            body = tk.Frame(sheet, bg=PANEL)
            body.pack(fill="both", expand=True, padx=17, pady=14)
            label(body, f"{hero.get('armor', 0)} 护甲", size=9, fg=GOLD, bold=True).pack(fill="x")
            label(body, card_name(hero), size=17, bold=True, wraplength=250).pack(
                fill="x", pady=(4, 7)
            )
            power = hero.get("hero_power") or {}
            label(body, card_name(power), fg=MINT, bold=True, wraplength=235).pack(fill="x")
            label(body, card_text(power), fg=DIM, wraplength=235).pack(fill="x", pady=(3, 10))
            action = self.session.choice(i)
            button(
                sheet,
                "选择英雄",
                lambda a=action: self.act(a),
                self.available(action),
                primary=True,
            ).pack(fill="x", padx=17, pady=(0, 14))

    def available(self, action):
        return not self.session.finished and self.session.legal(action)

    def render_zone(self, parent, zone):
        s = self.session
        cards = s.me[zone]
        group = tk.Frame(parent, bg=PANEL)
        group.pack(fill="x", pady=(0, 7))
        heading = ZONES[zone]
        if zone == "hand":
            heading += f"   {len(cards)} / {s.me['hand_limit']}"
        elif zone == "board":
            heading += f"   {len(cards)} / {s.actions['N_BOARD']}"
        label(group, heading, size=11, bold=True).pack(fill="x", padx=10, pady=(6, 0))
        grid = tk.Frame(group, bg=PANEL)
        grid.pack(fill="x", padx=7, pady=6)
        columns = 7
        for i in range(columns):
            grid.columnconfigure(i, weight=1, uniform="card")
        for i, item in enumerate(cards):
            sub = f"{i + 1}  ·  {item['tier']} 本" if item.get("tier") else f"{i + 1}  ·  法术"
            if zone == "shop":
                sub += f"  ·  {item['price']} {'生命' if item['costs_health'] else '金'}"
                if item.get("frozen"):
                    sub += "  冻结"
            if zone == "hand" and item.get("locked"):
                sub += "  锁定"
            target = (zone, i) in self.target_buttons
            tile = card_tile(
                grid,
                item,
                "可选目标" if target else sub,
                selected=self.selected == (zone, i),
                target=target,
                on_click=lambda z=zone, n=i: self.pick_card(z, n),
            )
            tile.grid(row=i // columns, column=i % columns, sticky="nsew", padx=3, pady=3)
        if not cards:
            label(grid, "当前为空", size=9, fg=DIM).grid(
                row=0, column=0, sticky="w", padx=5, pady=9
            )

    def render_lobby(self):
        s = self.session
        pane = self.lobby
        clear(pane)
        lobby = " · ".join(RACES.get(r, r) for r in s.view["lobby_races"])
        label(pane, lobby, size=9, fg=MINT, wraplength=275).pack(fill="x", pady=(0, 4))
        label(pane, f"大厅   {s.view['alive']} 席存活", bold=True).pack(fill="x", pady=(0, 3))
        for o in sorted(
            s.view["opponents"], key=lambda o: (not o["alive"], -o["health"] - o["armor"], o["id"])
        ):
            row = tk.Frame(pane, bg=PANEL)
            row.pack(fill="x")
            hero = card_name(o["hero"], f"席位 {o['id'] + 1}")
            if o.get("is_next_opponent") and not s.finished:
                hero = "下场  " + hero
            name = label(row, hero, size=9, fg=MINT if o.get("is_next_opponent") else INK)
            name.pack(side="left", fill="x")
            if o.get("seen_board"):
                name.configure(cursor="hand2")
                name.bind("<Button-1>", lambda _, opp=o: self.scout(opp))
            summary = (
                f"{o['tier']} 本   {o['health'] + o['armor']} 有效生命"
                if o["alive"]
                else f"第 {o['placement']} 名"
            )
            label(row, summary, size=9, fg=DIM).pack(side="right")

    def render_inspector(self):
        s = self.session
        pane = self.inspector.body
        clear(pane)
        me = s.me
        if s.finished:
            place = me["placement"]
            stopped = s.game.stopped_reason or s.game.turn_limit_end
            title = "对局提前结束" if stopped or not place else f"本局第 {place} 名"
            label(pane, title, size=19, fg=GOLD, bold=True).pack(fill="x", pady=5)
            if stopped:
                label(pane, "引擎触发保护限制。", fg=DIM).pack(fill="x")
            return
        if me["pending"]:
            if me["pending"]["kind"] == "hero":
                label(pane, "选择左侧英雄进入酒馆。", fg=DIM, wraplength=270).pack(fill="x")
            else:
                self.render_pending(pane, me["pending"])
            return
        if self.selected:
            zone, i = self.selected
            if i < len(me[zone]):
                self.render_selected(pane, zone, i, me[zone][i])
                return
        label(pane, "英雄与技能", size=14, bold=True).pack(fill="x", pady=(1, 8))
        for power in me["hero_powers"]:
            self.item_description(pane, power)
            if not power["passive"]:
                action = power["action"]
                button(
                    pane,
                    f"使用技能 · {power['price']} 金",
                    lambda a=action: self.act(a),
                    self.available(action),
                ).pack(fill="x", pady=(4, 8))
        if me.get("deity"):
            d = me["deity"]
            label(
                pane,
                f"{card_name(d['card'])}   {d['atk']} / {d['hp']}",
                size=10,
                fg=GOLD,
                bold=True,
            ).pack(fill="x", pady=(8, 2))
        for title, key in [("黑暗之赐", "DARK_GIFT")]:
            action = s.actions[key]
            if self.available(action):
                button(pane, title, lambda a=action: self.act(a)).pack(fill="x", pady=(4, 0))

    def item_description(self, pane, item):
        name = ("★ " if item.get("golden") else "") + card_name(item)
        label(pane, name, size=13, bold=True, wraplength=272).pack(fill="x")
        detail = "    ".join(x for x in (stats(item), traits(item)) if x)
        if detail:
            label(pane, detail, size=9, fg=GOLD, wraplength=267).pack(fill="x", pady=(2, 3))
        if card_text(item):
            label(pane, card_text(item), fg=DIM, wraplength=272).pack(fill="x", pady=(2, 6))
        if item.get("attached"):
            text = "附加效果  " + "、".join(card_name(c) for c in item["attached"])
            label(pane, text, size=9, fg=MINT, wraplength=272).pack(fill="x", pady=(2, 4))

    def action_buttons(self, pane, entries, columns=2):
        if not entries:
            return
        grid = tk.Frame(pane, bg=PANEL)
        grid.pack(fill="x", pady=5)
        for i in range(columns):
            grid.columnconfigure(i, weight=1, uniform="action")
        for i, (text, action) in enumerate(entries):
            button(grid, text, lambda a=action: self.act(a), self.available(action)).grid(
                row=i // columns, column=i % columns, sticky="ew", padx=(0, 5), pady=2
            )

    def render_selected(self, pane, zone, i, item):
        s = self.session
        a = s.actions
        label(pane, f"{ZONES[zone]}   第 {i + 1} 位", fg=DIM).pack(fill="x", pady=(0, 5))
        self.item_description(pane, item)
        if zone == "shop":
            unit = "生命" if item.get("costs_health") else "金"
            self.action_buttons(pane, [(f"购买 · {item['price']} {unit}", a["BUY"] + i)], 1)
        elif zone == "board":
            entries = [("出售", a["SELL"] + i)]
            if item.get("activate_cost") is not None:
                entries.append((f"发动 · {item['activate_cost']} 金", a["ACTIVATE"] + i))
            self.action_buttons(pane, entries)
            moves = [
                (f"移动到 {j + 1}", a["MOVE"] + i * a["N_BOARD"] + j)
                for j in range(len(s.me["board"]))
            ]
            self.action_buttons(pane, [e for e in moves if self.available(e[1])])
        elif item.get("type") == "spell":
            self.action_buttons(pane, [("施放", a["PLAY"] + i * a["N_POS"])], 1)
        else:
            positions = [
                (f"打出至 {j + 1}", a["PLAY"] + i * a["N_POS"] + j) for j in range(a["N_POS"])
            ]
            magnets = [
                (f"磁化到 {j + 1}", a["MAGNETIZE"] + i * a["N_BOARD"] + j)
                for j in range(len(s.me["board"]))
            ]
            legal = [e for e in positions + magnets if self.available(e[1])]
            self.action_buttons(pane, legal)
            if not legal:
                label(pane, "当前无法打出。", fg=DIM).pack(fill="x")
        button(pane, "返回英雄与技能", self.clear_selection).pack(anchor="w", pady=(7, 0))

    def render_pending(self, pane, pending):
        s = self.session
        kind = pending["kind"]
        title = PENDING.get(kind, "完成当前选择")
        if kind == "timewarp":
            title += f"   {pending['chronum']} 时空币"
        label(pane, title, size=15, fg=MINT, bold=True).pack(fill="x", pady=(0, 5))
        if pending.get("source"):
            label(pane, card_name(pending["source"]), fg=DIM).pack(fill="x", pady=(0, 4))
        if kind == "target":
            label(pane, "点击高亮卡牌，或从列表选择。", size=9, fg=DIM).pack(fill="x")
            entries = []
            for i, loc in enumerate(s.locate_targets()):
                if loc is None:
                    text = f"目标 {i + 1}"
                else:
                    zone, j = loc
                    text = f"{ZONES[zone]} · {card_name(s.me[zone][j])}"
                if s.legal(s.choice(i)):
                    entries.append((text, s.choice(i)))
            self.action_buttons(pane, entries, 1)
        else:
            for i, item in enumerate(pending.get("options", [])):
                action = s.choice(i)
                chunk = tk.Frame(pane, bg=PANEL, highlightthickness=1, highlightbackground=EDGE)
                chunk.pack(fill="x", pady=4, padx=(0, 5))
                body = tk.Frame(chunk, bg=PANEL)
                body.pack(fill="x", padx=7, pady=6)
                if kind == "choose_one":
                    choice_text = card_text(item)
                    for delim in ("；或", "；或者", "; or ", "，或者", " 或者 "):
                        if delim in choice_text:
                            choice_text = choice_text.split(delim, 1)[i]
                            break
                    label(body, choice_text or card_name(item), fg=DIM, wraplength=263).pack(
                        fill="x"
                    )
                else:
                    self.item_description(body, item)
                power = item.get("hero_power")
                if power:
                    label(
                        body,
                        f"{item.get('armor', 0)} 护甲   {card_name(power)}",
                        fg=GOLD,
                        wraplength=260,
                    ).pack(fill="x")
                    label(body, card_text(power), size=9, fg=DIM, wraplength=263).pack(fill="x")
                if item.get("reward"):
                    label(body, f"奖励  {card_name(item['reward'])}", fg=GOLD).pack(fill="x")
                    label(body, card_text(item["reward"]), size=9, fg=DIM, wraplength=263).pack(
                        fill="x"
                    )
                title = f"选择 {i + 1}"
                if kind == "timewarp":
                    title = f"购买 · {item['chronum_cost']} 时空币"
                if kind == "trinket":
                    title = f"选择 · {item['cost']} 金"
                button(body, title, lambda a=action: self.act(a), self.available(action)).pack(
                    fill="x", pady=(4, 0)
                )
        entries = []
        if kind == "timewarp" and pending.get("leave") is not None:
            entries.append(("离开时空扭曲酒馆", s.choice(pending["leave"])))
        if self.available(s.actions["CANCEL"]):
            entries.append(("取消", s.actions["CANCEL"]))
        self.action_buttons(pane, entries, 1)

    def pick_card(self, zone, i):
        target = self.target_buttons.get((zone, i))
        if target is not None:
            self.act(target)
            return
        self.selected = (zone, i)
        self.inspector.to_top()
        self.render()

    def clear_selection(self):
        self.selected = None
        self.inspector.to_top()
        self.render()

    def act(self, action):
        try:
            old_replay = self.session.replay
            self.session.act(action)
            self.dirty = True
        except (RuntimeError, ValueError) as exc:
            self.session.update()
            messagebox.showerror("操作未完成", str(exc), parent=self.root)
        else:
            self.status.set(
                "战斗已结算，可查看上一战。"
                if self.session.replay != old_replay and self.session.replay
                else ""
            )
        self.selected = None
        self.inspector.to_top()
        self.render()

    def show_hint(self):
        s = self.session
        choice = s.hint()
        if not self.available(choice):
            self.status.set("当前没有可执行的建议。")
            return
        hint = s.engine.action_name(choice)
        actions = s.actions
        if actions["CHOOSE"] <= choice < actions["PLAY"]:
            i = choice - actions["CHOOSE"]
            pending = s.me["pending"] or {}
            items = pending.get("options", [])
            if i < len(items):
                msg = f"选择 {card_name(items[i])}"
            elif pending.get("kind") == "timewarp":
                msg = "离开时空扭曲酒馆"
            else:
                msg = f"选择第 {i + 1} 个目标"
        elif actions["BUY"] <= choice < actions["SELL"]:
            msg = f"购买 {card_name(s.me['shop'][choice - actions['BUY']])}"
        elif actions["PLAY"] <= choice < actions["MAGNETIZE"]:
            i, pos = divmod(choice - actions["PLAY"], actions["N_POS"])
            item = s.me["hand"][i]
            msg = (
                f"施放 {card_name(item)}"
                if item.get("type") == "spell"
                else f"将 {card_name(item)} 打出到第 {pos + 1} 位"
            )
        elif actions["MAGNETIZE"] <= choice < actions["MOVE"]:
            i, pos = divmod(choice - actions["MAGNETIZE"], actions["N_BOARD"])
            msg = f"将 {card_name(s.me['hand'][i])} 磁化到第 {pos + 1} 位"
        else:
            msg = {
                "EndTurn": "结束招募",
                "Freeze": "冻结或解冻",
                "Refresh": "刷新",
                "Upgrade": "升本",
            }.get(hint, hint)
        self.status.set(f"策略建议   {msg}")

    def open_replay(self):
        record = self.session.replay
        if record and record["frames"]:
            BattleReplay(self.root, record)

    def scout(self, opponent):
        window = tk.Toplevel(self.root, bg=BG)
        name = card_name(opponent["hero"])
        window.title(f"{name} · 上次见到的战团")
        label(window, f"{name}   第 {opponent['seen_turn']} 回合", size=16, bold=True).pack(
            fill="x", padx=14, pady=10
        )
        cards = tk.Frame(window, bg=BG)
        cards.pack(fill="x", padx=10, pady=(0, 12))
        for item in opponent["seen_board"]:
            card_tile(cards, item).pack(side="left", padx=3, fill="both", expand=True)

    def accept_replace(self):
        return not self.dirty or messagebox.askyesno(
            "离开本局", "这一局有未保存的进度。继续会关闭当前对局。", parent=self.root
        )

    def new_game(self):
        form = tk.Toplevel(self.root, bg=PANEL)
        form.title("新对局")
        form.transient(self.root)
        form.resizable(False, False)
        form.grab_set()
        box = tk.Frame(form, bg=PANEL)
        box.pack(padx=18, pady=16)
        label(box, "对手", bold=True).pack(fill="x", pady=(0, 3))
        enemy = tk.StringVar(value=OPPONENTS[self.session.opponents])
        ttk.Combobox(
            box, textvariable=enemy, values=list(OPPONENTS.values()), state="readonly", width=26
        ).pack(fill="x", pady=(0, 8))
        label(box, "随机种子（可留空）").pack(fill="x")
        seed = ttk.Entry(box, width=28)
        seed.pack(fill="x", pady=(0, 8))
        training = tk.BooleanVar(value=self.session.view["config"].get("hsrl_actions", False))
        tk.Checkbutton(
            box,
            text="启用 HSRL 训练动作限制",
            variable=training,
            fg=INK,
            bg=PANEL,
            activebackground=PANEL,
            activeforeground=INK,
            selectcolor=BG,
        ).pack(anchor="w")

        def start():
            try:
                raw = seed.get().strip()
                value = int(raw) if raw else None
                if value is not None and not 0 <= value < 2**64:
                    raise ValueError
            except ValueError:
                messagebox.showerror("种子无效", "请输入 0 到 2⁶⁴−1 的整数。", parent=form)
                return
            if not self.accept_replace():
                return
            name = next(k for k, v in OPPONENTS.items() if v == enemy.get())
            self.session = Session(self.engine, name, training.get(), value)
            form.destroy()
            self.dirty = False
            self.status.set("选择英雄开始对局。")
            self.market.to_top()
            self.clear_selection()

        button(box, "开始对局", start, primary=True).pack(fill="x", pady=(9, 0))

    def save(self):
        path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".json",
            initialfile="HSRL-对局.json",
            filetypes=[("HSRL 对局", "*.json")],
        )
        if path:
            try:
                self.session.save(Path(path))
            except OSError as exc:
                messagebox.showerror("保存失败", str(exc), parent=self.root)
            else:
                self.dirty = False
                self.status.set(f"已保存   {Path(path).name}")

    def load(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("HSRL 对局", "*.json")])
        if not path:
            return
        try:
            session = Session.load(self.engine, Path(path))
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            messagebox.showerror("读取失败", str(exc), parent=self.root)
            return
        if self.accept_replace():
            self.session = session
            self.dirty = False
            self.status.set(f"已读取   {Path(path).name}")
            self.market.to_top()
            self.clear_selection()

    def close(self):
        if self.accept_replace():
            self.root.destroy()


class BattleReplay:
    def __init__(self, parent, record):
        self.record = record
        self.frames = record["frames"]
        self.position = 0
        self.timer = None
        self.self_side = 0 if record["a"] == 0 else 1
        w = self.window = tk.Toplevel(parent, bg=BG)
        w.title(f"战斗回放 · 第 {record['turn']} 回合")
        w.geometry("1000x480")
        w.minsize(775, 395)
        w.protocol("WM_DELETE_WINDOW", self.close)
        header = tk.Frame(w, bg=BG)
        header.pack(fill="x", padx=16, pady=9)
        if record.get("truncated"):
            result = "引擎保护触发"
        elif record["winner"] == 2:
            result = "平局"
        elif record["winner"] == self.self_side:
            result = f"胜利 · 造成 {record['damage']} 点伤害"
        else:
            result = f"落败 · 承受 {record['damage']} 点伤害"
        label(header, f"第 {record['turn']} 回合     {result}", size=17, bold=True, fg=MINT).pack(
            side="left"
        )
        self.progress = label(header, "", fg=DIM)
        self.progress.pack(side="right")
        self.arena = tk.Frame(w, bg=BG)
        self.arena.pack(fill="x", padx=13)
        self.log = tk.Text(
            w,
            height=6,
            bg=PANEL,
            fg=INK,
            font=(FONT, 10),
            wrap="word",
            relief="flat",
            padx=8,
            pady=5,
            state="disabled",
        )
        self.log.pack(fill="both", expand=True, padx=15, pady=7)
        tools = tk.Frame(w, bg=BG)
        tools.pack(fill="x", padx=15, pady=(0, 8))
        for title, callback in [
            ("首帧", lambda: self.seek(0)),
            ("上一帧", lambda: self.seek(self.position - 1)),
            ("下一帧", lambda: self.seek(self.position + 1)),
            ("末帧", lambda: self.seek(len(self.frames) - 1)),
        ]:
            button(tools, title, callback).pack(side="left", padx=(0, 5))
        self.play_button = button(tools, "播放", self.toggle, primary=True)
        self.play_button.pack(side="right")
        self.render()

    def render(self):
        frame = self.frames[self.position]
        self.progress.configure(text=f"{self.position + 1} / {len(self.frames)} 帧")
        clear(self.arena)
        for side, name in [(1 - self.self_side, "对手"), (self.self_side, "我方")]:
            row = tk.Frame(self.arena, bg=BG)
            row.pack(fill="x", pady=2)
            label(row, name, fg=DIM).grid(row=0, column=0, sticky="w", padx=4)
            for i, item in enumerate(frame["boards"][side]):
                row.columnconfigure(i + 1, weight=1, uniform="replay")
                card_tile(row, item).grid(row=0, column=i + 1, sticky="nsew", padx=3)
        lines = frame.get("log", [])
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.insert("end", "\n".join(lines) if lines else "本帧无事件记录。")
        self.log.configure(state="disabled")

    def seek(self, index):
        self.pause()
        self.position = max(0, min(index, len(self.frames) - 1))
        self.render()

    def pause(self):
        if self.timer is not None:
            self.window.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text="播放")

    def tick(self):
        self.timer = None
        self.position += 1
        self.render()
        if self.position + 1 < len(self.frames):
            self.timer = self.window.after(550, self.tick)
        else:
            self.pause()

    def toggle(self):
        if self.timer is not None:
            self.pause()
        elif len(self.frames) > 1:
            if self.position + 1 == len(self.frames):
                self.position = 0
                self.render()
            self.play_button.configure(text="暂停")
            self.timer = self.window.after(550, self.tick)

    def close(self):
        self.pause()
        self.window.destroy()


def main():
    parser = argparse.ArgumentParser(description="HSRL 37.2 desktop practice table")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--check", action="store_true", help="verify startup and exit")
    args = parser.parse_args()
    root = tk.Tk()
    root.withdraw()
    try:
        engine = load_engine()
        PracticeTable(root, engine, seed=args.seed)
        if args.check:
            root.update_idletasks()
            print(f"HSRL Play OK | {engine.server_rules_version()} | {engine.build_info()[0]}")
            root.destroy()
            return 0
    except (ImportError, OSError, OverflowError, RuntimeError, ValueError) as exc:
        messagebox.showerror("HSRL 启动失败", str(exc), parent=root)
        root.destroy()
        return 1
    root.deiconify()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
