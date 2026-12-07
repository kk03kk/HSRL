"""Windows session controls and a read-only view of local match receipts."""
import ctypes
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk

from match_history import matches, round_details

BG, CARD, INK, SUB = "#eff3f6", "#ffffff", "#172d39", "#465f69"
NAVY, TEAL, LINE = "#142f3b", "#046d67", "#d4dfe3"
FONT = "Microsoft YaHei UI"
ALL = "所有模型"


def enable_dpi():
    # Tk must create its first HWND in the correct awareness context.
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except AttributeError:
        ctypes.windll.user32.SetProcessDPIAware()


def label(parent, text, size=10, *, fg=INK, bg=CARD, bold=False, **kwargs):
    return tk.Label(parent, text=text, fg=fg, bg=bg, font=(FONT, size, "bold" if bold else "normal"),
                    anchor="w", **kwargs)


def button(parent, title, command, *, primary=False):
    return tk.Button(parent, text=title, command=command, font=(FONT, 10, "bold" if primary else "normal"),
                     relief="flat", bd=0, bg=TEAL if primary else "#e7eff0", fg="white" if primary else INK,
                     activebackground="#075950" if primary else "#d6e6e6",
                     activeforeground="white" if primary else INK, disabledforeground="#6e8285",
                     highlightthickness=0, cursor="hand2", padx=12, pady=5)


def table(parent, columns, px, *, height=10):
    frame = tk.Frame(parent, bg=CARD)
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    tree = ttk.Treeview(frame, show="headings", columns=[c[0] for c in columns],
                        height=height, selectmode="browse")
    for key, heading, width in columns:
        tree.heading(key, text=heading, anchor="w")
        tree.column(key, width=px(width), minwidth=px(38), stretch=True, anchor="w")
    tree.tag_configure("stripe", background="#f4f8f8")
    tree.tag_configure("first", foreground=TEAL)
    tree.grid(row=0, column=0, sticky="nsew")
    bar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    bar.grid(row=0, column=1, sticky="ns")
    tree.configure(yscrollcommand=bar.set)
    return frame, tree


class ConsoleView:
    def __init__(self, app, models, root):
        self.app = app
        self.win = w = app.window
        self.history_root = root
        self.rows = []
        self.shown = {}
        self.scans = SimpleQueue()
        self.scanning = False
        self.detail_window = None
        scale = w.winfo_fpixels("1i") / 96
        self.px = px = lambda size: round(size * scale)
        w.title("HSRL Desktop")
        w.configure(bg=BG)
        w.geometry(f"{min(px(1080), w.winfo_screenwidth()-px(32))}x{min(px(625), w.winfo_screenheight()-px(64))}")
        w.minsize(min(px(840), w.winfo_screenwidth()-px(24)), min(px(535), w.winfo_screenheight()-px(64)))
        w.columnconfigure(0, weight=1)
        w.rowconfigure(1, weight=1)
        style = ttk.Style(w)
        style.theme_use("clam")
        style.configure("TCombobox", padding=px(5), fieldbackground=CARD, foreground=INK,
                        bordercolor=LINE, arrowcolor=TEAL)
        style.map("TCombobox", fieldbackground=[("readonly", CARD)], foreground=[("readonly", INK)],
                  selectbackground=[("readonly", CARD)], selectforeground=[("readonly", INK)])
        w.option_add("*TCombobox*Listbox.font", (FONT, 10))
        style.configure("Treeview", font=(FONT, 10), rowheight=px(34), background=CARD, foreground=INK,
                        fieldbackground=CARD, borderwidth=0)
        style.configure("Treeview.Heading", font=(FONT, 9, "bold"), background="#e8eff1",
                        foreground=SUB, padding=px(6), borderwidth=0)
        style.map("Treeview", background=[("selected", "#c6e7e1")], foreground=[("selected", INK)])
        head = tk.Frame(w, bg=NAVY, padx=px(24), pady=px(16))
        head.grid(row=0, column=0, sticky="ew")
        label(head, "HSRL", 23, bg=NAVY, fg="#83dbcc", bold=True).pack(side="left")
        label(head, "实机控制台", 17, bg=NAVY, fg="white", bold=True).pack(side="left", padx=px(18))
        label(head, f"{app.mode.get()}   /   37.2", bg=NAVY, fg="#d0e2e4").pack(side="right")

        body = tk.Frame(w, bg=BG)
        body.grid(row=1, column=0, sticky="nsew", padx=px(18), pady=px(18))
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        def card(col):
            frame = tk.Frame(body, bg=CARD, padx=px(16), pady=px(14),
                             highlightthickness=1, highlightbackground=LINE)
            frame.grid(row=0, column=col, sticky="nsew", padx=(0, px(12) if col == 0 else 0))
            return frame
        controls = card(0)
        controls.configure(width=px(270))
        controls.pack_propagate(False)
        label(controls, "对局设置", 15, bold=True).pack(fill="x")
        app.selectors = []
        for caption, variable, choices, state in (
                ("推理模型", app.model, models, "readonly"), ("局数", app.scope, ("单局", "3", "5", "10", "连续"), "normal")):
            label(controls, caption, fg=SUB).pack(fill="x", pady=(px(12), px(4)))
            combo = ttk.Combobox(controls, textvariable=variable, values=choices, state=state, width=22, font=(FONT, 10))
            combo.pack(fill="x")
            app.selectors.append(combo)
        buttons = tk.Frame(controls, bg=CARD)
        buttons.pack(fill="x", pady=(px(16), px(12)))
        app.start_button = button(buttons, "开始", app.start, primary=True)
        app.pause_button = button(buttons, "暂停", app.toggle)
        app.pause_button.bind("<space>", app.space)
        app.stop_button = button(buttons, "停止", app.halt)
        for i, btn in enumerate((app.start_button, app.pause_button, app.stop_button)):
            btn.pack(side="left", fill="x", expand=True, padx=(0, px(4) if i < 2 else 0))
            if i:
                btn.configure(state="disabled")
        tk.Frame(controls, height=1, bg=LINE).pack(fill="x", pady=px(6))
        label(controls, "运行状态", fg=SUB).pack(fill="x", pady=(px(8), 0))
        for var, size, colour in ((app.status, 12, TEAL), (app.detail, 9, SUB)):
            field = label(controls, "", size, fg=colour, bold=var is app.status, textvariable=var,
                          justify="left", wraplength=px(235))
            field.pack(fill="x", pady=(px(5), 0))

        history = card(1)
        history.columnconfigure(0, weight=1)
        history.rowconfigure(2, weight=1)
        title = tk.Frame(history, bg=CARD)
        title.grid(row=0, column=0, sticky="ew")
        label(title, "实机记录", 15, bold=True).pack(side="left")
        self.filter = tk.StringVar(value=ALL)
        self.filters = ttk.Combobox(title, state="readonly", textvariable=self.filter, width=19, font=(FONT, 9))
        self.filters.pack(side="right")
        self.filters.bind("<<ComboboxSelected>>", lambda _: self.render())
        self.accepted_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(title, text="仅看无人验收通过", variable=self.accepted_only,
                        command=self.render).pack(side="right", padx=px(6))
        metrics = tk.Frame(history, bg=CARD)
        metrics.grid(row=1, column=0, sticky="ew", pady=(px(14), px(12)))
        self.metrics = []
        for column, title in enumerate(("已知名次", "平均名次", "前四率", "夺冠")):
            metrics.columnconfigure(column, weight=1, uniform="metric")
            tile = tk.Frame(metrics, bg="#edf5f3", padx=px(8), pady=px(4))
            tile.grid(row=0, column=column, sticky="ew", padx=(0, px(4) if column < 3 else 0))
            value = tk.StringVar(value="—")
            label(tile, "", 16, bg="#edf5f3", fg=TEAL, textvariable=value, bold=True).pack(fill="x")
            label(tile, title, 9, bg="#edf5f3", fg=SUB).pack(fill="x")
            self.metrics.append(value)
        pane, self.tree = table(history, (("date","开始时间",110), ("model","实机模型",160),
                                          ("turn","末回合",62), ("place","结算",77),
                                          ("accepted","无人验收",75)), px)
        pane.grid(row=2, column=0, sticky="nsew")
        self.tree.bind("<Double-1>", lambda e: self.show_rounds() if self.tree.identify_row(e.y) else None)
        self.tree.bind("<Return>", lambda _: self.show_rounds())
        footer = tk.Frame(history, bg=CARD)
        footer.grid(row=3, column=0, sticky="ew", pady=(px(8), 0))
        self.note = tk.StringVar(value="正在读取本机记录…")
        label(footer, "", 9, fg=SUB, textvariable=self.note).pack(side="left")
        button(footer, "回合明细", self.show_rounds).pack(side="right")
        button(footer, "刷新", self.refresh).pack(side="right", padx=px(5))
        self.refresh()

    def refresh(self):
        if self.scanning:
            return
        self.scanning = True
        def scan():
            try:
                self.scans.put(matches(self.history_root))
            except Exception as err:
                self.scans.put(str(err))
        Thread(target=scan, daemon=True).start()
        self.win.after(80, self.receive)

    def receive(self):
        try:
            result = self.scans.get_nowait()
        except Empty:
            self.win.after(100, self.receive)
            return
        self.scanning = False
        if isinstance(result, str):
            self.note.set("读取失败 · " + result)
            return
        self.rows = result
        names = sorted({r.model for r in result} | set(self.app.selectors[0]["values"]))
        self.filters.configure(values=(ALL, *names))
        self.render()

    def render(self):
        keep = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        self.shown = {}
        places = []
        for row in self.rows:
            if self.filter.get() not in (ALL, row.model) or (self.accepted_only.get() and row.accepted is not True):
                continue
            key = str(row.folder)
            place = "未结算" if not row.terminal else "名次未知"
            if row.placement is not None:
                places.append(row.placement)
                place = f"第 {row.placement} 名"
            tags = (("stripe",) if len(self.shown) % 2 else ()) + (("first",) if row.placement == 1 else ())
            acceptance = {True: "通过", False: "未通过", None: "无结论"}[row.accepted]
            self.tree.insert("", "end", iid=key, values=(row.date, row.model, row.last_turn or "—", place, acceptance), tags=tags)
            self.shown[key] = row
        n = len(places)
        data = (str(n), f"{sum(places)/n:.2f}" if n else "—",
                f"{sum(x<=4 for x in places)/n:.0%}" if n else "—", str(places.count(1)))
        for var, text in zip(self.metrics, data):
            var.set(text)
        self.note.set(f"{len(self.shown)} 条实机记录")
        key = next((k for k in keep if k in self.shown), next(iter(self.shown), None))
        if key:
            self.tree.selection_set(key)
            self.tree.focus(key)

    def show_rounds(self):
        selection = self.tree.selection()
        if not selection or selection[0] not in self.shown:
            return
        match = self.shown[selection[0]]
        if self.detail_window and self.detail_window.winfo_exists():
            self.detail_window.destroy()
        w = self.detail_window = tk.Toplevel(self.win)
        w.title(f"回合明细 · {match.model}")
        w.transient(self.win)
        w.configure(bg=CARD, padx=self.px(18), pady=self.px(14))
        w.columnconfigure(0, weight=1)
        w.rowconfigure(1, weight=1)
        label(w, f"{match.date}   /   {match.model}", 13, bold=True).grid(row=0, column=0, sticky="w", pady=(0, self.px(12)))
        pane, tree = table(w, (("turn","回合",52), ("tier","酒馆",55), ("decisions","决策数",64),
                               ("outcome","战斗",60), ("damage","实收伤害",85), ("hp","跨回合生命差",108)), self.px)
        pane.grid(row=1, column=0, sticky="nsew")
        status = tk.StringVar(value="正在读取本局回执…")
        label(w, "", 9, textvariable=status, fg=SUB, wraplength=self.px(485), justify="left").grid(row=2, column=0, sticky="ew", pady=(self.px(10),0))
        stop = Event()
        w.bind("<Destroy>", lambda e: stop.set() if e.widget == w else None)
        result = SimpleQueue()
        def load():
            try:
                result.put(round_details(match, stop))
            except Exception as err:
                result.put(str(err))
        def finish():
            try:
                rows = result.get_nowait()
            except Empty:
                w.after(100, finish)
                return
            if isinstance(rows, str):
                status.set("读取失败 · " + rows)
                return
            for t, row in sorted(rows.items()):
                hp = row.get("hp_change")
                tree.insert("", "end", values=(t, row.get("tier","—"), row.get("decisions","—"),
                            row.get("outcome","—"), row.get("damage","—"), f"{hp:+d}" if hp is not None else "—"))
            status.set("— 表示缺少可核实的记录。生命差取相邻招募回合的生命值，不含护甲。"
                       if rows else "这段实机记录没有可用的回合明细。")
        Thread(target=load, daemon=True).start()
        w.after(100, finish)
