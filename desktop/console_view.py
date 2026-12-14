"""Windows session controls and a read-only view of local match receipts."""
import ctypes
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk

from match_history import matches, round_details

BG, CARD, INK, SUB = "#eff3f6", "#ffffff", "#172d39", "#465f69"
TEAL, LINE = "#046d67", "#d4dfe3"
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
        w.columnconfigure(0, weight=1)
        w.rowconfigure(1, weight=1)
        self.expanded = False
        self.history_dirty = False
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
        panel = tk.Frame(w, bg=CARD, padx=px(18), pady=px(14))
        panel.grid(row=0, column=0, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        panel.columnconfigure(1, minsize=px(118))
        header = tk.Frame(panel, bg=CARD)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        label(header, app.mode.get(), 13, bold=True).pack(side="left")
        self.history_button = button(header, "对局记录", self.toggle_history)
        self.history_button.pack(side="right")
        app.selectors = []
        for col, (caption, variable, choices, state) in enumerate((
                ("模型", app.model, models, "readonly"), ("局数", app.scope, ("单局", "3", "5", "10", "连续"), "normal"))):
            gap = (0, px(12)) if not col else 0
            label(panel, caption, 9, fg=SUB).grid(row=1, column=col, sticky="w", pady=(px(8), px(3)))
            combo = ttk.Combobox(panel, textvariable=variable, values=choices, state=state, width=9, font=(FONT, 10))
            combo.grid(row=2, column=col, sticky="ew", padx=gap)
            app.selectors.append(combo)
        info = tk.Frame(panel, bg="#edf5f3", padx=px(12), pady=px(8))
        info.grid(row=3, column=0, columnspan=2, sticky="ew", pady=px(14))
        self.status_label = label(info, "", 12, bg="#edf5f3", fg=TEAL, bold=True, textvariable=app.status)
        self.status_label.pack(fill="x")
        label(info, "", 9, bg="#edf5f3", fg=SUB, textvariable=app.detail).pack(fill="x")
        self.issue = None
        self.status_label.bind("<Button-1>", self.show_issue)
        buttons = tk.Frame(panel, bg=CARD)
        buttons.grid(row=4, column=0, columnspan=2, sticky="ew")
        app.start_button = button(buttons, "开始", app.start, primary=True)
        app.pause_button = button(buttons, "暂停", app.toggle)
        app.pause_button.bind("<space>", app.space)
        app.stop_button = button(buttons, "停止", app.halt)
        for i, btn in enumerate((app.start_button, app.pause_button, app.stop_button)):
            buttons.columnconfigure(i, weight=1, uniform="commands")
            btn.grid(row=0, column=i, sticky="ew", padx=(0, px(8) if i < 2 else 0))
            if i:
                btn.configure(state="disabled")
        self.history = history = tk.Frame(w, bg=CARD, padx=px(18), pady=px(12))
        history.columnconfigure(0, weight=1)
        history.rowconfigure(2, weight=1)
        title = tk.Frame(history, bg=CARD)
        title.grid(row=0, column=0, sticky="ew")
        label(title, "对局记录", 11, bold=True).pack(side="left")
        self.filter = tk.StringVar(value=ALL)
        self.filters = ttk.Combobox(title, state="readonly", textvariable=self.filter, width=19, font=(FONT, 9))
        self.filters.pack(side="right")
        self.filters.bind("<<ComboboxSelected>>", lambda _: self.render())
        self.accepted_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(title, text="仅看通过", variable=self.accepted_only,
                        command=self.render).pack(side="right", padx=px(6))
        pane, self.tree = table(history, (("date","时间",95), ("model","模型",155),
                                          ("turn","回合",48), ("place","名次",65),
                                          ("accepted","验收",62)), px, height=7)
        pane.grid(row=2, column=0, sticky="nsew")
        self.tree.bind("<Double-1>", lambda e: self.show_rounds() if self.tree.identify_row(e.y) else None)
        self.tree.bind("<Return>", lambda _: self.show_rounds())
        footer = tk.Frame(history, bg=CARD)
        footer.grid(row=3, column=0, sticky="ew", pady=(px(8), 0))
        self.note = tk.StringVar(value="正在读取本机记录…")
        label(footer, "", 9, fg=SUB, textvariable=self.note).pack(side="left")
        button(footer, "回合明细", self.show_rounds).pack(side="right")
        button(footer, "刷新", self.refresh).pack(side="right", padx=px(5))
        self.resize()

    def resize(self):
        w, px = self.win, self.px
        w.update_idletasks()
        width = min(px(540), w.winfo_screenwidth() - px(24))
        height = w.grid_slaves(row=0)[0].winfo_reqheight()
        w.minsize(width, height)
        extra = min(px(374), max(0, w.winfo_screenheight() - px(90) - height)) if self.expanded else 0
        w.geometry(f"{width}x{height+extra}")
        w.resizable(True, self.expanded)

    def toggle_history(self):
        self.expanded = not self.expanded
        if self.expanded:
            self.history.grid(row=1, column=0, sticky="nsew", pady=(self.px(2), 0))
            self.refresh()
        else:
            self.history.grid_remove()
        self.history_button.configure(text="收起记录" if self.expanded else "对局记录")
        self.resize()

    def set_issue(self, text=None):
        self.issue = text
        self.status_label.configure(fg="#a23420" if text else TEAL, cursor="hand2" if text else "")

    def show_issue(self, _event):
        if self.issue:
            from tkinter import messagebox
            messagebox.showerror("运行详情", self.issue, parent=self.win)

    def refresh(self):
        if not self.expanded:
            return
        if self.scanning:
            self.history_dirty = True
            return
        self.history_dirty = False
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
        if self.history_dirty:
            self.refresh()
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
        self.note.set(f"{n} 局已结算  ·  均名 {sum(places)/n:.2f}" if n else "暂无已知名次")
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
