"""2048 AI Studio 2.0 — Tkinter console.

Run:
    python main.py
"""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox, ttk

import numpy as np

try:
    import core
except ImportError as exc:  # pragma: no cover - depends on the compiled extension
    raise SystemExit(
        "未找到 core 扩展，请先运行：python setup.py build_ext --inplace"
    ) from exc

if not hasattr(core, "Trainer"):
    raise SystemExit(
        "core 扩展版本过旧，请重新运行：python setup.py build_ext --inplace"
    )

import model_io
from config import is_standard_patterns, patterns_for
from game_ui import run_game
from theme import (
    ACCENT,
    ACCENT_HOVER,
    ACCENT_TEXT,
    APP_VERSION,
    BG,
    BORDER,
    CARD,
    CARD_ALT,
    CARD_HOVER,
    FAINT,
    FONT_CANDIDATES,
    GOLD,
    GREEN,
    MONO_CANDIDATES,
    MUTED,
    RED,
    SIDEBAR,
    TEXT,
)

PAGES = {
    "auto": (
        "自动游玩",
        "让 AI 自动下棋，观察不同搜索深度下的走子质量。",
    ),
    "human": (
        "人类游玩",
        "方向键或 WASD 操作，H 键随时查看 AI 建议。",
    ),
    "fill": (
        "手动填充",
        "自己摆放新方块，让 AI 只负责每一步移动。",
    ),
    "train": (
        "模型训练",
        "C++ 多线程自我对弈，实时查看分数与最大方块。",
    ),
}


def _pick_family(root: tk.Tk, candidates: tuple[str, ...]) -> str:
    available = set(tkfont.families(root))
    for name in candidates:
        if name in available:
            return name
    return tkfont.nametofont("TkDefaultFont").actual("family")


class SegmentedControl(tk.Frame):
    """A flat, button-based segmented selector."""

    def __init__(
        self,
        master,
        options,
        variable,
        font_family: str,
        command=None,
    ):
        super().__init__(master, bg=CARD)
        self.variable = variable
        self.command = command
        self.buttons: dict[object, tk.Button] = {}
        for value, label in options:
            button = tk.Button(
                self,
                text=label,
                command=lambda v=value: self._select(v),
                font=(font_family, 9, "bold"),
                relief="flat",
                bd=0,
                highlightthickness=0,
                cursor="hand2",
                padx=10,
                pady=6,
            )
            button.pack(side=tk.LEFT, padx=(0, 4))
            self.buttons[value] = button
        self.variable.trace_add("write", lambda *_: self._refresh())
        self._refresh()

    def _select(self, value) -> None:
        self.variable.set(value)
        if self.command is not None:
            self.command()

    def _refresh(self) -> None:
        current = self.variable.get()
        for value, button in self.buttons.items():
            active = current == value
            button.configure(
                bg=ACCENT if active else CARD_ALT,
                fg=ACCENT_TEXT if active else MUTED,
                activebackground=ACCENT_HOVER if active else CARD_HOVER,
                activeforeground=ACCENT_TEXT if active else TEXT,
            )


class MainApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"2048 AI Studio v{APP_VERSION}")
        self.root.geometry("1120x760")
        self.root.minsize(1000, 700)
        self.root.configure(bg=BG)

        self.font_family = _pick_family(root, FONT_CANDIDATES)
        self.mono_family = _pick_family(root, MONO_CANDIDATES)
        self.root.option_add("*tearOff", False)

        self.is_training = False
        self.stop_event = threading.Event()
        self.training_thread: threading.Thread | None = None
        self._ui_queue: queue.Queue = queue.Queue()
        self.current_page = ""
        self.pages: dict[str, tk.Frame] = {}
        self.nav_items: dict[str, tuple[tk.Frame, tk.Button]] = {}
        self.game_widgets: dict[str, dict] = {}
        self.model_combos: list[ttk.Combobox] = []

        self._setup_styles()
        self._build_shell()
        self._build_sidebar()
        self._build_header()
        self._build_pages()
        self.refresh_models()
        self.show_page("auto")

        self.root.bind("<Control-Key-1>", lambda _e: self.show_page("auto"))
        self.root.bind("<Control-Key-2>", lambda _e: self.show_page("human"))
        self.root.bind("<Control-Key-3>", lambda _e: self.show_page("fill"))
        self.root.bind("<Control-Key-4>", lambda _e: self.show_page("train"))
        self.root.bind("<F5>", lambda _e: self.refresh_models())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_job = self.root.after(100, self._poll_ui_queue)

    # ------------------------------------------------------------------
    # Theme and shell
    # ------------------------------------------------------------------
    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        family = self.font_family
        style.configure(
            "TLabel", background=BG, foreground=TEXT, font=(family, 10)
        )
        style.configure(
            "Muted.TLabel", background=BG, foreground=MUTED, font=(family, 10)
        )
        style.configure(
            "Card.TLabel", background=CARD, foreground=TEXT, font=(family, 10)
        )
        style.configure(
            "CardMuted.TLabel", background=CARD, foreground=MUTED, font=(family, 10)
        )
        style.configure(
            "CardH2.TLabel", background=CARD, foreground=TEXT,
            font=(family, 17, "bold"),
        )
        style.configure(
            "CardEyebrow.TLabel", background=CARD, foreground=ACCENT,
            font=(family, 8, "bold"),
        )

        style.configure(
            "TButton", background=CARD_ALT, foreground=TEXT,
            font=(family, 10), padding=(12, 8), borderwidth=0,
        )
        style.map(
            "TButton",
            background=[("active", CARD_HOVER), ("disabled", CARD)],
            foreground=[("disabled", FAINT)],
        )
        style.configure(
            "Accent.TButton", background=ACCENT, foreground=ACCENT_TEXT,
            font=(family, 11, "bold"), padding=(18, 11), borderwidth=0,
        )
        style.map(
            "Accent.TButton",
            background=[("active", ACCENT_HOVER), ("disabled", "#3a2a1e")],
            foreground=[("disabled", MUTED)],
        )
        style.configure(
            "Ghost.TButton", background=CARD_ALT, foreground=TEXT,
            font=(family, 9), padding=(10, 7), borderwidth=0,
        )
        style.map(
            "Ghost.TButton",
            background=[("active", CARD_HOVER), ("disabled", CARD)],
            foreground=[("disabled", FAINT)],
        )
        style.configure(
            "Danger.TButton", background="#2a1a1e", foreground=RED,
            font=(family, 9, "bold"), padding=(10, 8), borderwidth=0,
        )
        style.map(
            "Danger.TButton",
            background=[("active", "#3a2026"), ("disabled", CARD)],
            foreground=[("disabled", FAINT)],
        )

        style.configure(
            "TCombobox",
            fieldbackground=CARD_ALT, background=CARD_ALT, foreground=TEXT,
            arrowcolor=MUTED, bordercolor=BORDER, lightcolor=CARD_ALT,
            darkcolor=CARD_ALT, padding=8, font=(family, 10),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", CARD_ALT)],
            foreground=[("readonly", TEXT)],
            selectbackground=[("readonly", CARD_ALT)],
            selectforeground=[("readonly", TEXT)],
            background=[("active", CARD_HOVER)],
        )
        style.configure(
            "TEntry", fieldbackground=CARD_ALT, foreground=TEXT,
            bordercolor=BORDER, lightcolor=CARD_ALT, darkcolor=CARD_ALT,
            padding=8, font=(family, 10),
        )
        style.configure(
            "TSpinbox", fieldbackground=CARD_ALT, background=CARD_ALT,
            foreground=TEXT, bordercolor=BORDER, lightcolor=CARD_ALT,
            darkcolor=CARD_ALT, padding=7, font=(family, 10),
        )
        style.configure(
            "Card.TCheckbutton", background=CARD, foreground=TEXT,
            font=(family, 10), focuscolor=CARD,
            indicatorbackground=CARD_ALT, indicatorforeground=ACCENT,
            upperbordercolor=BORDER, lowerbordercolor=BORDER,
        )
        style.map(
            "Card.TCheckbutton",
            background=[("active", CARD)],
            foreground=[("active", TEXT)],
        )
        style.configure(
            "Horizontal.TProgressbar",
            troughcolor=CARD_ALT, background=ACCENT, bordercolor=CARD_ALT,
            lightcolor=ACCENT, darkcolor=ACCENT, thickness=8,
        )
        style.configure(
            "Vertical.TScrollbar",
            background=CARD_ALT, troughcolor=BG, bordercolor=BG,
            arrowcolor=MUTED,
        )

    def _build_shell(self) -> None:
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill=tk.BOTH, expand=True)

        self.sidebar = tk.Frame(shell, bg=SIDEBAR, width=232)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)

        self.main = tk.Frame(shell, bg=BG)
        self.main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def _build_sidebar(self) -> None:
        brand = tk.Frame(self.sidebar, bg=SIDEBAR)
        brand.pack(fill=tk.X, padx=20, pady=(24, 28))

        logo = tk.Frame(brand, bg=ACCENT, width=48, height=48)
        logo.pack(side=tk.LEFT)
        logo.pack_propagate(False)
        tk.Label(
            logo, text="2048", bg=ACCENT, fg=ACCENT_TEXT,
            font=(self.font_family, 11, "bold"),
        ).pack(expand=True)

        brand_text = tk.Frame(brand, bg=SIDEBAR)
        brand_text.pack(side=tk.LEFT, padx=(12, 0))
        tk.Label(
            brand_text, text="AI Studio", bg=SIDEBAR, fg=TEXT,
            font=(self.font_family, 16, "bold"),
        ).pack(anchor="w")
        tk.Label(
            brand_text, text=f"v{APP_VERSION}", bg=SIDEBAR, fg=MUTED,
            font=(self.font_family, 9),
        ).pack(anchor="w")

        tk.Label(
            self.sidebar, text="工作区", bg=SIDEBAR, fg=FAINT,
            font=(self.font_family, 8, "bold"),
        ).pack(anchor="w", padx=24, pady=(0, 8))

        for key, label in (
            ("auto", "自动游玩"),
            ("human", "人类游玩"),
            ("fill", "手动填充"),
            ("train", "模型训练"),
        ):
            item = tk.Frame(self.sidebar, bg=SIDEBAR)
            item.pack(fill=tk.X, padx=12, pady=2)
            bar = tk.Frame(item, bg=SIDEBAR, width=3)
            bar.pack(side=tk.LEFT, fill=tk.Y)
            button = tk.Button(
                item,
                text=f"   {label}",
                anchor="w",
                command=lambda k=key: self.show_page(k),
                font=(self.font_family, 11),
                bg=SIDEBAR,
                fg=MUTED,
                activebackground=CARD,
                activeforeground=TEXT,
                relief="flat",
                bd=0,
                highlightthickness=0,
                cursor="hand2",
                padx=10,
                pady=10,
            )
            button.pack(side=tk.LEFT, fill=tk.X, expand=True)
            button.bind(
                "<Enter>", lambda _e, k=key: self._hover_nav(k, True)
            )
            button.bind(
                "<Leave>", lambda _e, k=key: self._hover_nav(k, False)
            )
            self.nav_items[key] = (bar, button)

        bottom = tk.Frame(self.sidebar, bg=SIDEBAR)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=16, pady=16)

        card = tk.Frame(
            bottom, bg=CARD, highlightbackground=BORDER, highlightthickness=1
        )
        card.pack(fill=tk.X)
        tk.Label(
            card, text="快捷操作", bg=CARD, fg=ACCENT,
            font=(self.font_family, 9, "bold"),
        ).pack(anchor="w", padx=14, pady=(12, 4))
        for text in ("Ctrl 1-4   切换页面", "F5         刷新模型", "Esc        退出游戏"):
            tk.Label(
                card, text=text, bg=CARD, fg=MUTED,
                font=(self.font_family, 8), anchor="w",
            ).pack(fill=tk.X, padx=14, pady=2)
        self.sidebar_model_var = tk.StringVar(value="models/  ·  0 个模型")
        tk.Label(
            card, textvariable=self.sidebar_model_var, bg=CARD, fg=FAINT,
            font=(self.font_family, 8), anchor="w",
        ).pack(fill=tk.X, padx=14, pady=(8, 12))

    def _build_header(self) -> None:
        header = tk.Frame(self.main, bg=BG)
        header.pack(fill=tk.X, padx=32, pady=(24, 8))

        left = tk.Frame(header, bg=BG)
        left.pack(side=tk.LEFT)
        self.page_title_var = tk.StringVar()
        self.page_subtitle_var = tk.StringVar()
        tk.Label(
            left, textvariable=self.page_title_var, bg=BG, fg=TEXT,
            font=(self.font_family, 25, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left, textvariable=self.page_subtitle_var, bg=BG, fg=MUTED,
            font=(self.font_family, 10),
        ).pack(anchor="w", pady=(4, 0))

        right = tk.Frame(header, bg=BG)
        right.pack(side=tk.RIGHT)
        version, _ = self._pill(right, f"v{APP_VERSION}", MUTED, CARD)
        version.pack(side=tk.LEFT, padx=(0, 10))

        status = tk.Frame(right, bg=BG)
        status.pack(side=tk.LEFT)
        self.status_dot = tk.Label(
            status, text="●", bg=BG, fg=GREEN, font=(self.font_family, 10)
        )
        self.status_dot.pack(side=tk.LEFT, padx=(0, 5))
        self.status_text = tk.Label(
            status, text="就绪", bg=BG, fg=MUTED,
            font=(self.font_family, 9),
        )
        self.status_text.pack(side=tk.LEFT)

        self.content = tk.Frame(self.main, bg=BG)
        self.content.pack(fill=tk.BOTH, expand=True, padx=32, pady=(8, 24))

    def _pill(self, parent, text: str, fg: str, bg: str):
        outer = tk.Frame(parent, bg=BORDER)
        label = tk.Label(
            outer, text=text, bg=bg, fg=fg,
            font=(self.font_family, 9, "bold"), padx=10, pady=5,
        )
        label.pack(padx=1, pady=1)
        return outer, label

    def _card(self, parent) -> tk.Frame:
        return tk.Frame(
            parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1
        )

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------
    def _build_pages(self) -> None:
        self.pages["auto"] = self._build_game_page(
            "auto",
            "auto",
            "自动游玩",
            "AI 会连续选择最佳动作，直到棋盘无法移动。",
            (
                "适合观察模型棋力与搜索速度。",
                "深度 4/5 会启用置换表，棋力更强但更慢。",
                "运行时可随时暂停、重开或退出。",
            ),
            (
                ("Space", "暂停 / 继续"),
                ("R", "重开一局"),
                ("Esc", "退出游戏窗口"),
            ),
        )
        self.pages["human"] = self._build_game_page(
            "human",
            "human",
            "人类游玩",
            "你负责操作，AI 在旁边给出提示。",
            (
                "方向键或 WASD 移动方块。",
                "按 H 开关 AI 提示，提示会显示推荐方向。",
                "提示由当前搜索深度决定。",
            ),
            (
                ("方向键 / WASD", "移动"),
                ("H", "开关 AI 提示"),
                ("R", "重开一局"),
            ),
        )
        self.pages["fill"] = self._build_game_page(
            "fill",
            "fill",
            "手动填充",
            "你决定新方块的位置和数值，AI 只负责移动。",
            (
                "左键在空格放 2，右键放 4。",
                "放好后 AI 自动走一步。",
                "适合构造特定局面做实验。",
            ),
            (
                ("左键", "放置 2"),
                ("右键", "放置 4"),
                ("R", "重开一局"),
            ),
        )
        self.pages["train"] = self._build_train_page()

    def _build_game_page(
        self,
        key: str,
        mode: str,
        title: str,
        description: str,
        bullets: tuple[str, ...],
        controls: tuple[tuple[str, str], ...],
    ) -> tk.Frame:
        page = tk.Frame(self.content, bg=BG)
        page.grid_columnconfigure(0, weight=3, uniform="game")
        page.grid_columnconfigure(1, weight=2, uniform="game")
        page.grid_rowconfigure(0, weight=1)

        left = self._card(page)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = self._card(page)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        body = tk.Frame(left, bg=CARD)
        body.pack(fill=tk.BOTH, expand=True, padx=22, pady=22)

        tk.Label(
            body, text="MODEL & SEARCH", bg=CARD, fg=ACCENT,
            font=(self.font_family, 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            body, text=title, bg=CARD, fg=TEXT,
            font=(self.font_family, 20, "bold"),
        ).pack(anchor="w", pady=(4, 4))
        tk.Label(
            body, text=description, bg=CARD, fg=MUTED,
            font=(self.font_family, 10), wraplength=470, justify=tk.LEFT,
        ).pack(anchor="w")

        tk.Label(
            body, text="模型文件", bg=CARD, fg=TEXT,
            font=(self.font_family, 9, "bold"),
        ).pack(anchor="w", pady=(22, 6))
        model_row = tk.Frame(body, bg=CARD)
        model_row.pack(fill=tk.X)
        combo = ttk.Combobox(model_row, state="readonly", font=(self.font_family, 10))
        combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(
            model_row, text="刷新", style="Ghost.TButton",
            command=self.refresh_models,
        ).pack(side=tk.LEFT, padx=(8, 0))
        self.model_combos.append(combo)

        tk.Label(
            body, text="思考深度", bg=CARD, fg=TEXT,
            font=(self.font_family, 9, "bold"),
        ).pack(anchor="w", pady=(20, 8))
        depth_var = tk.IntVar(value=2)
        depth_control = SegmentedControl(
            body,
            ((1, "1 极快"), (2, "2 默认"), (3, "3 更强"),
             (4, "4 深层"), (5, "5 最深")),
            depth_var,
            self.font_family,
        )
        depth_control.pack(anchor="w")
        tk.Label(
            body,
            text="深度 4/5 使用精确置换表；搜索越深，棋力越强。",
            bg=CARD, fg=FAINT, font=(self.font_family, 8),
        ).pack(anchor="w", pady=(8, 0))

        show_var = tk.BooleanVar(value=True)
        if mode != "fill":
            text = "显示 AI 提示" if mode == "human" else "显示 AI 最新操作"
            ttk.Checkbutton(
                body, text=text, variable=show_var,
                style="Card.TCheckbutton",
            ).pack(anchor="w", pady=(18, 0))

        ttk.Button(
            body,
            text=f"启动 · {title}",
            style="Accent.TButton",
            command=lambda: self.start_game(
                mode,
                self.game_widgets[key]["model"].get(),
                self.game_widgets[key]["depth"].get(),
                self.game_widgets[key]["show"].get(),
            ),
        ).pack(fill=tk.X, pady=(24, 0))
        tk.Label(
            body, text="启动后主窗口会隐藏，关闭游戏窗口即可返回。",
            bg=CARD, fg=FAINT, font=(self.font_family, 8),
        ).pack(anchor="w", pady=(10, 0))

        right_body = tk.Frame(right, bg=CARD)
        right_body.pack(fill=tk.BOTH, expand=True, padx=22, pady=22)
        tk.Label(
            right_body, text="GUIDE", bg=CARD, fg=ACCENT,
            font=(self.font_family, 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            right_body, text="玩法说明", bg=CARD, fg=TEXT,
            font=(self.font_family, 18, "bold"),
        ).pack(anchor="w", pady=(4, 12))
        for text in bullets:
            self._bullet(right_body, text)

        tk.Frame(right_body, bg=BORDER, height=1).pack(
            fill=tk.X, pady=(18, 14)
        )
        tk.Label(
            right_body, text="操作", bg=CARD, fg=MUTED,
            font=(self.font_family, 9, "bold"),
        ).pack(anchor="w", pady=(0, 8))
        for key_text, label in controls:
            row = tk.Frame(right_body, bg=CARD)
            row.pack(fill=tk.X, pady=4)
            key = tk.Label(
                row, text=key_text, bg=CARD_ALT, fg=TEXT,
                font=(self.font_family, 8, "bold"), padx=8, pady=4,
            )
            key.pack(side=tk.LEFT)
            tk.Label(
                row, text=label, bg=CARD, fg=MUTED,
                font=(self.font_family, 9),
            ).pack(side=tk.LEFT, padx=(10, 0))

        self.game_widgets[key] = {
            "model": combo,
            "depth": depth_var,
            "show": show_var,
            "depth_control": depth_control,
        }
        return page

    def _bullet(self, parent, text: str) -> None:
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill=tk.X, pady=5)
        dot = tk.Frame(row, bg=ACCENT, width=5, height=5)
        dot.pack(side=tk.LEFT, padx=(0, 10), pady=6)
        tk.Label(
            row, text=text, bg=CARD, fg=TEXT, font=(self.font_family, 9),
            wraplength=300, justify=tk.LEFT,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

    def _build_train_page(self) -> tk.Frame:
        page = tk.Frame(self.content, bg=BG)
        page.grid_columnconfigure(0, weight=3, uniform="train")
        page.grid_columnconfigure(1, weight=2, uniform="train")
        page.grid_rowconfigure(1, weight=1)

        stats = tk.Frame(page, bg=BG)
        stats.grid(row=0, column=0, columnspan=2, sticky="ew")
        for column in range(4):
            stats.grid_columnconfigure(column, weight=1)

        self.train_episodes_var = tk.StringVar(value="0")
        self.train_avg_var = tk.StringVar(value="—")
        self.train_max_var = tk.StringVar(value="—")
        self.train_progress_var = tk.StringVar(value="0.0%")
        self._stat_card(stats, 0, "EPISODES", "训练局数", self.train_episodes_var)
        self._stat_card(stats, 1, "AVG SCORE", "近期均分", self.train_avg_var)
        self._stat_card(stats, 2, "MAX TILE", "最大方块", self.train_max_var)
        self._stat_card(stats, 3, "PROGRESS", "进度", self.train_progress_var)

        self.progress_var = tk.DoubleVar(value=0.0)
        progress = ttk.Progressbar(
            stats, variable=self.progress_var, maximum=100.0,
            style="Horizontal.TProgressbar",
        )
        progress.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(10, 0))

        config = self._card(page)
        config.grid(row=1, column=0, sticky="nsew", padx=(0, 10), pady=(16, 0))
        log_card = self._card(page)
        log_card.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=(16, 0))

        body = tk.Frame(config, bg=CARD)
        body.pack(fill=tk.BOTH, expand=True, padx=22, pady=22)
        tk.Label(
            body, text="TRAINING", bg=CARD, fg=ACCENT,
            font=(self.font_family, 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            body, text="训练配置", bg=CARD, fg=TEXT,
            font=(self.font_family, 20, "bold"),
        ).pack(anchor="w", pady=(4, 4))
        tk.Label(
            body, text="后台线程训练，权重常驻 C++；每 50 万局自动保存。",
            bg=CARD, fg=MUTED, font=(self.font_family, 9),
            wraplength=460, justify=tk.LEFT,
        ).pack(anchor="w")

        tk.Label(
            body, text="初始模型", bg=CARD, fg=TEXT,
            font=(self.font_family, 9, "bold"),
        ).pack(anchor="w", pady=(18, 6))
        model_row = tk.Frame(body, bg=CARD)
        model_row.pack(fill=tk.X)
        self.train_model_cb = ttk.Combobox(
            model_row, state="readonly", font=(self.font_family, 10)
        )
        self.train_model_cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.model_combos.append(self.train_model_cb)
        ttk.Button(
            model_row, text="刷新", style="Ghost.TButton",
            command=self.refresh_models,
        ).pack(side=tk.LEFT, padx=(8, 0))

        tk.Label(
            body, text="网格结构", bg=CARD, fg=TEXT,
            font=(self.font_family, 9, "bold"),
        ).pack(anchor="w", pady=(16, 8))
        self.tuple_var = tk.IntVar(value=5)
        self.tuple_control = SegmentedControl(
            body,
            ((5, "5-tuple · 12 表"), (6, "6-tuple · 12 表")),
            self.tuple_var,
            self.font_family,
        )
        self.tuple_control.pack(anchor="w")

        fields = tk.Frame(body, bg=CARD)
        fields.pack(fill=tk.X, pady=(16, 0))
        for column in range(3):
            fields.grid_columnconfigure(column, weight=1)

        self.cores_var = tk.IntVar(value=4)
        self.total_ep_var = tk.IntVar(value=1_000_000)
        self.batch_var = tk.IntVar(value=1_000)
        self._field(fields, 0, "CPU 核心", self.cores_var, 1, 32, 5)
        self._field(fields, 1, "本轮局数", self.total_ep_var, 1, 100_000_000, 12)
        self._field(fields, 2, "批次局数", self.batch_var, 1, 1_000_000, 10)

        self.hogwild_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            body, text="Hogwild 共享权重（省内存）", variable=self.hogwild_var,
            style="Card.TCheckbutton",
        ).pack(anchor="w", pady=(16, 0))

        actions = tk.Frame(body, bg=CARD)
        actions.pack(fill=tk.X, pady=(22, 0))
        self.btn_train_start = ttk.Button(
            actions, text="开始训练", style="Accent.TButton",
            command=self.start_training,
        )
        self.btn_train_start.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.btn_train_stop = ttk.Button(
            actions, text="停止", style="Danger.TButton",
            command=self.stop_training, state=tk.DISABLED,
        )
        self.btn_train_stop.pack(side=tk.LEFT, padx=(10, 0))

        log_body = tk.Frame(log_card, bg=CARD)
        log_body.pack(fill=tk.BOTH, expand=True, padx=22, pady=22)
        header = tk.Frame(log_body, bg=CARD)
        header.pack(fill=tk.X)
        tk.Label(
            header, text="训练日志", bg=CARD, fg=TEXT,
            font=(self.font_family, 18, "bold"),
        ).pack(side=tk.LEFT)
        self.train_log_status = tk.Label(
            header, text="IDLE", bg=CARD, fg=FAINT,
            font=(self.font_family, 8, "bold"),
        )
        self.train_log_status.pack(side=tk.RIGHT)

        text_frame = tk.Frame(log_body, bg=CARD)
        text_frame.pack(fill=tk.BOTH, expand=True, pady=(14, 0))
        scrollbar = ttk.Scrollbar(
            text_frame, orient=tk.VERTICAL, style="Vertical.TScrollbar"
        )
        self.log_text = tk.Text(
            text_frame,
            bg="#08111e",
            fg="#cbd5e1",
            insertbackground=TEXT,
            selectbackground=CARD_HOVER,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=(self.mono_family, 9),
            wrap="word",
            yscrollcommand=scrollbar.set,
        )
        scrollbar.config(command=self.log_text.yview)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        for name, color in (
            ("info", MUTED), ("success", GREEN),
            ("error", RED), ("accent", ACCENT),
        ):
            self.log_text.tag_configure(name, foreground=color)
        self.log_text.configure(state=tk.DISABLED)
        return page

    def _stat_card(
        self, parent, column: int, eyebrow: str, label: str, variable
    ) -> None:
        card = tk.Frame(
            parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1
        )
        card.grid(
            row=0, column=column, sticky="ew",
            padx=(0 if column == 0 else 8, 0),
        )
        inner = tk.Frame(card, bg=CARD)
        inner.pack(fill=tk.X, padx=16, pady=13)
        tk.Label(
            inner, text=eyebrow, bg=CARD, fg=ACCENT,
            font=(self.font_family, 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            inner, text=label, bg=CARD, fg=MUTED,
            font=(self.font_family, 8),
        ).pack(anchor="w", pady=(2, 2))
        tk.Label(
            inner, textvariable=variable, bg=CARD, fg=TEXT,
            font=(self.font_family, 18, "bold"),
        ).pack(anchor="w")

    def _field(
        self, parent, column: int, label: str, variable,
        minimum: int, maximum: int, width: int,
    ) -> None:
        box = tk.Frame(parent, bg=CARD)
        box.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 10, 0))
        tk.Label(
            box, text=label, bg=CARD, fg=MUTED,
            font=(self.font_family, 8),
        ).pack(anchor="w", pady=(0, 4))
        ttk.Spinbox(
            box, from_=minimum, to=maximum, textvariable=variable,
            width=width, font=(self.font_family, 10),
        ).pack(fill=tk.X)

    # ------------------------------------------------------------------
    # Navigation and shared actions
    # ------------------------------------------------------------------
    def show_page(self, key: str) -> None:
        if key not in self.pages:
            return
        for page in self.pages.values():
            page.pack_forget()
        self.pages[key].pack(fill=tk.BOTH, expand=True)
        self.current_page = key
        title, subtitle = PAGES[key]
        self.page_title_var.set(title)
        self.page_subtitle_var.set(subtitle)
        for name, (bar, button) in self.nav_items.items():
            active = name == key
            bar.configure(bg=ACCENT if active else SIDEBAR)
            button.configure(
                bg=CARD if active else SIDEBAR,
                fg=TEXT if active else MUTED,
                activebackground=CARD,
                activeforeground=TEXT,
            )

    def _hover_nav(self, key: str, entering: bool) -> None:
        if key == self.current_page:
            return
        bar, button = self.nav_items[key]
        button.configure(
            bg=CARD if entering else SIDEBAR,
            fg=TEXT if entering else MUTED,
        )

    def refresh_models(self) -> None:
        os.makedirs("models", exist_ok=True)
        files = model_io.list_models("models")
        values = files if files else ["没有找到模型"]
        for combo in self.model_combos:
            current = combo.get()
            combo["values"] = values
            if current in files:
                combo.set(current)
            else:
                combo.current(0)
        self.sidebar_model_var.set(f"models/  ·  {len(files)} 个模型")

    def start_game(self, mode: str, model: str, depth: int, show_op: bool) -> None:
        if not model or "没有找到" in model:
            messagebox.showwarning("警告", "请先选择模型！")
            return
        self.root.withdraw()
        try:
            run_game(mode, model, depth, show_op, self.root)
        finally:
            self.root.deiconify()

    def _set_status(self, text: str, color: str) -> None:
        self.status_text.configure(text=text)
        self.status_dot.configure(fg=color)

    # ------------------------------------------------------------------
    # Training thread
    # ------------------------------------------------------------------
    def _post_ui(self, func, *args) -> None:
        self._ui_queue.put((func, args))

    def _poll_ui_queue(self) -> None:
        try:
            while True:
                func, args = self._ui_queue.get_nowait()
                func(*args)
        except queue.Empty:
            pass
        self._poll_job = self.root.after(100, self._poll_ui_queue)

    def log(self, msg: str, tag: str | None = None) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n", tag or ())
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def start_training(self) -> None:
        if self.is_training:
            messagebox.showinfo("提示", "训练正在进行中！")
            return

        model_path = self.train_model_cb.get()
        is_new = ("没有找到" in model_path) or not model_path
        tuple_type = int(self.tuple_var.get())
        try:
            cores = int(self.cores_var.get())
            total_eps = int(self.total_ep_var.get())
            batch_size = int(self.batch_var.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("错误", "训练参数必须是整数")
            return

        if total_eps <= 0 or cores <= 0:
            messagebox.showerror("错误", "参数不合法")
            return
        if batch_size < cores:
            messagebox.showerror("错误", "批次局数必须 >= CPU 核心数")
            return

        self.is_training = True
        self.stop_event.clear()
        self.btn_train_start.configure(text="训练中...", state=tk.DISABLED)
        self.btn_train_stop.configure(state=tk.NORMAL)
        self.train_log_status.configure(text="RUNNING", fg=GOLD)
        self._set_status("训练中", GOLD)
        self.progress_var.set(0.0)
        self.train_episodes_var.set("0")
        self.train_avg_var.set("—")
        self.train_max_var.set("—")
        self.train_progress_var.set("0.0%")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)
        self.log("正在初始化 C++ 引擎...", "info")

        self.training_thread = threading.Thread(
            target=self.run_training,
            args=(
                is_new, model_path, tuple_type, cores,
                total_eps, batch_size, self.hogwild_var.get(),
            ),
            daemon=True,
        )
        self.training_thread.start()

    def stop_training(self) -> None:
        if not self.is_training:
            return
        self.stop_event.set()
        self.btn_train_stop.configure(state=tk.DISABLED)
        self.log("收到停止请求，当前批次结束后保存...", "accent")

    def run_training(
        self, is_new: bool, model_path: str, tuple_type: int,
        cores: int, total_eps: int, batch_size: int, hogwild: bool,
    ) -> None:
        checkpointer = model_io.AsyncCheckpointer()
        try:
            alpha = 0.001
            base_episodes = 0
            if is_new:
                patterns = patterns_for(tuple_type)
                trainer = core.Trainer(tuple_type)
                self._post_ui(
                    self.log, f"开启新训练 ({tuple_type}-tuple)...", "accent"
                )
            else:
                self._post_ui(self.log, f"加载历史模型: {model_path} ...", "info")
                weights_np, file_tuple_len, patterns = model_io.load_model(model_path)
                if file_tuple_len != tuple_type:
                    self._post_ui(
                        self.log,
                        f"【错误】模型是 {file_tuple_len}-tuple，"
                        f"与所选的 {tuple_type}-tuple 不匹配！",
                        "error",
                    )
                    return
                trainer = core.Trainer(tuple_type)
                trainer.set_weights_np(weights_np)
                base_episodes = model_io.load_episode_count(model_path)

            if not is_standard_patterns(patterns, tuple_type):
                self._post_ui(
                    self.log,
                    "【错误】该模型使用自定义 patterns，"
                    "C++ 训练器只支持标准 patterns。",
                    "error",
                )
                return

            expected = [16 ** len(p) for p in patterns]
            actual = trainer.table_sizes()
            if actual != expected:
                self._post_ui(
                    self.log,
                    f"【错误】权重表尺寸不匹配：实际 {actual}，期望 {expected}",
                    "error",
                )
                return

            total_done = 0
            last_save = 0
            recent_scores = []
            recent_max_tiles = []
            per_thread = max(1, batch_size // cores)
            train_fn = trainer.train_hogwild if hogwild else trainer.train
            self._post_ui(
                self.log,
                f"权重同步: {'hogwild' if hogwild else 'local'}  ·  "
                f"{cores} 线程  ·  每线程 {per_thread} 局/批",
                "info",
            )

            while total_done < total_eps and not self.stop_event.is_set():
                scores, max_tiles = train_fn(
                    per_thread, alpha, 0.05, 0.25, cores
                )
                recent_scores.extend(scores)
                recent_max_tiles.extend(max_tiles)
                total_done += len(scores)

                if len(recent_scores) > batch_size * 2:
                    recent_scores = recent_scores[-batch_size:]
                    recent_max_tiles = recent_max_tiles[-batch_size:]

                avg_score = float(np.mean(recent_scores)) if recent_scores else 0.0
                batch_maxes = recent_max_tiles[-batch_size:]
                real_max_tile = max(batch_maxes) if batch_maxes else 0

                self._post_ui(
                    self.update_stats, total_done, avg_score,
                    real_max_tile, total_eps,
                )
                self._post_ui(
                    self.log,
                    f"局数: {total_done:7d} | 均分: {avg_score:7.1f} | "
                    f"最大方块: {real_max_tile}",
                )

                if total_done - last_save >= 500_000:
                    cumulative = base_episodes + total_done
                    save_path = f"models/model_{tuple_type}tuple_ep{cumulative}.npz"
                    checkpointer.submit(
                        trainer.get_weights_np(),
                        (save_path, model_io.DEFAULT_MODEL),
                        tuple_type,
                        patterns,
                        episodes=cumulative,
                    )
                    self._post_ui(self.log, f"--> 后台保存至: {save_path}", "info")
                    last_save = total_done

            stopped = self.stop_event.is_set()
            suffix = "interrupted" if stopped else "final"
            final_path = f"models/model_{tuple_type}tuple_{suffix}.npz"
            cumulative = base_episodes + total_done
            checkpointer.submit(
                trainer.get_weights_np(),
                (final_path, model_io.DEFAULT_MODEL),
                tuple_type,
                patterns,
                episodes=cumulative,
            )
            checkpointer.wait()
            self._post_ui(
                self.log,
                f"训练{'已停止' if stopped else '完成'}！"
                f"模型已保存: {final_path} 和 {model_io.DEFAULT_MODEL}",
                "success",
            )
            self._post_ui(self.refresh_models)

        except Exception as exc:
            self._post_ui(self.log, f"【训练异常】: {exc}", "error")
        finally:
            try:
                checkpointer.close()
            finally:
                self._post_ui(self.stop_train_ui)

    def update_stats(
        self, eps: int, avg: float, max_val: int, total_eps: int
    ) -> None:
        self.train_episodes_var.set(f"{eps:,}")
        self.train_avg_var.set(f"{avg:,.1f}")
        self.train_max_var.set(f"{max_val:,}" if max_val else "—")
        progress = min(100.0, eps / max(1, total_eps) * 100.0)
        self.train_progress_var.set(f"{progress:.1f}%")
        self.progress_var.set(progress)

    def stop_train_ui(self) -> None:
        self.is_training = False
        self.btn_train_start.configure(text="开始训练", state=tk.NORMAL)
        self.btn_train_stop.configure(state=tk.DISABLED)
        self.train_log_status.configure(text="IDLE", fg=FAINT)
        self._set_status("就绪", GREEN)

    def _on_close(self) -> None:
        if self.is_training:
            if not messagebox.askyesno(
                "退出", "训练仍在进行，确定停止并退出吗？"
            ):
                return
            self.stop_event.set()
            self._set_status("正在保存...", GOLD)
            self.root.protocol("WM_DELETE_WINDOW", lambda: None)
            self._wait_for_training_then_close()
            return
        self._destroy_root()

    def _wait_for_training_then_close(self) -> None:
        if self.is_training:
            self.root.after(100, self._wait_for_training_then_close)
            return
        self._destroy_root()

    def _destroy_root(self) -> None:
        if self._poll_job is not None:
            self.root.after_cancel(self._poll_job)
            self._poll_job = None
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    MainApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
