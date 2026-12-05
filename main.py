import os
import queue
import random
import threading
import tkinter as tk
from collections import Counter
from tkinter import messagebox, scrolledtext, ttk

import numpy as np
import pygame

try:
    import core
except ImportError as exc:  # pragma: no cover - 取决于是否编译了扩展
    raise SystemExit(
        "未找到 core 扩展，请先运行：python setup.py build_ext --inplace"
    ) from exc

if not hasattr(core, "Trainer"):
    raise SystemExit(
        "core 扩展版本过旧，请重新运行：python setup.py build_ext --inplace"
    )

import model_io
from agent import Searcher, get_best_move
from config import patterns_for
from engine import Board
from spawn import RandomSpawn, apply_spawn
from value import NTupleNetwork

# ==========================================
# Pygame 游戏渲染模块
# ==========================================
BG_COLOR = (187, 173, 160)
EMPTY_COLOR = (205, 193, 180)
FONT_COLOR_DARK = (119, 110, 101)
FONT_COLOR_LIGHT = (249, 246, 242)
TILE_COLORS = {
    0: EMPTY_COLOR, 2: (238, 228, 218), 4: (237, 224, 200), 8: (242, 177, 121),
    16: (245, 149, 99), 32: (246, 124, 95), 64: (246, 94, 59),
    128: (237, 207, 114), 256: (237, 204, 97), 512: (237, 200, 80),
    1024: (237, 197, 63), 2048: (237, 194, 46),
}


def get_tile_color(value):
    return TILE_COLORS.get(value, (60, 58, 50))


def run_game(mode, model_path, depth, show_op, root_window=None):
    if not os.path.exists(model_path):
        messagebox.showerror("错误", f"找不到模型: {model_path}")
        return

    net = NTupleNetwork.load(model_path)
    searcher = Searcher(net) if hasattr(core, "Searcher") else None

    def choose_move(board):
        if searcher is not None:
            return searcher.best_move(board, depth)
        return get_best_move(board, net, depth)

    pygame.init()
    screen = pygame.display.set_mode((400, 500))
    title = {"auto": "自动游玩", "fill": "手动填充", "human": "人类游玩"}.get(mode, mode)
    pygame.display.set_caption(f"2048 AI - {title}")

    font_score = pygame.font.Font(None, 24)
    font_tile = pygame.font.Font(None, 36)
    font_small = pygame.font.Font(None, 24)
    font_tip = pygame.font.Font(None, 20)
    font_arrow = pygame.font.Font(None, 40)
    op_map = {"up": "↑", "down": "↓", "left": "←", "right": "→"}

    clock = pygame.time.Clock()
    spawner = RandomSpawn(p4_range=(0.05, 0.25), seed=None)

    def new_board():
        # 每局重新采样 p4，保持与训练时的 domain randomization 一致。
        spawner.new_episode()
        cells = [(r, c) for r in range(4) for c in range(4)]
        random.shuffle(cells)
        board = Board()
        return (
            board.with_tile(cells[0][0], cells[0][1], 2)
            .with_tile(cells[1][0], cells[1][1], 2)
        )

    board = new_board()
    running = True
    auto_play = (mode == "auto")
    step_delay = 50
    need_player_input = (mode == "fill")
    last_op = ""
    hint_enabled = (mode == "human" and show_op)
    hint_dir = None

    def update_hint():
        nonlocal hint_dir
        if hint_enabled and not board.is_game_over():
            hint_dir, _ = choose_move(board)
        else:
            hint_dir = None

    if mode == "human" and hint_enabled:
        update_hint()

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    board = new_board()
                    auto_play = (mode == "auto")
                    need_player_input = (mode == "fill")
                    last_op = ""
                    if mode == "human":
                        update_hint()
                elif event.key == pygame.K_SPACE and mode == "auto":
                    auto_play = not auto_play
                elif mode == "human":
                    if event.key == pygame.K_h:
                        hint_enabled = not hint_enabled
                        update_hint()
                    else:
                        direction = {
                            pygame.K_UP: "up", pygame.K_w: "up",
                            pygame.K_DOWN: "down", pygame.K_s: "down",
                            pygame.K_LEFT: "left", pygame.K_a: "left",
                            pygame.K_RIGHT: "right", pygame.K_d: "right",
                        }.get(event.key)
                        if direction and not board.is_game_over():
                            afterstate, _, changed = board.move(direction)
                            if changed:
                                last_op = direction
                                board = apply_spawn(afterstate, spawner)
                                update_hint()
            elif event.type == pygame.MOUSEBUTTONDOWN and mode == "fill":
                if need_player_input and not board.is_game_over():
                    x, y = event.pos
                    if 60 <= y < 460:
                        c, r = (x - 10) // 100, (y - 60) // 100
                        if 0 <= r < 4 and 0 <= c < 4 and board.grid[r][c] == 0:
                            val = 2 if event.button == 1 else 4
                            board = board.with_tile(r, c, val)
                            need_player_input = False

                            best_dir, _ = choose_move(board)
                            if best_dir is not None:
                                last_op = best_dir
                                board, _, _ = board.move(best_dir)
                            # 即使 AI 无路可走也恢复输入；终局由 is_game_over 拦截。
                            need_player_input = True

        if mode == "auto" and auto_play and not board.is_game_over():
            best_dir, _ = choose_move(board)
            if best_dir:
                last_op = best_dir
                afterstate, _, _ = board.move(best_dir)
                board = apply_spawn(afterstate, spawner)
            else:
                auto_play = False

        screen.fill(BG_COLOR)
        score_text = font_score.render(f"Score: {board.score}", True, FONT_COLOR_LIGHT)
        screen.blit(score_text, (20, 10))

        if show_op and last_op:
            op_text = font_arrow.render(op_map.get(last_op, ""), True, FONT_COLOR_DARK)
            screen.blit(op_text, (350, 10))

        if mode == "human" and hint_enabled:
            hint_text = f"HINT: {op_map[hint_dir]}" if hint_dir else "HINT: NONE"
            screen.blit(font_small.render(hint_text, True, (30, 120, 60)), (245, 10))

        if mode == "auto" and not auto_play:
            screen.blit(font_small.render("PAUSED (Space)", True, FONT_COLOR_DARK), (250, 12))

        for r in range(4):
            for c in range(4):
                value = board.grid[r][c]
                rect = pygame.Rect(c * 100 + 10, r * 100 + 60, 90, 90)
                pygame.draw.rect(screen, get_tile_color(value), rect, border_radius=5)
                if value != 0:
                    color = FONT_COLOR_DARK if value in (2, 4) else FONT_COLOR_LIGHT
                    font = font_tile if value < 100 else font_small
                    text = font.render(str(value), True, color)
                    screen.blit(text, text.get_rect(center=rect.center))

        if board.is_game_over():
            screen.blit(
                font_score.render("GAME OVER - Press R", True, (200, 50, 50)),
                (90, 465),
            )
        elif mode == "fill" and need_player_input:
            screen.blit(
                font_small.render("Left-Click: 2 | Right-Click: 4", True, FONT_COLOR_LIGHT),
                (70, 465),
            )
        elif mode == "human":
            screen.blit(
                font_tip.render(
                    "Arrows/WASD: Move  |  H: Hint  |  R: Restart",
                    True, FONT_COLOR_LIGHT,
                ),
                (15, 468),
            )

        pygame.display.flip()
        if mode == "auto" and auto_play:
            pygame.time.wait(step_delay)
        else:
            clock.tick(60)

    pygame.quit()


# ==========================================
# Tkinter GUI 主界面
# ==========================================
class MainApp:
    def __init__(self, root):
        self.root = root
        self.root.title("2048 AI 终极控制台")
        self.root.geometry("500x600")

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(expand=True, fill="both", padx=10, pady=10)

        self.tab_auto = ttk.Frame(self.notebook)
        self.tab_human = ttk.Frame(self.notebook)
        self.tab_fill = ttk.Frame(self.notebook)
        self.tab_train = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_auto, text="自动游玩")
        self.notebook.add(self.tab_human, text="人类游玩")
        self.notebook.add(self.tab_fill, text="手动填充")
        self.notebook.add(self.tab_train, text="模型训练")

        self.setup_auto_tab()
        self.setup_human_tab()
        self.setup_fill_tab()
        self.setup_train_tab()
        self.refresh_models()

        self.is_training = False
        self.train_thread = None
        self._ui_queue: queue.Queue = queue.Queue()
        self.root.after(100, self._poll_ui_queue)

    def refresh_models(self):
        if not os.path.exists("models"):
            os.makedirs("models")
        files = model_io.list_models("models")

        for combo in [
            self.auto_model_cb, self.human_model_cb,
            self.fill_model_cb, self.train_model_cb,
        ]:
            current = combo.get()
            combo["values"] = files if files else ["没有找到模型"]
            if current in files:
                combo.set(current)
            else:
                combo.current(0)

    def setup_game_tab(self, tab, mode):
        tk.Label(tab, text="选择模型:", font=("Microsoft YaHei", 10)).pack(pady=10)
        cb = ttk.Combobox(tab, width=40, state="readonly")
        cb.pack()

        tk.Label(tab, text="思考深度 (1=极快, 2=默认, 3=更强, 4/5=更深):").pack(pady=10)
        depth_var = tk.IntVar(value=2)
        for depth, label in (
            (1, "1 极快"),
            (2, "2 默认"),
            (3, "3 更强"),
            (4, "4 深层（置换表）"),
            (5, "5 最慢（置换表）"),
        ):
            ttk.Radiobutton(
                tab, text=label, variable=depth_var, value=depth
            ).pack()

        if mode == "human":
            tk.Label(
                tab, text="方向键 / WASD 移动，H 开关提示，R 重开",
                fg="gray",
            ).pack(pady=5)

        show_op_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            tab,
            text="显示 AI 提示" if mode == "human" else "显示 AI 最新操作",
            variable=show_op_var,
        ).pack(pady=10)

        btn = tk.Button(
            tab, text="启动", width=20, bg="#e0f7fa",
            command=lambda: self.start_game(
                mode, cb.get(), depth_var.get(), show_op_var.get()
            ),
        )
        btn.pack(pady=20)
        return cb

    def setup_auto_tab(self):
        self.auto_model_cb = self.setup_game_tab(self.tab_auto, "auto")

    def setup_human_tab(self):
        self.human_model_cb = self.setup_game_tab(self.tab_human, "human")

    def setup_fill_tab(self):
        self.fill_model_cb = self.setup_game_tab(self.tab_fill, "fill")

    def setup_train_tab(self):
        frame = tk.Frame(self.tab_train)
        frame.pack(pady=10, fill=tk.X, padx=20)

        r1 = tk.Frame(frame)
        r1.pack(fill=tk.X, pady=5)
        tk.Label(r1, text="初始模型:", width=12).pack(side=tk.LEFT)
        self.train_model_cb = ttk.Combobox(r1, state="readonly")
        self.train_model_cb.pack(side=tk.LEFT, expand=True, fill=tk.X)
        tk.Button(r1, text="刷新", command=self.refresh_models).pack(side=tk.LEFT, padx=5)

        r2 = tk.Frame(frame)
        r2.pack(fill=tk.X, pady=5)
        tk.Label(r2, text="网格结构:", width=12).pack(side=tk.LEFT)
        self.tuple_var = tk.StringVar(value="5-tuple")
        ttk.Combobox(
            r2, textvariable=self.tuple_var, values=["5-tuple", "6-tuple"],
            state="readonly", width=10,
        ).pack(side=tk.LEFT)

        tk.Label(r2, text="CPU核心数:").pack(side=tk.LEFT, padx=(20, 0))
        self.cores_var = tk.IntVar(value=4)
        tk.Spinbox(r2, from_=1, to=32, textvariable=self.cores_var, width=5).pack(side=tk.LEFT)

        r3 = tk.Frame(frame)
        r3.pack(fill=tk.X, pady=5)
        tk.Label(r3, text="总局数:", width=12).pack(side=tk.LEFT)
        self.total_ep_var = tk.IntVar(value=1_000_000)
        tk.Entry(r3, textvariable=self.total_ep_var, width=15).pack(side=tk.LEFT)

        tk.Label(r3, text="日志提交局数(批次):").pack(side=tk.LEFT, padx=(20, 0))
        self.batch_var = tk.IntVar(value=1000)
        tk.Entry(r3, textvariable=self.batch_var, width=10).pack(side=tk.LEFT)

        r4 = tk.Frame(frame)
        r4.pack(fill=tk.X, pady=5)
        tk.Label(
            r4, text="后台多线程运算已默认开启，可在下方实时查看日志。", fg="gray"
        ).pack(side=tk.LEFT)
        self.hogwild_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            r4, text="Hogwild 共享权重（省内存）", variable=self.hogwild_var
        ).pack(side=tk.LEFT, padx=(20, 0))

        self.train_stats_var = tk.StringVar(
            value="当前局数: 0 | 均数: 0 | 最大方块众数: 0"
        )
        tk.Label(
            self.tab_train, textvariable=self.train_stats_var,
            font=("Microsoft YaHei", 12, "bold"), fg="blue",
        ).pack(pady=10)

        self.log_text = scrolledtext.ScrolledText(
            self.tab_train, height=15, state="disabled"
        )
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=20, pady=5)

        self.btn_train_start = tk.Button(
            self.tab_train, text="开始训练", bg="#c8e6c9", width=20,
            command=self.start_training,
        )
        self.btn_train_start.pack(pady=10)

    def start_game(self, mode, model, depth, show_op):
        if not model or "没有找到" in model:
            return messagebox.showwarning("警告", "请先选择模型！")
        self.root.withdraw()
        run_game(mode, model, depth, show_op, self.root)
        self.root.deiconify()

    # ==========================================
    # 训练线程逻辑
    # ==========================================
    def _post_ui(self, func, *args):
        """后台线程通过队列更新 Tkinter，避免跨线程直接操作控件。"""
        self._ui_queue.put((func, args))

    def _poll_ui_queue(self):
        try:
            while True:
                func, args = self._ui_queue.get_nowait()
                func(*args)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_ui_queue)

    def log(self, msg):
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")

    def start_training(self):
        if self.is_training:
            messagebox.showinfo("提示", "训练正在进行中！")
            return

        model_path = self.train_model_cb.get()
        is_new = ("没有找到" in model_path) or not model_path

        tuple_type = 5 if "5" in self.tuple_var.get() else 6
        cores = self.cores_var.get()
        total_eps = self.total_ep_var.get()
        batch_size = self.batch_var.get()

        if total_eps <= 0 or cores <= 0:
            return messagebox.showerror("错误", "参数不合法")
        if batch_size < cores:
            return messagebox.showerror(
                "错误", "批次局数必须 >= CPU 核心数"
            )

        self.is_training = True
        self.btn_train_start.config(text="训练中...", state=tk.DISABLED)
        self.log_text.delete(1.0, tk.END)
        self.log("正在初始化 C++ 引擎...")

        self.train_thread = threading.Thread(
            target=self.run_training,
            args=(is_new, tuple_type, cores, total_eps, batch_size, self.hogwild_var.get()),
            daemon=True,
        )
        self.train_thread.start()

    def run_training(self, is_new, tuple_type, cores, total_eps, batch_size, hogwild):
        self.checkpointer = model_io.AsyncCheckpointer()
        try:
            alpha = 0.001

            if is_new:
                self._post_ui(self.log, f"开启新训练 ({tuple_type}-tuple)...")
                patterns = patterns_for(tuple_type)
                trainer = core.Trainer(tuple_type)
            else:
                path = self.train_model_cb.get()
                self._post_ui(self.log, f"加载历史模型: {path} ...")
                weights_np, file_tuple_len, patterns = model_io.load_model(path)
                if file_tuple_len != tuple_type:
                    self._post_ui(
                        self.log,
                        f"【错误】模型是 {file_tuple_len}-tuple，"
                        f"与所选的 {tuple_type}-tuple 不匹配！",
                    )
                    return
                trainer = core.Trainer(tuple_type)
                trainer.set_weights_np(weights_np)

            expected = [16 ** len(p) for p in patterns]
            actual = trainer.table_sizes()
            if actual != expected:
                self._post_ui(
                    self.log,
                    f"【错误】权重表尺寸不匹配：实际 {actual}，期望 {expected}",
                )
                return

            total_done = 0
            last_save = 0
            recent_scores = []
            recent_max_tiles = []
            per_thread = max(1, batch_size // cores)
            train_fn = trainer.train_hogwild if hogwild else trainer.train
            self._post_ui(self.log, f"权重同步: {'hogwild' if hogwild else 'local'}")

            while total_done < total_eps:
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
                if batch_maxes:
                    most_common_max = Counter(batch_maxes).most_common(1)[0][0]
                    real_max_tile = 2 ** most_common_max
                else:
                    real_max_tile = 0

                self._post_ui(self.update_stats, total_done, avg_score, real_max_tile)
                self._post_ui(
                    self.log,
                    f"局数: {total_done:7d} | 均分: {avg_score:7.1f} | "
                    f"最大数众数: {real_max_tile}",
                )

                if total_done - last_save >= 500_000:
                    save_path = f"models/model_{tuple_type}tuple_ep{total_done}.npz"
                    weights = trainer.get_weights_np()
                    self.checkpointer.submit(
                        weights,
                        (save_path, model_io.DEFAULT_MODEL),
                        tuple_type,
                        patterns,
                    )
                    self._post_ui(self.log, f"--> 后台保存至: {save_path}")
                    last_save = total_done

            final_path = f"models/model_{tuple_type}tuple_final.npz"
            weights = trainer.get_weights_np()
            self.checkpointer.submit(
                weights,
                (final_path, model_io.DEFAULT_MODEL),
                tuple_type,
                patterns,
            )
            self.checkpointer.wait()
            self._post_ui(
                self.log,
                f"训练完成！模型已保存: {final_path} 和 {model_io.DEFAULT_MODEL}",
            )
            self._post_ui(self.refresh_models)

        except Exception as e:
            self._post_ui(self.log, f"【训练异常】: {e}")
        finally:
            try:
                self.checkpointer.close()
            finally:
                self._post_ui(self.stop_train_ui)

    def update_stats(self, eps, avg, max_val):
        self.train_stats_var.set(
            f"当前局数: {eps} | 均分: {avg:.1f} | 最大数众数: {max_val}"
        )

    def stop_train_ui(self):
        self.is_training = False
        self.btn_train_start.config(text="开始训练", state=tk.NORMAL)


if __name__ == "__main__":
    root = tk.Tk()
    app = MainApp(root)
    root.mainloop()
