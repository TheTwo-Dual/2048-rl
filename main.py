import os
import sys
import random
import glob
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from collections import Counter
import numpy as np
import pygame

import core
from engine import Board
from value import NTupleNetwork
from spawn import RandomSpawn, apply_spawn
from agent import get_best_move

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

def get_tile_color(value): return TILE_COLORS.get(value, (60, 58, 50))

def run_game(mode, model_path, depth, show_op, root_window):
    if not os.path.exists(model_path):
        messagebox.showerror("错误", f"找不到模型: {model_path}")
        return

    net = NTupleNetwork.load(model_path)
    pygame.init()
    screen = pygame.display.set_mode((400, 450))
    pygame.display.set_caption(f"2048 AI - {'自动游玩' if mode=='auto' else '手动填充'}")
    
    font_score = pygame.font.Font(None, 24)
    font_tile = pygame.font.Font(None, 36)
    font_small = pygame.font.Font(None, 24)
    font_arrow = pygame.font.Font(None, 40)

    clock = pygame.time.Clock()
    spawner = RandomSpawn(p4_range=(0.05, 0.25), seed=None)
    
    board = Board()
    cells = [(r, c) for r in range(4) for c in range(4)]
    random.shuffle(cells)
    board = board.with_tile(cells[0][0], cells[0][1], 2).with_tile(cells[1][0], cells[1][1], 2)

    running = True
    auto_play = (mode == 'auto')
    step_delay = 50
    need_player_input = (mode == 'fill')
    last_op = ""

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT: 
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE: running = False
                elif event.key == pygame.K_SPACE and mode == 'auto': auto_play = not auto_play
                elif event.key == pygame.K_r:
                    board = Board()
                    random.shuffle(cells)
                    board = board.with_tile(cells[0][0], cells[0][1], 2).with_tile(cells[1][0], cells[1][1], 2)
                    auto_play = (mode == 'auto')
                    need_player_input = (mode == 'fill')
                    last_op = ""
            elif event.type == pygame.MOUSEBUTTONDOWN and mode == 'fill':
                if need_player_input and not board.is_game_over():
                    x, y = event.pos
                    if 60 <= y < 460:
                        c, r = (x - 10) // 100, (y - 60) // 100
                        if 0 <= r < 4 and 0 <= c < 4 and board.grid[r][c] == 0:
                            val = 2 if event.button == 1 else 4
                            board = board.with_tile(r, c, val)
                            need_player_input = False
                            
                            best_dir, _ = get_best_move(board, net, depth=depth) 
                            if best_dir is not None:
                                last_op = best_dir
                                board, _, _ = board.move(best_dir)
                                need_player_input = True

        if mode == 'auto' and auto_play and not board.is_game_over():
            best_dir, _ = get_best_move(board, net, depth=depth) 
            if best_dir:
                last_op = best_dir
                afterstate, _, _ = board.move(best_dir)
                board = apply_spawn(afterstate, spawner)
            else:
                auto_play = False
        
        screen.fill(BG_COLOR)
        score_text = font_score.render(f"Score: {board.score}", True, FONT_COLOR_LIGHT)
        screen.blit(score_text, (20, 10))
        
        # 显示操作
        if show_op and last_op:
            op_map = {"up": "↑", "down": "↓", "left": "←", "right": "→"}
            op_text = font_arrow.render(op_map.get(last_op, ""), True, FONT_COLOR_DARK)
            screen.blit(op_text, (350, 10))

        if mode == 'auto' and not auto_play:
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
            screen.blit(font_score.render("GAME OVER - Press R", True, (200, 50, 50)), (90, 480))
        elif mode == 'fill' and need_player_input:
            screen.blit(font_small.render("Left-Click: 2 | Right-Click: 4", True, FONT_COLOR_LIGHT), (80, 480))

        pygame.display.flip()
        if mode == 'auto' and auto_play: pygame.time.wait(step_delay)
        else: clock.tick(60)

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
        self.notebook.pack(expand=True, fill='both', padx=10, pady=10)
        
        self.tab_auto = ttk.Frame(self.notebook)
        self.tab_fill = ttk.Frame(self.notebook)
        self.tab_train = ttk.Frame(self.notebook)
        
        self.notebook.add(self.tab_auto, text='自动游玩')
        self.notebook.add(self.tab_fill, text='手动填充')
        self.notebook.add(self.tab_train, text='模型训练')
        
        self.setup_auto_tab()
        self.setup_fill_tab()
        self.setup_train_tab()
        self.refresh_models()
        
        self.is_training = False
        self.train_thread = None

    def refresh_models(self):
        if not os.path.exists("models"): os.makedirs("models")
        files = glob.glob("models/*.npz")
        files.sort(key=os.path.getmtime, reverse=True)
        
        for combo in [self.auto_model_cb, self.fill_model_cb, self.train_model_cb]:
            current = combo.get()
            combo['values'] = files if files else ["没有找到模型"]
            if current in files: combo.set(current)
            elif files: combo.current(0)
            else: combo.current(0)

    def setup_game_tab(self, tab, mode):
        tk.Label(tab, text="选择模型:", font=("Microsoft YaHei", 10)).pack(pady=10)
        cb = ttk.Combobox(tab, width=40, state="readonly")
        cb.pack()
        
        tk.Label(tab, text="思考深度 (1=极快, 2=聪明, 3=很慢):").pack(pady=10)
        depth_var = tk.IntVar(value=2)
        ttk.Radiobutton(tab, text="1", variable=depth_var, value=1).pack()
        ttk.Radiobutton(tab, text="2", variable=depth_var, value=2).pack()
        ttk.Radiobutton(tab, text="3", variable=depth_var, value=3).pack()
        
        show_op_var = tk.BooleanVar(value=True)
        tk.Checkbutton(tab, text="显示 AI 最新操作", variable=show_op_var).pack(pady=10)
        
        btn = tk.Button(tab, text="启动", width=20, bg="#e0f7fa", 
                        command=lambda: self.start_game(mode, cb.get(), depth_var.get(), show_op_var.get()))
        btn.pack(pady=20)
        return cb

    def setup_auto_tab(self):
        self.auto_model_cb = self.setup_game_tab(self.tab_auto, 'auto')

    def setup_fill_tab(self):
        self.fill_model_cb = self.setup_game_tab(self.tab_fill, 'fill')

    def setup_train_tab(self):
        frame = tk.Frame(self.tab_train)
        frame.pack(pady=10, fill=tk.X, padx=20)
        
        # 模型选择
        r1 = tk.Frame(frame); r1.pack(fill=tk.X, pady=5)
        tk.Label(r1, text="初始模型:", width=12).pack(side=tk.LEFT)
        self.train_model_cb = ttk.Combobox(r1, state="readonly")
        self.train_model_cb.pack(side=tk.LEFT, expand=True, fill=tk.X)
        tk.Button(r1, text="刷新", command=self.refresh_models).pack(side=tk.LEFT, padx=5)
        
        # 训练参数
        r2 = tk.Frame(frame); r2.pack(fill=tk.X, pady=5)
        tk.Label(r2, text="网格结构:", width=12).pack(side=tk.LEFT)
        self.tuple_var = tk.StringVar(value="5-tuple")
        ttk.Combobox(r2, textvariable=self.tuple_var, values=["5-tuple", "6-tuple"], state="readonly", width=10).pack(side=tk.LEFT)
        
        tk.Label(r2, text="CPU核心数:").pack(side=tk.LEFT, padx=(20, 0))
        self.cores_var = tk.IntVar(value=4)
        tk.Spinbox(r2, from_=1, to=32, textvariable=self.cores_var, width=5).pack(side=tk.LEFT)
        
        # 统计数据
        r3 = tk.Frame(frame); r3.pack(fill=tk.X, pady=5)
        tk.Label(r3, text="总局数:", width=12).pack(side=tk.LEFT)
        self.total_ep_var = tk.IntVar(value=1000000)
        tk.Entry(r3, textvariable=self.total_ep_var, width=15).pack(side=tk.LEFT)
        
        tk.Label(r3, text="日志提交局数(批次):").pack(side=tk.LEFT, padx=(20, 0))
        self.batch_var = tk.IntVar(value=1000)
        tk.Entry(r3, textvariable=self.batch_var, width=10).pack(side=tk.LEFT)
        
                # 后台日志引擎
        r4 = tk.Frame(frame); r4.pack(fill=tk.X, pady=5)
        tk.Label(r4, text="后台多线程运算已默认开启，可在下方实时查看日志。", fg="gray").pack(side=tk.LEFT)

        # 实时展示区
        self.train_stats_var = tk.StringVar(value="当前局数: 0 | 均数: 0 | 最大方块众数: 0")
        tk.Label(self.tab_train, textvariable=self.train_stats_var, font=("Microsoft YaHei", 12, "bold"), fg="blue").pack(pady=10)

        self.log_text = scrolledtext.ScrolledText(self.tab_train, height=15, state='disabled')
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=20, pady=5)

        self.btn_train_start = tk.Button(self.tab_train, text="开始训练", bg="#c8e6c9", width=20, command=self.start_training)
        self.btn_train_start.pack(pady=10)
        
    def start_game(self, mode, model, depth, show_op):
        if not model or "没有找到" in model: return messagebox.showwarning("警告", "请先选择模型！")
        self.root.withdraw()
        run_game(mode, model, depth, show_op, self.root)
        self.root.deiconify()

    # ==========================================
    # 训练线程逻辑
    # ==========================================
    def log(self, msg):
        self.log_text.config(state='normal')
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state='disabled')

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
        
        if total_eps <= 0 or cores <= 0: return messagebox.showerror("错误", "参数不合法")
        
        self.is_training = True
        self.btn_train_start.config(text="训练中...", state=tk.DISABLED)
        self.log_text.delete(1.0, tk.END)
        self.log("正在初始化 C++ 引擎...")
        
        # 开启后台线程
        self.train_thread = threading.Thread(target=self.run_training, 
            args=(is_new, tuple_type, cores, total_eps, batch_size), daemon=True)
        self.train_thread.start()

    def run_training(self, is_new, tuple_type, cores, total_eps, batch_size):
        try:
            core.init_powers(tuple_type)
            alpha = 0.001
            
            if is_new:
                self.log(f"开启新训练 ({tuple_type}-tuple)...")
                weights = core.get_empty_network(tuple_type)
            else:
                path = self.train_model_cb.get()
                self.log(f"加载历史模型: {path} ...")
                data = np.load(path, allow_pickle=True)
                # 如果读取的模型维度和当前不符，直接报错
                if len(data["w0"]) != (1048576 if tuple_type==5 else 16777216):
                    self.log("【错误】模型维度与当前选择的网格不匹配！请开启新训练或切换网络。")
                    self.stop_train_ui()
                    return
                weights = [data[f"w{i}"].tolist() for i in range(12)]

            total_done = 0
            recent_scores = []
            recent_max_tiles = []
            
            while total_done < total_eps:
                weights, scores, max_tiles = core.train_parallel(weights, batch_size // cores, alpha, 0.05, 0.25, cores)
                
                recent_scores.extend(scores)
                recent_max_tiles.extend(max_tiles)
                total_done += len(scores)
                
                # 保留最近一个 batch 的数据
                if len(recent_scores) > batch_size * 2:
                    recent_scores = recent_scores[-batch_size:]
                    recent_max_tiles = recent_max_tiles[-batch_size:]

                # 统计：均分、最大数字的众数（转成真实数值）
                avg_score = np.mean(recent_scores)
                
                # 取出最近 batch_size 局内的所有 max_tile (存的是 log2 的值)
                batch_maxes = recent_max_tiles[-batch_size:]
                if batch_maxes:
                    # 找出现次数最多的最大数
                    most_common_max = Counter(batch_maxes).most_common(1)[0][0]
                    real_max_tile = 2 ** most_common_max
                else:
                    real_max_tile = 0
                
                # 更新 GUI
                self.root.after(0, self.update_stats, total_done, avg_score, real_max_tile)
                self.root.after(0, self.log, f"局数: {total_done:7d} | 均分: {avg_score:7.1f} | 最大数众数: {real_max_tile}")
                
                # 每 50 万局自动保存一次
                if total_done % 500000 == 0:
                    save_path = f"models/model_{tuple_type}tuple_ep{total_done}.npz"
                    self.save_model(weights, save_path)
                    self.root.after(0, self.log, f"--> 自动保存至: {save_path}")

            # 训练结束
            self.save_model(weights, f"models/model_{tuple_type}tuple_final.npz")
            self.root.after(0, self.log, "训练完成！模型已保存。")
            self.root.after(0, self.refresh_models)

        except Exception as e:
            self.root.after(0, self.log, f"【训练异常】: {str(e)}")
        finally:
            self.stop_train_ui()

    def update_stats(self, eps, avg, max_val):
        self.train_stats_var.set(f"当前局数: {eps} | 均分: {avg:.1f} | 最大数众数: {max_val}")

    def save_model(self, weights, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {f"w{i}": np.array(weights[i], dtype=np.float32) for i in range(12)}
        np.savez_compressed(path, **data)

    def stop_train_ui(self):
        self.is_training = False
        self.btn_train_start.config(text="开始训练", state=tk.NORMAL)


if __name__ == "__main__":
    root = tk.Tk()
    app = MainApp(root)
    root.mainloop()