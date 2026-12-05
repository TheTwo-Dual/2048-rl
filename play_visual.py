"""一键自动游玩入口（供 观看AI.bat 使用）。

用法：
    python play_visual.py [模型路径] [思考深度 1-5]
默认加载 models/latest.npz；若不存在则加载 models 下最新的 .npz。
"""

from __future__ import annotations

import os
import sys
import tkinter as tk

import model_io
from main import run_game


def main() -> None:
    model_path = sys.argv[1] if len(sys.argv) > 1 else model_io.find_latest_model("models")
    if not model_path or not os.path.exists(model_path):
        print("未找到模型。请先运行 train_cpp.py 或 main.py 训练一个模型。")
        return

    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if depth not in (1, 2, 3, 4, 5):
        print("思考深度只能是 1、2、3、4 或 5。")
        return

    root = tk.Tk()
    root.withdraw()
    run_game("auto", model_path, depth=depth, show_op=True, root_window=root)


if __name__ == "__main__":
    main()
