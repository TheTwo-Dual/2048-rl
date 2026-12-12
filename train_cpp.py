"""命令行训练入口：C++ OpenMP 极速训练。

示例：
    python train_cpp.py                      # 接续 models/latest.npz（没有则新建 5-tuple）
    python train_cpp.py --tuple 6 --threads 8
    python train_cpp.py --model models/model_5tuple_ep100000.npz
    python train_cpp.py --episodes 200000 --save-every 20000
"""

from __future__ import annotations

import argparse
import os
import time
from collections import deque

import numpy as np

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
from config import is_standard_patterns, patterns_for


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2048 n-tuple C++ 训练器")
    parser.add_argument("--model", default=model_io.DEFAULT_MODEL, help="模型路径")
    parser.add_argument(
        "--tuple", dest="tuple_len", type=int, choices=(5, 6), default=None,
        help="n-tuple 长度；默认沿用模型文件，没有模型时为 5",
    )
    parser.add_argument("--threads", type=int, default=4, help="OpenMP 线程数")
    parser.add_argument(
        "--sync", choices=("auto", "local", "hogwild"), default="auto",
        help="权重同步方式：auto=6-tuple 用 hogwild，5-tuple 用 local",
    )
    parser.add_argument(
        "--batch", type=int, default=50,
        help="每轮每个线程训练的局数（一轮总局数 = batch * threads）",
    )
    parser.add_argument(
        "--episodes", type=int, default=0,
        help="总训练局数；0 表示无限训练",
    )
    parser.add_argument("--alpha", type=float, default=0.001, help="TD 学习率")
    parser.add_argument("--p4-min", type=float, default=0.05, help="每局 p4 采样下界")
    parser.add_argument("--p4-max", type=float, default=0.25, help="每局 p4 采样上界")
    parser.add_argument("--save-every", type=int, default=20_000, help="每多少局存盘")
    parser.add_argument("--log-every", type=int, default=1_000, help="每多少局打印日志")
    return parser.parse_args()


def load_or_create(path: str, tuple_len: int | None):
    if os.path.exists(path):
        weights_np, file_tuple_len, patterns = model_io.load_model(path)
        if tuple_len is None:
            tuple_len = file_tuple_len
        elif tuple_len != file_tuple_len:
            raise SystemExit(
                f"模型 {path} 是 {file_tuple_len}-tuple，"
                f"与 --tuple {tuple_len} 不匹配"
            )
        trainer = core.Trainer(tuple_len)
        trainer.set_weights_np(weights_np)
        print(f"【接续训练】{path} ({tuple_len}-tuple, {len(weights_np)} 张表)")
    else:
        if tuple_len is None:
            tuple_len = 5
        patterns = patterns_for(tuple_len)
        trainer = core.Trainer(tuple_len)
        print(f"【全新训练】{tuple_len}-tuple")

    if not is_standard_patterns(patterns, tuple_len):
        raise SystemExit(
            "模型使用自定义 patterns；C++ 训练器只支持 config.py 中的标准 patterns"
        )

    expected = [16 ** len(p) for p in patterns]
    actual = trainer.table_sizes()
    if actual != expected:
        raise SystemExit(f"权重表尺寸异常：实际 {actual}，期望 {expected}")
    return trainer, tuple_len, patterns


def save_checkpoint(trainer, tuple_len, patterns, total_episodes, args, checkpointer):
    weights = trainer.get_weights_np()
    snapshot = f"models/model_{tuple_len}tuple_ep{total_episodes}.npz"
    checkpointer.submit(
        weights, (snapshot, args.model), tuple_len, patterns,
        episodes=total_episodes,
    )
    print(f"--> 后台保存: {snapshot} 和 {args.model}")


def main() -> None:
    args = parse_args()
    if args.threads < 1:
        raise SystemExit("--threads 必须 >= 1")
    if args.batch < 1:
        raise SystemExit("--batch 必须 >= 1")
    if args.save_every < 1:
        raise SystemExit("--save-every 必须 >= 1")
    if args.log_every < 1:
        raise SystemExit("--log-every 必须 >= 1")
    if not (0.0 <= args.p4_min <= args.p4_max <= 1.0):
        raise SystemExit("要求 0 <= --p4-min <= --p4-max <= 1")

    os.makedirs("models", exist_ok=True)
    trainer, tuple_len, patterns = load_or_create(args.model, args.tuple_len)

    sync_mode = args.sync
    if sync_mode == "auto":
        sync_mode = "hogwild" if tuple_len == 6 else "local"
    train_fn = trainer.train_hogwild if sync_mode == "hogwild" else trainer.train
    checkpointer = model_io.AsyncCheckpointer()

    print("=========================================")
    print(f"🚀 C++ OpenMP 训练 | {tuple_len}-tuple | {args.threads} 线程 | {sync_mode}")
    print(f"   模型: {args.model} | alpha={args.alpha} | p4=[{args.p4_min},{args.p4_max}]")
    print("=========================================")

    start_episodes = model_io.load_episode_count(args.model)
    total_episodes = start_episodes
    last_save = total_episodes
    last_log = total_episodes
    scores_history: deque[int] = deque(maxlen=max(args.log_every, 2000))
    start_time = time.time()

    try:
        try:
            while args.episodes <= 0 or total_episodes < args.episodes:
                scores, _ = train_fn(
                    args.batch,
                    args.alpha,
                    args.p4_min,
                    args.p4_max,
                    args.threads,
                )
                scores_history.extend(scores)
                total_episodes += len(scores)

                if total_episodes - last_log >= args.log_every:
                    recent = list(scores_history)
                    avg = float(np.mean(recent)) if recent else 0.0
                    elapsed = time.time() - start_time
                    run_episodes = total_episodes - start_episodes
                    speed = run_episodes / elapsed if elapsed > 0 else 0.0
                    print(
                        f"局数: {total_episodes:8d} | 均分: {avg:8.1f} | "
                        f"速度: {speed:7.1f} 局/秒 | 用时: {elapsed / 60:.1f} 分"
                    )
                    last_log = total_episodes

                if total_episodes - last_save >= args.save_every:
                    save_checkpoint(trainer, tuple_len, patterns, total_episodes, args, checkpointer)
                    last_save = total_episodes

        except KeyboardInterrupt:
            print("\n收到中断信号，保存当前进度...")
            save_checkpoint(trainer, tuple_len, patterns, total_episodes, args, checkpointer)
            return

        if last_save != total_episodes:
            save_checkpoint(trainer, tuple_len, patterns, total_episodes, args, checkpointer)
    finally:
        checkpointer.close()
    print("训练完成，所有模型已保存。")


if __name__ == "__main__":
    main()
