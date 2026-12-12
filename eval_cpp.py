"""模型强度评测 CLI。

用法：
    python eval_cpp.py
    python eval_cpp.py --model models/latest.npz --games 200 --p4 0.05,0.1,0.25
    python eval_cpp.py --depth 3 --threads 8 --json

评测使用 C++ 自我对弈：每步调用 Expectimax 选最佳动作，按指定 p4 生成新方块。
默认评测标准规则 p4=0.1；可以用逗号分隔多个 p4 一次比较。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

import numpy as np

try:
    import core
except ImportError as exc:  # pragma: no cover - 取决于是否编译了扩展
    raise SystemExit(
        "未找到 core 扩展，请先运行：python setup.py build_ext --inplace"
    ) from exc

if not hasattr(core, "evaluate_model"):
    raise SystemExit(
        "core 扩展版本过旧，请重新运行：python setup.py build_ext --inplace"
    )

import model_io
from config import is_standard_patterns


REACH_TILES = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2048 模型强度评测")
    parser.add_argument(
        "--model",
        default=None,
        help="模型路径；默认取 models/latest.npz 或 models 下最新的 .npz",
    )
    parser.add_argument(
        "--games", type=int, default=100,
        help="每个 p4 评测的局数（默认 100）",
    )
    parser.add_argument(
        "--p4", default="0.1",
        help="生成 4 的概率，逗号分隔多个值，例如 0.05,0.1,0.25",
    )
    parser.add_argument(
        "--depth", type=int, choices=(1, 2, 3, 4, 5), default=2,
        help="Expectimax 思考深度（默认 2）",
    )
    parser.add_argument(
        "--threads", type=int, default=min(4, os.cpu_count() or 1),
        help="并行评测线程数",
    )
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--json", action="store_true", help="输出 JSON，便于脚本处理")
    return parser.parse_args()


def parse_p4(text: str) -> list[float]:
    try:
        values = [float(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise SystemExit(f"--p4 格式错误：{text!r}") from exc
    if not values:
        raise SystemExit("--p4 至少需要一个值")
    if any(not (0.0 <= p4 <= 1.0) for p4 in values):
        raise SystemExit("--p4 的每个值都必须在 [0, 1]")
    return values


def summarize(scores: np.ndarray, max_tiles: np.ndarray) -> dict:
    return {
        "games": int(scores.size),
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "median_score": float(np.median(scores)),
        "p10_score": float(np.percentile(scores, 10)),
        "p90_score": float(np.percentile(scores, 90)),
        "max_score": int(np.max(scores)),
        "mean_max_tile": float(np.mean(max_tiles)),
        "max_tile": int(np.max(max_tiles)),
        "max_tile_counts": {
            str(int(tile)): int(count)
            for tile, count in sorted(Counter(int(x) for x in max_tiles).items())
        },
        "reach_rates": {
            str(tile): float(np.mean(max_tiles >= tile)) for tile in REACH_TILES
        },
    }


def print_table(model_path: str, tuple_len: int, n_patterns: int, args, results) -> None:
    print("=" * 92)
    print(f"模型: {model_path}")
    print(
        f"{tuple_len}-tuple | {n_patterns} 张表 | 每个 p4 {args.games} 局 | "
        f"深度 {args.depth} | 线程 {args.threads} | 种子 {args.seed}"
    )
    print("=" * 92)
    header = (
        f"{'p4':>6} {'平均分':>10} {'中位数':>10} {'P10':>8} {'P90':>8} "
        f"{'最高分':>10} {'平均最大':>10} {'2048率':>8} {'4096率':>8} {'8192率':>8}"
    )
    print(header)
    print("-" * 92)
    for result in results:
        reach = result["reach_rates"]
        print(
            f"{result['p4']:>6.3f} "
            f"{result['mean_score']:>10.1f} "
            f"{result['median_score']:>10.1f} "
            f"{result['p10_score']:>8.1f} "
            f"{result['p90_score']:>8.1f} "
            f"{result['max_score']:>10d} "
            f"{result['mean_max_tile']:>10.1f} "
            f"{reach['2048'] * 100:>7.1f}% "
            f"{reach['4096'] * 100:>7.1f}% "
            f"{reach['8192'] * 100:>7.1f}%"
        )

    print("\n最大方块分布:")
    for result in results:
        counts = result["max_tile_counts"]
        dist = "  ".join(f"{tile}:{count}" for tile, count in counts.items())
        print(f"  p4={result['p4']:g}: {dist}")


def main() -> None:
    args = parse_args()
    if args.games < 1:
        raise SystemExit("--games 必须 >= 1")
    if args.threads < 1:
        raise SystemExit("--threads 必须 >= 1")
    p4_values = parse_p4(args.p4)

    model_path = args.model or model_io.find_latest_model()
    if not model_path:
        raise SystemExit(
            "未找到模型。请先运行 train_cpp.py 或 main.py 训练一个模型，"
            "或显式传入 --model。"
        )
    if not os.path.exists(model_path):
        raise SystemExit(f"模型不存在：{model_path}")

    weights, tuple_len, patterns = model_io.load_model(model_path)
    if not is_standard_patterns(patterns, tuple_len):
        raise SystemExit(
            "模型使用自定义 patterns；C++ 评测器只支持 config.py 中的标准 patterns"
        )
    started = time.perf_counter()
    scores, max_tiles = core.evaluate_model(
        weights,
        tuple_len,
        p4_values,
        games=args.games,
        depth=args.depth,
        threads=args.threads,
        seed=args.seed,
    )
    elapsed = time.perf_counter() - started

    scores_np = np.asarray(scores, dtype=np.int64)
    max_tiles_np = np.asarray(max_tiles, dtype=np.int64)
    results = []
    for i, p4 in enumerate(p4_values):
        result = summarize(scores_np[i], max_tiles_np[i])
        result["p4"] = p4
        results.append(result)

    if args.json:
        payload = {
            "model": os.path.abspath(model_path),
            "tuple_len": tuple_len,
            "patterns": len(patterns),
            "games": args.games,
            "depth": args.depth,
            "threads": args.threads,
            "seed": args.seed,
            "elapsed_sec": round(elapsed, 3),
            "results": results,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print_table(model_path, tuple_len, len(patterns), args, results)
    print(f"\n耗时: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
