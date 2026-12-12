"""统一模型文件格式（.npz）。

文件内容：
  patterns  : int16 二维数组，形状 (n_tuples, max_len)，空位用 -1 填充
  tuple_len : 标量整数，5 或 6
  w0..wN-1  : float32 权重表，长度必须等于 16 ** len(pattern)

兼容旧格式：只有 w0..w11、没有 patterns/tuple_len 的文件。
旧文件的 tuple_len 由 w0 的长度推断（16**5 或 16**6），pattern 使用
config.patterns_for() 中的定义。

全部使用 allow_pickle=False，模型文件不能执行任意代码。
"""

from __future__ import annotations

import glob
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

from config import patterns_for

DEFAULT_MODEL = os.path.join("models", "latest.npz")


def pad_patterns(patterns: Sequence[Sequence[int]]) -> np.ndarray:
    """把变长 pattern 转成 -1 填充的二维 int16 数组。"""
    patterns = [tuple(int(x) for x in p) for p in patterns]
    if not patterns:
        raise ValueError("patterns 不能为空")
    max_len = max(len(p) for p in patterns)
    arr = np.full((len(patterns), max_len), -1, dtype=np.int16)
    for i, pattern in enumerate(patterns):
        if not pattern:
            raise ValueError(f"第 {i} 个 pattern 为空")
        arr[i, :len(pattern)] = pattern
    return arr


def unpad_patterns(arr: Sequence[Sequence[int]]) -> Tuple[Tuple[int, ...], ...]:
    """去掉 -1 填充，还原成 tuple 列表。"""
    out = []
    for row in np.asarray(arr):
        pattern = tuple(int(x) for x in row if int(x) >= 0)
        if pattern:
            out.append(pattern)
    if not out:
        raise ValueError("patterns 数组为空")
    return tuple(out)


def infer_tuple_len(weights: Sequence[Sequence[float]]) -> int:
    """从第一张权重表的长度推断 tuple 长度。"""
    if not weights:
        raise ValueError("weights 不能为空")
    size = len(weights[0])
    for tuple_len in (5, 6):
        if size == 16 ** tuple_len:
            return tuple_len
    raise ValueError(
        f"无法从 w0 长度 {size} 推断 tuple 长度（期望 16**5 或 16**6）"
    )


def _weight_keys(files: Iterable[str]) -> list[str]:
    keys = [k for k in files if k.startswith("w") and k[1:].isdigit()]
    keys.sort(key=lambda k: int(k[1:]))
    return keys


def save_model(
    path: str,
    weights: Sequence[Sequence[float]],
    tuple_len: int,
    patterns: Optional[Sequence[Sequence[int]]] = None,
    episodes: Optional[int] = None,
) -> str:
    """保存模型，返回实际写入的路径。

    先写同目录临时文件，再用 os.replace 原子替换目标文件，避免中断留下半个 npz。
    """
    if patterns is None:
        patterns = patterns_for(tuple_len)
    if tuple_len not in (5, 6):
        raise ValueError(f"tuple_len 必须是 5 或 6，得到 {tuple_len!r}")
    patterns = tuple(tuple(int(x) for x in p) for p in patterns)
    if max(len(p) for p in patterns) != tuple_len:
        raise ValueError(
            f"pattern 最大长度与 tuple_len={tuple_len} 不一致"
        )
    weights = [np.asarray(w, dtype=np.float32).reshape(-1) for w in weights]

    if len(patterns) != len(weights):
        raise ValueError(
            f"patterns 数量 ({len(patterns)}) 与权重表数量 ({len(weights)}) 不一致"
        )
    for i, (pattern, weight) in enumerate(zip(patterns, weights)):
        expected = 16 ** len(pattern)
        if weight.size != expected:
            raise ValueError(
                f"w{i} 长度 {weight.size} 与 pattern 长度 {len(pattern)} 不匹配"
                f"（期望 {expected}）"
            )

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    data = {
        "patterns": pad_patterns(patterns),
        "tuple_len": np.int64(tuple_len),
    }
    if episodes is not None:
        data["episodes"] = np.int64(episodes)
    for i, weight in enumerate(weights):
        data[f"w{i}"] = weight

    # Keep the temporary name out of the *.npz model namespace. Passing an open
    # file object also prevents numpy from appending ".npz" to the temp path.
    tmp_path = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    try:
        with open(tmp_path, "wb") as tmp_file:
            np.savez_compressed(tmp_file, **data)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return path


class AsyncCheckpointer:
    """单后台线程写 checkpoint，训练线程只需复制一次权重。"""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="checkpoint"
        )
        self._future = None
        self._lock = threading.Lock()

    def submit(
        self,
        weights: Sequence[np.ndarray],
        paths: Iterable[str],
        tuple_len: int,
        patterns: Sequence[Sequence[int]],
        episodes: Optional[int] = None,
    ) -> None:
        unique_paths = tuple(dict.fromkeys(paths))
        if not unique_paths:
            return
        with self._lock:
            previous = self._future
            self._future = None
            if previous is not None:
                previous.result()
            self._future = self._executor.submit(
                self._write, weights, unique_paths, tuple_len, patterns, episodes
            )

    @staticmethod
    def _write(
        weights: Sequence[np.ndarray],
        paths: Tuple[str, ...],
        tuple_len: int,
        patterns: Sequence[Sequence[int]],
        episodes: Optional[int] = None,
    ) -> None:
        for path in paths:
            save_model(path, weights, tuple_len, patterns, episodes=episodes)

    def wait(self) -> None:
        with self._lock:
            future = self._future
            self._future = None
        if future is not None:
            future.result()

    def close(self) -> None:
        self.wait()
        self._executor.shutdown(wait=True)


def load_model(
    path: str,
) -> Tuple[list[np.ndarray], int, Tuple[Tuple[int, ...], ...]]:
    """加载模型，返回 (weights, tuple_len, patterns)。

    旧格式（无 patterns）会自动补齐 pattern 定义。
    """
    with np.load(path, allow_pickle=False) as data:
        files = list(data.files)
        keys = _weight_keys(files)

        if "patterns" in files:
            patterns = unpad_patterns(data["patterns"])
            tuple_len = (
                int(data["tuple_len"])
                if "tuple_len" in files
                else len(patterns[0])
            )
        else:
            if not keys:
                raise ValueError(f"{path} 中没有找到 w0..wN 权重表")
            raw = [data[k] for k in keys]
            tuple_len = infer_tuple_len(raw)
            patterns = patterns_for(tuple_len)

        if len(keys) != len(patterns):
            raise ValueError(
                f"{path} 中权重表数量 ({len(keys)}) 与 pattern 数量 "
                f"({len(patterns)}) 不一致"
            )

        weights = []
        for i, pattern in enumerate(patterns):
            key = f"w{i}"
            if key not in files:
                raise ValueError(f"{path} 缺少 {key}")
            weight = np.asarray(data[key], dtype=np.float32).reshape(-1)
            expected = 16 ** len(pattern)
            if weight.size != expected:
                raise ValueError(
                    f"{path} 的 {key} 长度 {weight.size} 与 pattern "
                    f"长度 {len(pattern)} 不匹配（期望 {expected}）"
                )
            weights.append(weight)

    return weights, tuple_len, patterns


def load_episode_count(path: str) -> int:
    """读取模型内的累计局数；旧格式或缺失时返回 0。"""
    if not os.path.exists(path):
        return 0
    with np.load(path, allow_pickle=False) as data:
        return int(data["episodes"]) if "episodes" in data.files else 0


def list_models(model_dir: str = "models") -> list[str]:
    """按修改时间倒序列出模型文件。"""
    if not os.path.isdir(model_dir):
        return []
    files = [
        path
        for path in glob.glob(os.path.join(model_dir, "*.npz"))
        if ".tmp-" not in os.path.basename(path)
    ]
    files.sort(key=os.path.getmtime, reverse=True)
    return files


def find_latest_model(model_dir: str = "models") -> Optional[str]:
    """优先返回 latest.npz，否则返回最新的 .npz。"""
    latest = os.path.join(model_dir, "latest.npz")
    if os.path.exists(latest):
        return latest
    files = list_models(model_dir)
    return files[0] if files else None
