"""n-tuple 价值网络。

优先使用 Numba JIT；如果环境里没有 numba，会自动退化为纯 Python/numpy，
保证游玩功能在没装 numba 的机器上也能运行（只是慢一些）。

查表下标使用 log2(tile) 的 16 进制组合。log2 > 15 的格子（65536 及以上）
在查表时统一按 15 处理，避免越过 16**len 的表边界。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from config import DEFAULT_PATTERNS, ValueConfig, patterns_for

try:  # numba 是可选依赖
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - 取决于运行环境
    _HAS_NUMBA = False


# ==========================================
# 核心运算（可选 JIT）
# ==========================================
def _evaluate_impl(state, weights, powers, patterns):
    value = 0.0
    for i in range(len(patterns)):
        idx = 0
        for j in range(len(patterns[i])):
            p = patterns[i][j]
            if p == -1:  # 跳过填充位
                break
            v = state[p]
            if v > 15:
                v = 15
            idx += v * powers[i][j]
        value += weights[i][idx]
    return value


def _update_impl(state, target, alpha, weights, powers, patterns):
    current_val = 0.0
    for i in range(len(patterns)):
        idx = 0
        for j in range(len(patterns[i])):
            p = patterns[i][j]
            if p == -1:
                break
            v = state[p]
            if v > 15:
                v = 15
            idx += v * powers[i][j]
        current_val += weights[i][idx]

    delta = (target - current_val) * alpha

    for i in range(len(patterns)):
        idx = 0
        for j in range(len(patterns[i])):
            p = patterns[i][j]
            if p == -1:
                break
            v = state[p]
            if v > 15:
                v = 15
            idx += v * powers[i][j]
        weights[i][idx] += delta
    return delta


if _HAS_NUMBA:
    _evaluate_jit = njit(cache=True, fastmath=True)(_evaluate_impl)
    _update_jit = njit(cache=True, fastmath=True)(_update_impl)
else:  # pragma: no cover - 取决于运行环境
    _evaluate_jit = _evaluate_impl
    _update_jit = _update_impl


# ==========================================
# NTupleNetwork 类
# ==========================================
class NTupleNetwork:
    def __init__(
        self,
        patterns: Sequence[Sequence[int]] = DEFAULT_PATTERNS,
        init_value: float = 0.0,
        tuple_len: int | None = None,
    ):
        self.patterns = tuple(
            tuple(int(x) for x in p if int(x) >= 0) for p in patterns
        )
        if not self.patterns:
            raise ValueError("patterns 不能为空")
        self.n_tuples = len(self.patterns)
        self.tuple_len = tuple_len or max(len(p) for p in self.patterns)

        self.weights = []
        self._powers = []
        for pattern in self.patterns:
            length = len(pattern)
            table_size = 16 ** length
            self.weights.append(np.full(table_size, init_value, dtype=np.float32))
            power = np.array(
                [16 ** (length - 1 - i) for i in range(length)], dtype=np.int64
            )
            self._powers.append(power)

        # 变长 pattern 用 -1 填充，方便 Numba 用同一个二维数组处理。
        max_len = max(len(p) for p in self.patterns)
        self._patterns_np = np.full((self.n_tuples, max_len), -1, dtype=np.int64)
        self._powers_np = np.zeros((self.n_tuples, max_len), dtype=np.int64)
        for i, (pattern, power) in enumerate(zip(self.patterns, self._powers)):
            self._patterns_np[i, :len(pattern)] = pattern
            self._powers_np[i, :len(power)] = power

    def _state_array(self, flat_log2: Sequence[int]) -> np.ndarray:
        state = np.asarray(flat_log2, dtype=np.int64).reshape(-1)
        if state.size != 16:
            raise ValueError(f"state 必须是 16 个格子，得到 {state.size}")
        return state

    def evaluate(self, flat_log2: Sequence[int]) -> float:
        state = self._state_array(flat_log2)
        return float(
            _evaluate_jit(
                state, tuple(self.weights), self._powers_np, self._patterns_np
            )
        )

    def update(self, flat_log2: Sequence[int], target: float, alpha: float) -> float:
        state = self._state_array(flat_log2)
        return float(
            _update_jit(
                state,
                float(target),
                float(alpha),
                tuple(self.weights),
                self._powers_np,
                self._patterns_np,
            )
        )

    def save(self, path: str) -> None:
        import model_io

        model_io.save_model(path, self.weights, self.tuple_len, self.patterns)

    @classmethod
    def load(cls, path: str) -> "NTupleNetwork":
        import model_io

        weights, tuple_len, patterns = model_io.load_model(path)
        net = cls(patterns=patterns, tuple_len=tuple_len)
        net.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        return net

    @staticmethod
    def from_config(cfg: ValueConfig) -> "NTupleNetwork":
        if cfg.backend != "numpy":
            raise NotImplementedError(f"Backend '{cfg.backend}' 尚未实现")
        return NTupleNetwork(patterns=cfg.patterns, init_value=cfg.init_value)

    @staticmethod
    def for_tuple_len(tuple_len: int, init_value: float = 0.0) -> "NTupleNetwork":
        return NTupleNetwork(
            patterns=patterns_for(tuple_len),
            init_value=init_value,
            tuple_len=tuple_len,
        )
