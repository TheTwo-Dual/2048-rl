"""n-tuple 价值网络 (Numba 极速版)"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
from numba import njit

from config import ValueConfig, DEFAULT_PATTERNS

# ==========================================
# Numba 极速核心运算区
# ==========================================
@njit(cache=True, fastmath=True)
def _evaluate_jit(state, weights, powers, patterns):
    value = 0.0
    for i in range(len(patterns)):
        idx = 0
        for j in range(len(patterns[i])):
            if patterns[i][j] == -1:  # 跳过填充位
                break
            idx += state[patterns[i][j]] * powers[i][j]
        value += weights[i][idx]
    return value

@njit(cache=True, fastmath=True)
def _update_jit(state, target, alpha, weights, powers, patterns):
    current_val = 0.0
    # 先计算当前价值
    for i in range(len(patterns)):
        idx = 0
        for j in range(len(patterns[i])):
            if patterns[i][j] == -1:
                break
            idx += state[patterns[i][j]] * powers[i][j]
        current_val += weights[i][idx]
    
    delta = (target - current_val) * alpha
    
    # 再批量更新
    for i in range(len(patterns)):
        idx = 0
        for j in range(len(patterns[i])):
            if patterns[i][j] == -1:
                break
            idx += state[patterns[i][j]] * powers[i][j]
        weights[i][idx] += delta

# ==========================================
# NTupleNetwork 类
# ==========================================
class NTupleNetwork:
    def __init__(
        self,
        patterns: Sequence[Sequence[int]] = DEFAULT_PATTERNS,
        init_value: float = 0.0,
    ):
        self.patterns = [tuple(p) for p in patterns]
        self.n_tuples = len(self.patterns)

        self.weights = []
        self._powers = []

        for pattern in self.patterns:
            length = len(pattern)
            table_size = 16 ** length
            self.weights.append(np.full(table_size, init_value, dtype=np.float32))
            power = np.array([16 ** (length - 1 - i) for i in range(length)], dtype=np.int64)
            self._powers.append(power)

        # 为了让 Numba 跑得最快，把 list 转成 numpy 2D 数组（变长 pattern 用 -1 填充）
        max_len = max(len(p) for p in self.patterns)
        self._patterns_np = np.full((self.n_tuples, max_len), -1, dtype=np.int64)
        self._powers_np = np.zeros((self.n_tuples, max_len), dtype=np.int64)
        
        for i, (p, pw) in enumerate(zip(self.patterns, self._powers)):
            self._patterns_np[i, :len(p)] = p
            self._powers_np[i, :len(pw)] = pw

    def evaluate(self, flat_log2: Sequence[int]) -> float:
        state = np.asarray(flat_log2, dtype=np.int64)
        return float(_evaluate_jit(state, self.weights, self._powers_np, self._patterns_np))

    def update(self, flat_log2: Sequence[int], target: float, alpha: float) -> float:
        state = np.asarray(flat_log2, dtype=np.int64)
        _update_jit(state, target, alpha, self.weights, self._powers_np, self._patterns_np)
        return 0.0

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {f"w{i}": w for i, w in enumerate(self.weights)}
        
        # 因为 pattern 长度不一，不能直接 np.array，需要转成 object 数组
        patterns_array = np.empty(len(self.patterns), dtype=object)
        patterns_array[:] = self.patterns
        data["patterns"] = patterns_array
        
        np.savez_compressed(path, **data)

    @classmethod
    def load(cls, path: str) -> "NTupleNetwork":
        data = np.load(path, allow_pickle=True)
        patterns = data["patterns"].tolist()
        net = cls(patterns=patterns)
        for i in range(net.n_tuples):
            net.weights[i] = data[f"w{i}"]
            
        # 重新生成 Numba 所需的矩阵
        net._patterns_np = np.full((net.n_tuples, max(len(p) for p in net.patterns)), -1, dtype=np.int64)
        net._powers_np = np.zeros_like(net._patterns_np)
        for i, (p, pw) in enumerate(zip(net.patterns, net._powers)):
            net._patterns_np[i, :len(p)] = p
            net._powers_np[i, :len(pw)] = pw
        return net

    @staticmethod
    def from_config(cfg: ValueConfig) -> "NTupleNetwork":
        if cfg.backend != "numpy":
            raise NotImplementedError(f"Backend '{cfg.backend}' 尚未实现")
        return NTupleNetwork(patterns=cfg.patterns, init_value=cfg.init_value)