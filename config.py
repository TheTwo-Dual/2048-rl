"""集中管理所有可调参数。

三个入口共用：
- train.py      : SpawnConfig + ValueConfig + TrainConfig
- play_fill.py  : ValueConfig（加载模型用）+ 少量搜索参数
- eval.py       : SpawnConfig + EvalConfig

设计原则：
1. 每个 Config 都是 dataclass，默认值就是"能直接跑"的合理配置。
2. 所有随机种子都收在这里，保证可复现。
3. 不在其他文件里出现魔法数字 —— 要调参只改这里。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from spawn import RandomSpawn, SpawnSource


# ---------------------------------------------------------------------------
# SpawnConfig —— 新方块生成策略
# ---------------------------------------------------------------------------

@dataclass
class SpawnConfig:
    """决定 new_episode() 时构造哪种 SpawnSource。

    mode:
      - "fixed"      : p4 固定为 p4_fixed（标准 2048 规则）
      - "randomized" : p4 每局从 p4_range 均匀采样（domain randomization，推荐）
    """
    mode: str = "randomized"
    p4_fixed: float = 0.1
    p4_range: Tuple[float, float] = (0.05, 0.25)
    seed: Optional[int] = None

    def __post_init__(self):
        if self.mode not in ("fixed", "randomized"):
            raise ValueError(f"未知 mode: {self.mode!r}")
        if self.mode == "fixed":
            if not (0.0 <= self.p4_fixed <= 1.0):
                raise ValueError(f"p4_fixed 越界: {self.p4_fixed}")
        else:
            lo, hi = self.p4_range
            if not (0.0 <= lo <= hi <= 1.0):
                raise ValueError(f"p4_range 非法: {self.p4_range}")

    def make_source(self) -> SpawnSource:
        if self.mode == "fixed":
            return RandomSpawn(p4=self.p4_fixed, seed=self.seed)
        return RandomSpawn(p4_range=self.p4_range, seed=self.seed)


# ---------------------------------------------------------------------------
# ValueConfig —— n-tuple 网络结构
# ---------------------------------------------------------------------------

# 每个 pattern 是一组格子索引（0..15，按行优先编号）。
# log2(tile) 值（0..15）作为查表下标。
#
# 这里使用 6-tuple 组合：4 行 + 4 列 + 4 个 2x2 区域。
# 具体哪些 pattern 最好见 Szubert & Jaśkowski (2014)，这只是个可用起点。
DEFAULT_PATTERNS: Tuple[Tuple[int, ...], ...] = (
    # 4 行 (5-tuple)
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8, 9),
    (6, 7, 8, 9, 10),
    (10, 11, 12, 13, 14),
    # 4 列 (5-tuple)
    (0, 4, 8, 12, 1),
    (1, 5, 9, 13, 2),
    (2, 6, 10, 14, 3),
    (3, 7, 11, 15, 0),
    # 4 个 2x2 区域 (4-tuple)
    (0, 1, 4, 5),
    (2, 3, 6, 7),
    (8, 9, 12, 13),
    (10, 11, 14, 15),
)

@dataclass
class ValueConfig:
    patterns: Tuple[Tuple[int, ...], ...] = DEFAULT_PATTERNS
    # 查表初始值。0 表示中性；很小的随机值可以帮助打破对称。
    init_value: float = 0.0
    # 后端："numpy" 现在就能用；"native" 留给未来的 C++/Rust 加速层
    backend: str = "numpy"
    # 存档目录
    model_dir: str = "models"


# ---------------------------------------------------------------------------
# TrainConfig —— 训练超参
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    # 训练总局数
    n_episodes: int = 50_000
    # TD 学习率（afterstate TD 里常用 0.01~0.1）
    alpha: float = 0.001
    # 折扣因子（2048 无限步，通常取 1.0 或接近 1.0）
    gamma: float = 1.0
    # 每隔多少局存一次盘
    save_every: int = 5_000
    # 每隔多少局打印一次进度
    log_every: int = 500
    # 测试/验证时用的固定 p4（用于跟踪"标准规则下"的真实水平）
    eval_p4: float = 0.1
    # 每隔多少局跑一次评测（0 表示不评）
    eval_every: int = 50_000
    # 评测局数
    eval_games: int = 200


# ---------------------------------------------------------------------------
# EvalConfig —— 跨分布评测
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    # 要评测的 p4 取值集合
    p4_values: Tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.25)
    # 每个 p4 下跑多少局
    n_games: int = 500
    seed: Optional[int] = None


# ---------------------------------------------------------------------------
# 便捷构造
# ---------------------------------------------------------------------------

@dataclass
class AppConfig:
    """三个入口共享的总配置。"""
    spawn: SpawnConfig = field(default_factory=SpawnConfig)
    value: ValueConfig = field(default_factory=ValueConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def default_config() -> AppConfig:
    """直接能跑的一套默认配置。"""
    return AppConfig()