"""新方块生成策略 —— 项目中所有随机性的唯一来源。

职责：决定新方块放在哪个空位、值为 2 还是 4。
不负责：滑动合并（那是 engine.py 的事）。

三种实现：
- RandomSpawn   : 训练模式。p4 支持固定值或每局从区间随机采样（domain randomization）。
- OracleSpawn   : 填充模式。外部通过 set_hint() 指定位置和值。
- ScriptedSpawn : 回放模式。从预设序列读取，用于回归测试。

关键约束：
- sample() 必须在移动合并之后、新 Board 生成之前调用（符合 afterstate 语义）。
- 若指定位置已被占用，直接抛异常而不是隐式退回随机空位 —— 保证可复现。
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np

from engine import BOARD_SIZE, Board


# ---------------------------------------------------------------------------
# 抽象基类
# ---------------------------------------------------------------------------

class SpawnSource:
    """新方块来源的抽象接口。

    生命周期约定：
        spawn.new_episode()          # 每局开始时调用一次
        board = create_initial_board(spawn)
        while not board.is_game_over():
            board, _, _ = board.move(direction)   # 得到 afterstate
            board = apply_spawn(board, spawn)     # spawn 一个方块
    """

    def new_episode(self) -> None:
        """通知 spawn 新一局开始。

        RandomSpawn 在这里重新采样 p4；
        OracleSpawn / ScriptedSpawn 重置内部计数器。
        默认实现为空，子类按需覆盖。
        """

    def sample(self, board: Board) -> Tuple[Tuple[int, int], int]:
        """在 board 的空位中决定下一个方块，返回 ((r, c), value)。

        要求 board 至少有一个空位，否则抛 ValueError。
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 训练模式：随机 spawn
# ---------------------------------------------------------------------------

class RandomSpawn(SpawnSource):
    """训练模式使用。

    两种配置方式（二选一）：
    - p4=0.1                   : 固定概率（标准 2048 规则）
    - p4_range=(0.05, 0.25)    : 每局从区间均匀采样一次（domain randomization）

    随机化的粒度是"每局一次"而不是"每步一次"：
    一局之内 p4 保持一致，避免局内分布漂移引入额外方差；
    不同局之间 p4 变化，让价值函数在 [0.05, 0.25] 整个区间上都估得准。
    """

    def __init__(
        self,
        p4: Optional[float] = None,
        p4_range: Optional[Tuple[float, float]] = None,
        seed: Optional[int] = None,
    ):
        if p4 is None and p4_range is None:
            p4 = 0.1  # 默认标准规则
        if p4 is not None and p4_range is not None:
            raise ValueError("p4 和 p4_range 只能二选一")
        if p4 is not None and not (0.0 <= p4 <= 1.0):
            raise ValueError(f"p4 必须在 [0, 1]，得到 {p4}")
        if p4_range is not None:
            lo, hi = p4_range
            if not (0.0 <= lo <= hi <= 1.0):
                raise ValueError(f"p4_range 必须满足 0 <= lo <= hi <= 1，得到 {p4_range}")

        self._p4_fixed = p4
        self._p4_range = p4_range
        self.rng = np.random.default_rng(seed)
        self._p4: float = 0.0
        self.new_episode()  # 避免调用方忘了调

    def new_episode(self) -> None:
        if self._p4_range is not None:
            lo, hi = self._p4_range
            self._p4 = float(self.rng.uniform(lo, hi))
        else:
            self._p4 = float(self._p4_fixed)

    @property
    def p4(self) -> float:
        """当前这一局的 p4。评测时用来记录。"""
        return self._p4

    def sample(self, board: Board) -> Tuple[Tuple[int, int], int]:
        empties = board.empty_cells()
        if not empties:
            raise ValueError("RandomSpawn: board 没有空位")
        idx = int(self.rng.integers(len(empties)))
        pos = empties[idx]
        val = 4 if self.rng.random() < self._p4 else 2
        return pos, val


# ---------------------------------------------------------------------------
# 填充模式：外部指定 hint
# ---------------------------------------------------------------------------

class OracleSpawn(SpawnSource):
    """填充模式使用。

    调用方（play_fill.py）在每次 apply_spawn 之前调用 set_hint()，
    告诉它"这次新方块出现在哪个格子、是 2 还是 4"。

    hint 的坐标语义（必须严格遵守）：
        是"当前动作执行后、spawn 时"棋盘上的空位坐标。
        即：move() 已经完成合并、还没放新方块那一刻的棋盘坐标。

    若 hint 位置已被占用（例如 AI 选的移动恰好占了这个格子），
    sample() 抛 ValueError，调用方应当拒绝该动作、要求重新选择 ——
    绝不隐式退回随机空位，否则填充模式的可复现性就废了。
    """

    def __init__(self):
        self._hint: Optional[Tuple[Tuple[int, int], int]] = None

    def new_episode(self) -> None:
        self._hint = None

    def set_hint(self, pos: Tuple[int, int], value: int) -> None:
        """设置下一次 sample() 返回的结果。"""
        r, c = pos
        if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE):
            raise ValueError(f"hint 坐标越界: ({r}, {c})")
        if value not in (2, 4):
            raise ValueError(f"hint 值必须是 2 或 4，得到 {value}")
        self._hint = ((r, c), int(value))

    def sample(self, board: Board) -> Tuple[Tuple[int, int], int]:
        if self._hint is None:
            raise RuntimeError(
                "OracleSpawn: 调用 sample 前必须先 set_hint(pos, value)"
            )
        pos, val = self._hint
        r, c = pos
        if board.grid[r][c] != 0:
            raise ValueError(
                f"OracleSpawn: hint 位置 ({r},{c}) 已被占用 "
                f"（当前值 {board.grid[r][c]}），请重新选择合法动作"
            )
        self._hint = None  # 消费一次
        return pos, val


# ---------------------------------------------------------------------------
# 回放 / 回归测试：脚本驱动
# ---------------------------------------------------------------------------

class ScriptedSpawn(SpawnSource):
    """从预设序列中按顺序读取 (pos, value)。

    典型来源：把一局游戏实际发生的 spawn 序列导出成列表，
    之后完全复现该局，用于回归测试或 UI 回放。

    序列耗尽后抛 RuntimeError。
    """

    def __init__(self, script: Iterable[Tuple[Tuple[int, int], int]]):
        self._script = [((int(r), int(c)), int(v)) for (r, c), v in script]
        self._cursor = 0

    def new_episode(self) -> None:
        self._cursor = 0

    def sample(self, board: Board) -> Tuple[Tuple[int, int], int]:
        if self._cursor >= len(self._script):
            raise RuntimeError("ScriptedSpawn: 脚本已耗尽")
        pos, val = self._script[self._cursor]
        self._cursor += 1
        r, c = pos
        if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE):
            raise ValueError(f"ScriptedSpawn: 坐标越界 ({r},{c})")
        if board.grid[r][c] != 0:
            raise ValueError(
                f"ScriptedSpawn: 脚本位置 ({r},{c}) 已被占用，"
                f"脚本与游戏轨迹不一致"
            )
        return pos, val

    @property
    def remaining(self) -> int:
        return len(self._script) - self._cursor


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

def apply_spawn(board: Board, spawn: SpawnSource) -> Board:
    """在 board（afterstate）上生成一个新方块，返回带新方块的 Board。"""
    pos, val = spawn.sample(board)
    return board.with_tile(pos[0], pos[1], val)


def create_initial_board(
    spawn: Optional[SpawnSource] = None,
    n_tiles: int = 2,
) -> Board:
    """创建初始棋盘，放 n_tiles 个方块（标准为 2）。

    注意：本函数不会调用 spawn.new_episode()。
    调用方应在创建棋盘之前自行调用一次（训练循环里就是如此），
    以保证初始方块的 p4 与后续本局使用同一个 p4。

    若 spawn=None，则临时使用标准 90/10 随机（仅用于快速试玩）。
    """
    if spawn is None:
        fallback = RandomSpawn(p4=0.1, seed=0)
        fallback.new_episode()
        spawn = fallback
    board = Board()
    for _ in range(n_tiles):
        board = apply_spawn(board, spawn)
    return board