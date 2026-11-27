"""2048 游戏引擎 —— 纯确定性，不含随机。

职责：
- 棋盘表示（不可变 4x4 元组）
- 滑动合并（含得分累加）
- 终局判定
- 空位查询

不负责：新方块的生成。这一步由 spawn.py 的 SpawnSource 注入。

坐标约定：grid[r][c]，r 是行（0 在上），c 是列（0 在左）。
afterstate 约定：Board.move() 返回的新 Board 就是 afterstate
（移动合并后、spawn 前），训练时对它的价值做 argmax。
"""

from __future__ import annotations

BOARD_SIZE = 4

# 方向常量（用字符串便于调试）
UP = "up"
DOWN = "down"
LEFT = "left"
RIGHT = "right"
DIRECTIONS = (UP, DOWN, LEFT, RIGHT)


# ---------------------------------------------------------------------------
# 单行滑动合并 —— 四个方向最终都归约到这里
# ---------------------------------------------------------------------------

def _slide_left(row):
    """把一行向左滑动并合并。

    返回 (new_row: tuple, reward: int)。
    reward 是本次合并产生的得分（合并出的数字之和）。
    """
    # 1) 去掉 0，压紧
    tiles = [x for x in row if x != 0]

    # 2) 相邻相同则合并（一次移动里每个方块最多合并一次）
    result = []
    reward = 0
    i = 0
    n = len(tiles)
    while i < n:
        if i + 1 < n and tiles[i] == tiles[i + 1]:
            merged = tiles[i] * 2
            result.append(merged)
            reward += merged
            i += 2
        else:
            result.append(tiles[i])
            i += 1

    # 3) 右侧补 0
    result.extend([0] * (BOARD_SIZE - len(result)))
    return tuple(result), reward


# ---------------------------------------------------------------------------
# Board
# ---------------------------------------------------------------------------

class Board:
    """不可变 2048 棋盘。

    不可变的好处：可以当 dict key、可以安全缓存、不用担心某个地方
    悄悄改了棋盘导致 bug。每次 move 都返回一个全新的 Board。
    """

    __slots__ = ("grid", "score")

    def __init__(self, grid=None, score=0):
        if grid is None:
            self.grid = ((0,) * BOARD_SIZE,) * BOARD_SIZE
        else:
            g = tuple(tuple(int(x) for x in row) for row in grid)
            if len(g) != BOARD_SIZE or any(len(r) != BOARD_SIZE for r in g):
                raise ValueError(
                    f"grid must be {BOARD_SIZE}x{BOARD_SIZE}, "
                    f"got {len(g)} rows"
                )
            self.grid = g
        self.score = int(score)

    # ---- 构造 / 转换 ----

    @classmethod
    def from_flat(cls, flat, score=0):
        """从长度 16 的一维序列构造。"""
        flat = tuple(int(x) for x in flat)
        if len(flat) != BOARD_SIZE * BOARD_SIZE:
            raise ValueError(f"flat must have {BOARD_SIZE**2} values")
        grid = tuple(
            flat[r * BOARD_SIZE:(r + 1) * BOARD_SIZE]
            for r in range(BOARD_SIZE)
        )
        return cls(grid, score)

    def to_flat(self):
        return tuple(v for row in self.grid for v in row)

    def to_flat_log2(self):
        """返回长度 16 的 tuple，值 = log2(tile)，空格=0。

        这是 n-tuple 网络的标准输入格式。
        """
        out = []
        for v in self.to_flat():
            out.append(0 if v == 0 else v.bit_length() - 1)
        return tuple(out)

    def with_tile(self, r, c, value):
        """在空位 (r, c) 放置一个方块，返回新 Board。

        spawn.py 会用到这个方法（把抽到的新方块放上去）。
        要求该位置必须为空；否则抛异常，避免隐式覆盖。
        """
        if self.grid[r][c] != 0:
            raise ValueError(f"cell ({r},{c}) is not empty")
        rows = [list(row) for row in self.grid]
        rows[r][c] = int(value)
        return Board(rows, self.score)

    # ---- 查询 ----

    def empty_cells(self):
        """空位坐标列表 [(r, c), ...]。"""
        return [
            (r, c)
            for r in range(BOARD_SIZE)
            for c in range(BOARD_SIZE)
            if self.grid[r][c] == 0
        ]

    def is_game_over(self):
        """没有空位且任何相邻格都不能合并，则终局。"""
        g = self.grid
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if g[r][c] == 0:
                    return False
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                v = g[r][c]
                if c + 1 < BOARD_SIZE and g[r][c + 1] == v:
                    return False
                if r + 1 < BOARD_SIZE and g[r + 1][c] == v:
                    return False
        return True

    # ---- 动作 ----

    def move(self, direction):
        """执行一次滑动合并。

        返回 (afterstate: Board, reward: int, changed: bool)。
        - afterstate：合并后的新 Board（score 已累加本次得分），还没有 spawn。
        - reward：本次合并得分。
        - changed：棋盘是否发生变化；False 表示该方向无效。
        """
        if direction not in DIRECTIONS:
            raise ValueError(f"invalid direction: {direction!r}")

        g = self.grid

        # 把四个方向统一归约到"每一行向左滑动"
        if direction == LEFT:
            lines = [list(row) for row in g]
        elif direction == RIGHT:
            lines = [list(row)[::-1] for row in g]
        elif direction == UP:
            lines = [list(col) for col in zip(*g)]
        else:  # DOWN
            lines = [list(col)[::-1] for col in zip(*g)]

        new_lines = []
        total_reward = 0
        changed = False
        for line in lines:
            new_line, reward = _slide_left(line)
            total_reward += reward
            if not changed and new_line != tuple(line):
                changed = True
            new_lines.append(new_line)

        if not changed:
            # 无效方向：返回自身副本，不累加得分
            return Board(g, self.score), 0, False

        # 还原方向
        if direction == LEFT:
            new_grid = tuple(new_lines)
        elif direction == RIGHT:
            new_grid = tuple(line[::-1] for line in new_lines)
        elif direction == UP:
            new_grid = tuple(zip(*new_lines))
        else:  # DOWN
            new_grid = tuple(zip(*(line[::-1] for line in new_lines)))

        new_board = Board(new_grid, self.score + total_reward)
        return new_board, total_reward, True

    def can_move(self, direction):
        """该方向是否会产生变化。"""
        _, _, changed = self.move(direction)
        return changed

    # ---- 调试辅助 ----

    def __repr__(self):
        lines = [f"Board(score={self.score})"]
        for row in self.grid:
            lines.append("  " + " ".join(f"{v:5d}" for v in row))
        return "\n".join(lines)

    def __eq__(self, other):
        if not isinstance(other, Board):
            return NotImplemented
        return self.grid == other.grid and self.score == other.score

    def __hash__(self):
        return hash((self.grid, self.score))