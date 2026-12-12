"""Agent —— 封装决策逻辑，支持 Expectimax 深度搜索。"""

from config import is_standard_patterns
from engine import DIRECTIONS, Board
from value import NTupleNetwork

try:
    import core
except ImportError:  # pragma: no cover - 取决于是否编译了扩展
    core = None


class Searcher:
    """C++ Expectimax 搜索器；不可用时抛 RuntimeError，调用方可回退到 Python。"""

    def __init__(self, net: NTupleNetwork):
        if core is None or not hasattr(core, "Searcher"):
            raise RuntimeError("core.Searcher 不可用，请重新编译扩展")
        if not is_standard_patterns(net.patterns, net.tuple_len):
            raise RuntimeError(
                "C++ 搜索器只支持 config.py 中的标准 patterns；"
                "自定义 patterns 请使用 Python 回退搜索"
            )
        self._impl = core.Searcher(net.tuple_len)
        self._impl.set_weights_np(net.weights)

    def best_move(self, board: Board, depth: int = 2) -> tuple[str | None, float]:
        direction, value = self._impl.best_move(board.to_flat_log2(), depth)
        return (None if direction < 0 else DIRECTIONS[direction], value)


def get_best_move(board: Board, net: NTupleNetwork, depth: int = 2) -> tuple[str | None, float]:
    """计算当前棋盘的最佳移动方向。
    
    depth:
      1 = 只看一步
      2 = 预判一步，考虑新方块出现的概率（Expectimax）
      3+ = 更深搜索；C++ 实现在 depth >= 4 时启用置换表
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    best_dir = None
    best_val = -float("inf")

    for d in DIRECTIONS:
        afterstate, reward, changed = board.move(d)
        if not changed:
            continue
        
        # 进入第一层预判：移动后，新方块会随机生成
        val = _expectimax_value(afterstate, net, depth - 1)
        
        if val > best_val:
            best_val = val
            best_dir = d

    return best_dir, best_val


def _expectimax_value(afterstate: Board, net: NTupleNetwork, depth: int) -> float:
    """期望价值计算（Chance Node）：
    遍历所有空位，假设 90% 概率出 2，10% 概率出 4，求加权平均。
    """
    empties = afterstate.empty_cells()
    if not empties or depth == 0:
        return net.evaluate(afterstate.to_flat_log2())

    expected_val = 0.0
    
    # 为了加速，如果空位太多，我们可以采样一部分（或者老老实实全遍历）
    # 标准 Expectimax 是全遍历，这里先全遍历。
    for r, c in empties:
        # 假设出 2
        board_2 = afterstate.with_tile(r, c, 2)
        val_2 = _max_node_value(board_2, net, depth - 1)
        
        # 假设出 4
        board_4 = afterstate.with_tile(r, c, 4)
        val_4 = _max_node_value(board_4, net, depth - 1)
        
        expected_val += (0.9 * val_2 + 0.1 * val_4)

    return expected_val / len(empties)


def _max_node_value(board: Board, net: NTupleNetwork, depth: int) -> float:
    """最大价值计算（Max Node）：
    假设 AI 会选择让局面价值最高的方向。
    """
    if depth == 0:
        return net.evaluate(board.to_flat_log2())
        
    best_val = -float("inf")
    for d in DIRECTIONS:
        afterstate, _, changed = board.move(d)
        if not changed:
            continue
        val = _expectimax_value(afterstate, net, depth - 1)
        if val > best_val:
            best_val = val
            
    if best_val == -float("inf"):
        return net.evaluate(board.to_flat_log2()) # 死局
    return best_val