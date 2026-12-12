# 2048 强化学习 AI

从零开始、通过自我对弈学习 2048 的 **n-tuple Afterstate TD(0)** 智能体。

- **训练**：C++17 + OpenMP，多线程自我对弈，权重常驻 C++。
- **搜索**：C++ Expectimax，深度 1-5，可用于自动游玩和人类提示。
- **评测**：C++ 并行自我对弈，输出平均分、最大方块分布和达成率。
- **网络**：12 个 n-tuple 查表（8 个 5/6-tuple + 4 个 2x2 4-tuple）。
- **界面 2.0**：深色侧边栏 + 卡片布局，Pygame 棋盘带分数、遮罩和瓷砖动画。
- **工程**：Hogwild 共享权重训练、异步 checkpoint、原子替换写盘。

当前版本：`v2.0.2.0`

---

## 目录

- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [环境与编译](#环境与编译)
- [训练](#训练)
- [游玩](#游玩)
- [界面 2.0](#界面-20)
- [模型评测](#模型评测)
- [算法](#算法)
- [性能](#性能)
- [模型格式](#模型格式)
- [测试](#测试)
- [常见问题](#常见问题)
- [已知限制](#已知限制)
- [更新记录](#更新记录)

---

## 快速开始

```bash
git clone https://github.com/TheTwo-Dual/2048-rl.git
cd 2048-rl

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate

pip install -r requirements.txt
python setup.py build_ext --inplace

# 从零开始训练 5-tuple（4 线程，20 万局）
python train_cpp.py --tuple 5 --threads 4 --episodes 200000

# 启动图形控制台
python main.py

# 训练完成后观看 AI
python play_visual.py

# 评测模型强度
python eval_cpp.py --games 100
```

Windows 下也可以直接双击 `开始训练.bat` 和 `观看AI.bat`。这两个脚本默认使用 `.venv\Scripts\python.exe`，所以请把虚拟环境建在 `.venv`。

仓库不附带训练好的模型（`models/` 已被 `.gitignore` 忽略）。第一次运行时会新建模型；也可以把自己的 `.npz` 放进 `models/`。

---

## 项目结构

```text
2048-rl/
├── core.cpp              C++ n-tuple 网络、OpenMP 训练、Expectimax 搜索、Pybind11 绑定
├── train_cpp.py          命令行训练入口（新建 / 接续训练）
├── main.py               Tkinter 控制台（侧边栏 + 卡片布局）
├── game_ui.py            Pygame 2.0 游戏窗口（统计、遮罩、瓷砖动画）
├── theme.py              共享配色、字体候选与版本号
├── play_visual.py        一键自动游玩入口
├── eval_cpp.py           模型强度评测 CLI（并行自我对弈）
├── engine.py             纯 Python 棋盘引擎（不可变 Board、滑动合并、计分）
├── spawn.py              新方块生成策略（随机 / 指定 / 回放）
├── value.py              Python n-tuple 网络（Numba 可选）
├── agent.py              Expectimax 封装（优先 C++，Python 回退）
├── model_io.py           模型读写、异步 checkpoint、原子替换
├── config.py             参数、5/6-tuple pattern 定义
├── tests/                冒烟测试
├── 开始训练.bat          Windows：启动 train_cpp.py
├── 观看AI.bat            Windows：启动 play_visual.py
└── build_exe.bat         Windows：用 PyInstaller 打包（可选）
```

---

## 环境与编译

要求：

- Python 3.10+（推荐 3.12 / 3.13）
- 支持 OpenMP 的 C++17 编译器
- Tkinter（GUI 需要）
- Pygame（棋盘渲染）
- NumPy、Pybind11

安装依赖：

```bash
pip install -r requirements.txt
python setup.py build_ext --inplace
```

平台说明：

- **Windows**：安装 Visual Studio Build Tools，勾选“使用 C++ 的桌面开发”。
- **Linux**：安装 `g++`；Tkinter 需要 `python3-tk`，例如 `sudo apt install python3-tk`。
- **macOS**：使用 Clang；如果 OpenMP 不可用，需要先安装 `libomp`，或自行调整 `setup.py`。
- 编译成功后根目录会出现 `core*.pyd`（Windows）或 `core*.so`（Linux / macOS）。

`numba` 是可选依赖。没有它时 `value.py` 会自动退回纯 Python / NumPy 实现，功能不变，只是 Python 侧评估和更新会慢一些。训练和 C++ 搜索不依赖 Numba。

---

## 训练

### 命令行训练

```bash
# 接续 models/latest.npz；没有模型时新建 5-tuple
python train_cpp.py

# 从零开始 5-tuple
python train_cpp.py --tuple 5 --threads 4 --episodes 200000

# 6-tuple，8 线程；auto 模式会自动使用 Hogwild
python train_cpp.py --tuple 6 --threads 8 --batch 25

# 从指定快照接续
python train_cpp.py --model models/model_5tuple_ep100000.npz

# 需要旧的 local 同步行为
python train_cpp.py --tuple 6 --sync local
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `models/latest.npz` | 模型路径；不存在则新建 |
| `--tuple` | 沿用模型；新建时 `5` | `5` 或 `6` |
| `--threads` | `4` | OpenMP 线程数，建议不超过物理核心数 |
| `--sync` | `auto` | `auto` / `local` / `hogwild`；6-tuple 自动用 `hogwild` |
| `--batch` | `50` | 每线程每轮局数；一轮总局数 = `batch * threads` |
| `--episodes` | `0` | 累计总训练局数；接续训练时从模型记录的局数继续，`0` 表示无限训练 |
| `--alpha` | `0.001` | TD 学习率 |
| `--p4-min` / `--p4-max` | `0.05` / `0.25` | 每局“出 4”概率的采样区间 |
| `--save-every` | `20000` | 每多少局存一次 checkpoint |
| `--log-every` | `1000` | 每多少局打印一行日志 |

训练特点：

- 权重常驻 C++ `core.Trainer`，不在 Python / C++ 之间反复转换。
- 每局重新采样 `p4`，覆盖 `[p4_min, p4_max]` 的分布。
- `Ctrl+C` 会保存当前进度后退出。
- `--sync auto`：5-tuple 用 `local`（各线程独立副本后平均），6-tuple 用 `hogwild`（共享权重 + 原子更新）。
- checkpoint 由一个后台线程写盘；先写同目录临时文件，再用 `os.replace` 原子替换，避免中断留下半个 `.npz`。

每次存盘会写：

- `models/latest.npz`：默认的接续训练入口。
- `models/model_{tuple}tuple_ep{N}.npz`：按局数命名的快照。

### GUI 训练

```bash
python main.py
```

在“模型训练”页：

- 选择初始模型，或保持“没有找到模型”以新建；
- 选择 `5-tuple` / `6-tuple`；
- 设置 CPU 核心数、总局数、每批局数；
- “Hogwild 共享权重”默认开启，6-tuple 建议保持开启。

注意：GUI 要求“批次局数 >= CPU 核心数”，否则无法启动。

---

## 游玩

```bash
python main.py                 # Tkinter 控制台：自动游玩 / 人类游玩 / 手动填充 / 训练
python play_visual.py          # 直接观看 AI，默认 models/latest.npz，深度 2
python play_visual.py models/model_5tuple_final.npz 3
python play_visual.py models/model_6tuple_final.npz 5
```

`play_visual.py` 的模型选择规则：

1. 传入模型路径时使用该路径；
2. 否则优先 `models/latest.npz`；
3. 再否则使用 `models/` 下最新的 `.npz`。

操作：

| 模式 | 操作 |
|---|---|
| 自动游玩 | `Space` 暂停 / 继续，`R` 重开，`Esc` 退出 |
| 人类游玩 | 方向键或 `WASD` 移动，`H` 开关 AI 提示，`R` 重开，`Esc` 退出 |
| 手动填充 | 左键放 `2`，右键放 `4`，AI 自动走一步，`R` 重开，`Esc` 退出 |

思考深度：

- `1`：最快，只看一步；
- `2`：默认，预判一层新方块；
- `3`：更强，速度仍然很快；
- `4` / `5`：启用置换表的深层搜索，适合追求更强棋力；`5` 明显更慢。

---

## 界面 2.0

`v2.0.1.0` 重做了控制台和游戏窗口：

- 深色侧边栏 + 卡片布局，四个工作区：自动游玩、人类游玩、手动填充、模型训练。
- 游戏窗口显示分数、最佳分、最大方块、步数、当前 `p4` 和模式标签。
- 瓷砖带出现/合并弹入动画；高价值方块使用独立配色。
- 暂停和终局使用半透明遮罩，可直接点击 `RESUME` / `NEW GAME`。
- 训练页增加统计卡、进度条、彩色日志和“停止”按钮。
- 控制台快捷键：`Ctrl+1` 到 `Ctrl+4` 切换页面，`F5` 刷新模型。

---

## 模型评测

`eval_cpp.py` 用 C++ 并行自我对弈评测模型。每局从两个 `2` 开始，按指定 `p4` 生成新方块，每步用 Expectimax 选择最佳动作。

```bash
python eval_cpp.py
python eval_cpp.py --model models/model_5tuple_ep100000.npz --games 200
python eval_cpp.py --p4 0.05,0.1,0.25 --depth 3 --threads 8
python eval_cpp.py --json > eval.json
```

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | 最新模型 | 模型路径；省略时优先 `models/latest.npz` |
| `--games` | `100` | 每个 `p4` 评测的局数 |
| `--p4` | `0.1` | 生成 `4` 的概率；逗号分隔可一次评测多个值 |
| `--depth` | `2` | Expectimax 深度 `1-5` |
| `--threads` | 最多 4 | 并行评测线程数 |
| `--seed` | `0` | 随机种子；相同参数结果可复现 |
| `--json` | 关闭 | 输出 JSON，便于脚本比较多个模型 |

输出包括：

- 平均分、标准差、中位数、P10 / P90、最高分；
- 平均最大方块、最大方块分布；
- 512 / 1024 / 2048 / 4096 / 8192 等方块的达成率。

比较多个模型时，建议固定 `--games`、`--p4`、`--depth` 和 `--seed`。局数越多，均值越稳定。

---

## 算法

### Afterstate TD(0)

每次移动后、尚未生成新方块的棋盘称为 **afterstate**。训练目标为：

```text
target = reward + max_a V(afterstate(next))
```

其中 `gamma = 1.0`。价值函数用 n-tuple 查表网络近似，TD 误差会同时更新当前局面命中的所有表项。

### n-tuple 网络

- 每个 pattern 选取棋盘上的一组格子；
- 把 `log2(tile)` 当作 16 进制位拼成下标；
- 价值 = 12 张查表值之和；
- 5-tuple 使用 8 个 5-tuple + 4 个 2x2 4-tuple；
- 6-tuple 使用 8 个 6-tuple + 4 个 2x2 4-tuple。

`config.py` 中的 `PATTERNS_5` / `PATTERNS_6` 必须与 `core.cpp` 中的定义完全一致，测试会逐项比对。

### Domain randomization

每局从 `[p4_min, p4_max]` 采样“新方块出 4”的概率，而不是固定 10%。这样价值函数在整段分布上都能估得比较准，也能让 AI 适应不同难度。

### Expectimax

游玩时在 C++ 中枚举空位，并按 90% 出 `2`、10% 出 `4` 求期望值。深度 2 表示“走一步 + 一层新方块预判”。C++ 搜索期间会释放 GIL，避免卡住界面。

### 置换表

C++ 搜索在 `depth >= 4` 时启用精确置换表，以 `(棋盘, 剩余深度, 节点类型)` 为键缓存 chance / max 节点的值。同一局面通过不同移动顺序到达时可以复用结果，深层搜索的重复计算明显减少。

### Hogwild

6-tuple 的 8 张 6-tuple 表约 512 MiB，加上 4 张 2x2 表，合计约 540 MB。`local` 模式会为每个线程复制一份权重表，4 线程时内存很容易超过 2 GB。

`hogwild` 模式让所有线程共享同一份权重，用 OpenMP 原子操作读写：

- 不再为每个线程复制约 540 MB 权重；
- 不再在每轮结束时做全表平均；
- 学习效果和吞吐都更好。

### Checkpoint

- 训练线程只负责复制一份权重快照；
- 后台单线程执行 `np.savez_compressed`；
- 写入同目录临时文件；
- 用 `os.replace` 原子替换目标文件；
- 正常退出或 `Ctrl+C` 时等待最后一个 checkpoint 完成。

---

## 性能

以下为开发机上的近似数据，实际结果取决于 CPU、编译器和训练阶段。

### 训练

- 5-tuple、4 线程、`--batch 50`：相比早期逐轮在 Python / C++ 之间转换权重的实现，约 5 倍加速。
- 6-tuple、4 线程、400 局：

| 模式 | 速度 | 峰值内存 |
|---|---:|---:|
| `local` | 约 278 局/秒 | 约 2.6 GB |
| `hogwild` | 约 1046 局/秒 | 约 1.0 GB |

6-tuple 推荐 `--sync auto`（默认）或 `--sync hogwild`。

### 搜索

- 深度 1 的 C++ 搜索比 Python 实现快约三个数量级；
- 深度 2/3 从“明显卡界面”降到可交互水平；
- 深度 4/5 启用置换表。开局 14 空位、5-tuple 权重下，深度 4 约 0.1 ms，深度 5 约 0.7 ms；
  深度 6 从约 22.7 ms 降到约 1.2 ms（本机实测）；
- 没有编译扩展时会自动回退到 Python 实现。

### 训练建议

- `--threads` 不要超过物理核心数；超线程通常收益很小。
- `--batch` 至少等于线程数；6-tuple 建议 `--batch >= 25`。
- 想要更快出结果，先用 5-tuple；追求更强棋力再上 6-tuple。
- 把 `models/` 放在本地 SSD 上，避免 checkpoint 写盘拖慢训练。

---

## 模型格式

模型是 `.npz` 文件，包含：

| 字段 | 类型 | 说明 |
|---|---|---|
| `patterns` | `int16[n_tuples, max_len]` | pattern 定义，`-1` 为填充 |
| `tuple_len` | `int64` | `5` 或 `6` |
| `episodes` | `int64`（可选） | 累计训练局数，用于接续训练命名 |
| `w0..w11` | `float32[16 ** len(pattern)]` | 12 张权重表 |

读取使用 `allow_pickle=False`，不会执行模型文件中的任意代码。

兼容性：

- 旧版只含 `w0..w11` 的模型可以加载：会根据 `w0` 长度推断 tuple 类型，并补齐 pattern。
- 旧模型仍可使用，但早期 C++ 训练的滑动合并语义有误，建议重新训练以获得更好效果。

---

## 测试

```bash
python -m unittest discover -s tests -v
```

当前 **26 个测试**，覆盖：

- 滑动合并、四个方向移动、计分；
- 模型保存 / 加载 / 旧格式迁移；
- 原子替换、临时文件清理和孤儿临时文件过滤；
- 异步 checkpoint；
- C++ / Python pattern 一致性；
- C++ / Python 移动与深度 1-5 搜索一致性；
- C++ 并行模型评测的返回值、方块合法性和多线程确定性；
- `Trainer` 接续训练、Hogwild、单线程一致性；
- 模型累计局数元数据与接续命名；
- 训练批次 RNG 前进、固定 seed 复现、最大方块单位和自定义 pattern 拒绝；
- 搜索深度参数校验。

如果没有编译 `core` 扩展，依赖 C++ 的测试会自动跳过；先运行：

```bash
python setup.py build_ext --inplace
```

---

## 常见问题

### `ModuleNotFoundError: No module named 'core'`

扩展没有编译，或编译产物不在仓库根目录：

```bash
python setup.py build_ext --inplace
```

### `core 扩展版本过旧`

C++ 绑定和 Python 代码不匹配，重新编译：

```bash
python setup.py build_ext --inplace
```

### 编译时报 OpenMP / `-fopenmp` 错误

- Linux：安装 `g++` 和 `libgomp`；
- Windows：使用 MSVC，并安装“使用 C++ 的桌面开发”；
- macOS：安装 `libomp`，或按本机环境调整 `setup.py`。

### `No module named tkinter`

安装系统 Tkinter，例如：

```bash
sudo apt install python3-tk
```

### 启动游玩时提示找不到模型

仓库不附带训练好的模型。先训练，或把 `.npz` 放进 `models/`：

```bash
python train_cpp.py --tuple 5 --threads 4 --episodes 200000
```

### 深度 4/5 太慢

深度 4/5 已启用置换表，但更深的搜索仍会快速增长。自动游玩建议深度 2/3；需要更强提示时再手动切到 4/5。

### Numba 安装失败

Numba 是可选的。可以直接安装最小依赖：

```bash
pip install numpy pybind11 setuptools pygame
```

然后重新编译 `core`。

---

## 已知限制

- C++ 搜索、训练和评测只支持 `config.py` 中的标准 patterns；自定义 patterns 会明确报错，不会静默用错权重。
- 置换表只缓存精确节点，不替代剪枝；深度 6 以上仍会快速增长。
- 6-tuple 每张表 `16^6 = 16,777,216` 个 `float32`，内存占用明显高于 5-tuple。
- 合成出 65536 及以上方块时，查表会把 `log2 > 15` 按 15 处理；计分仍然正确。
- 训练是 CPU 自我对弈，不依赖 GPU。
- 评测结果受随机性影响；比较模型时固定 `--seed` 并增加 `--games`。
- `models/` 不进入版本控制，仓库不提供预训练权重。

---

## 更新记录

| 版本 | 内容 |
|---|---|
| `v2.0.2.0` | 修复训练 RNG 重复、OpenMP 实际线程平均、checkpoint 临时文件、fill 模式随机落子、暂停按钮、关闭保存和接续局数 |
| `v2.0.1.0` | 界面 2.0：深色控制台、卡片布局、游戏统计与遮罩 |
| `v1.0.2.7` | 模型强度评测 CLI；C++ 并行自我对弈 |
| `v1.0.2.6` | C++ Expectimax 置换表；开放深度 4/5 |
| `v1.0.2.5` | checkpoint 原子写入；README 重写 |
| `v1.0.2.4` | checkpoint 异步保存，训练不再被 `savez_compressed` 阻塞 |
| `v1.0.2.3` | Expectimax 搜索迁移到 C++；6-tuple Hogwild 训练；修复滑动合并语义 |
| `v1.0.2.2` | 人类游玩 + AI 提示 |
| `v1.0.2.1` | 训练性能优化，权重常驻 C++ |
| `v1.0.0-alpha` | 初始版本 |
