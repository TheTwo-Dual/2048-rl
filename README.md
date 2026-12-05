# 🚀 2048 强化学习 AI

完全从零开始、通过 **Afterstate TD(0) + n-tuple 查表网络** 自学成才的 2048 AI。

- 训练核心：C++17 + OpenMP，多线程并行自我对弈
- 网络结构：12 个 n-tuple（8 个 5/6-tuple + 4 个 2x2 4-tuple）
- 实战搜索：Expectimax 深度预判（可选 1/2/3 层）
- 界面：Tkinter 控制台 + Pygame 棋盘

---

## 📁 目录结构

| 文件 | 作用 |
|---|---|
| `core.cpp` | C++ n-tuple 网络、OpenMP 并行训练、Pybind11 绑定 |
| `train_cpp.py` | 命令行训练入口（支持接续训练） |
| `main.py` | Tkinter 控制台：训练 / 自动游玩 / 手动填充 |
| `play_visual.py` | 一键自动游玩入口（`观看AI.bat` 调用） |
| `engine.py` | 纯 Python 棋盘引擎（不可变 Board、滑动合并、计分） |
| `spawn.py` | 新方块生成策略（随机 / 指定 / 脚本回放） |
| `value.py` | Python 侧 n-tuple 网络（Numba 可选，缺失时自动退化） |
| `agent.py` | Expectimax 搜索（优先 C++，Python 回退） |
| `config.py` | 参数、5-tuple / 6-tuple pattern 定义 |
| `model_io.py` | 统一的模型读写格式（`.npz`，不依赖 pickle） |
| `tests/` | 冒烟测试（引擎、模型格式、C++ 一致性） |

---

## ⚙️ 环境与编译

需要 Python 3.12+、支持 OpenMP 的 C++ 编译器。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
python setup.py build_ext --inplace
```

- Windows 使用 MSVC，需要安装 “使用 C++ 的桌面开发” 工作负载。
- Linux 需要 `g++`；Tkinter 还需要系统包（例如 `sudo apt install python3-tk`）。
- `numba` 是可选依赖：没有它时 `value.py` 会自动使用纯 Python 实现，功能不变、速度较慢。
- 编译成功后仓库根目录会出现 `core*.pyd`（Windows）或 `core*.so`（Linux）。

---

## 🏋️ 训练

命令行（推荐）：

```bash
# 从零开始 5-tuple，4 线程，训练 20 万局
python train_cpp.py --tuple 5 --threads 4 --episodes 200000

# 接续 models/latest.npz（默认行为）
python train_cpp.py

# 6-tuple
python train_cpp.py --tuple 6 --threads 8 --batch 25
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `models/latest.npz` | 模型路径；不存在则新建 |
| `--tuple` | 沿用模型 / 新建时 5 | `5` 或 `6` |
| `--threads` | `4` | OpenMP 线程数 |
| `--sync` | `auto` | `auto` / `local` / `hogwild`；6-tuple 自动用 `hogwild` |
| `--batch` | `50` | 每线程每轮局数 |
| `--episodes` | `0` | 总局数，0 表示无限 |
| `--alpha` | `0.001` | TD 学习率 |
| `--p4-min/--p4-max` | `0.05/0.25` | 每局出 4 的概率区间 |
| `--save-every` | `20000` | 存盘间隔 |

每次存盘会同时写：

- `models/latest.npz`（供接续训练）
- `models/model_{tuple}tuple_ep{N}.npz`（快照）

GUI 训练：运行 `python main.py`，在“模型训练”页选择结构、核心数和总局数；
“Hogwild 共享权重”默认开启，6-tuple 建议保持开启。

性能提示：

- 训练时权重常驻 C++（`core.Trainer`），每轮不再在 Python list 与 C++ 表之间来回转换；
  5-tuple、4 线程、`--batch 50` 实测约有 5 倍加速。
- 游玩和 AI 提示优先使用 C++ `core.Searcher` 做 Expectimax；深度 2/3 不再明显卡界面，
  没有编译扩展时自动回退到 Python 实现。
- 6-tuple 默认使用 `--sync hogwild`：多线程共享同一份权重、原子更新，不再为每个线程
  复制 288 MB 的权重表。4 线程实测约 278 → 1046 局/秒，峰值内存约 2.6 GB → 1.0 GB。
  需要旧行为时用 `--sync local`。
- checkpoint 由单个后台线程写盘，训练线程只复制一次权重；`savez_compressed` 不再阻塞训练。
  保存时先写同目录临时文件再 `os.replace` 原子替换，中断不会留下半个 npz；
  正常退出时会等待最后一个 checkpoint 写完。
- `--batch` 越大，`local` 模式每轮复制/平均权重的固定开销摊得越薄；6-tuple 建议 `--batch >= 25`。
- C++ 训练已修正“先滑动再合并”的语义，和 Python 引擎一致；旧模型仍可继续使用，
  但建议重新训练以消除旧轨迹的影响。

---

## 🎮 游玩

```bash
python main.py                     # 控制台：自动游玩 / 人类游玩 / 手动填充 / 训练
python play_visual.py              # 直接观看 AI（默认 latest.npz）
python play_visual.py models/model_5tuple_final.npz 2
```

Windows 下也可以双击：

- `开始训练.bat`：启动 `train_cpp.py`
- `观看AI.bat`：启动 `play_visual.py`

操作：

- 自动游玩：`Space` 暂停/继续，`R` 重开，`Esc` 退出
- 人类游玩：方向键或 `WASD` 移动，`H` 开关 AI 提示，`R` 重开，`Esc` 退出
- 手动填充：左键放 `2`，右键放 `4`，AI 自动走一步；`R` 重开

---

## 🧠 算法细节

- **Afterstate TD(0)**：`move()` 后的棋盘（合并完成、尚未生成新方块）作为 afterstate；
  目标值 `target = reward + max_a V(afterstate(next))`，`gamma = 1.0`。
- **n-tuple 网络**：把 pattern 内格子的 `log2(tile)` 当作 16 进制位拼成下标，
  价值为 12 张查表值之和；TD 误差会同时更新所有命中的表项。
- **Domain randomization**：每局从 `[p4_min, p4_max]` 采样“出 4”的概率，
  让价值函数在整个分布上都估得准。
- **Expectimax**：游玩时枚举空位与 2/4（90%/10%），深度 2 表示走一步 + 一层预判。

---

## 📦 模型格式

`.npz` 文件包含：

- `patterns`：`int16` 二维数组，形状 `(12, max_len)`，`-1` 表示填充位
- `tuple_len`：`5` 或 `6`
- `w0..w11`：`float32` 权重表，长度等于 `16 ** len(pattern)`

旧版只含 `w0..w11` 的模型也能加载：会根据 `w0` 长度自动推断 tuple 类型并补齐 pattern。
读取使用 `allow_pickle=False`，不会执行模型文件里的任意代码。

---

## ✅ 测试

```bash
python -m unittest discover -s tests -v
```

测试覆盖：滑动合并、模型保存/加载、旧模型迁移、C++ 与 Python pattern 一致性、
C++ 训练与接续训练。

---

## ⚠️ 已知限制

- `depth=3` 的 Expectimax 没有剪枝/置换表，单步思考可能很慢。
- 6-tuple 每张表 16^6 = 16,777,216 个 float，内存占用明显高于 5-tuple。
- 合成出 65536 及以上方块时，查表会把 `log2 > 15` 按 15 处理；计分仍然正确。
