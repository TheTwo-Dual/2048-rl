#ifdef _MSC_VER
#pragma warning(disable: 4819)
#pragma warning(disable: 4244)
#endif

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <cstring>
#include <cstdint>
#include <atomic>
#include <limits>
#include <unordered_map>
#include <omp.h>

namespace py = pybind11;

// ==========================================
// n-tuple pattern 定义（必须与 config.py 一致）
// ==========================================
const int N_TUPLES = 12;
const int MAX_TUPLE_LEN = 6;
const int MAX_LOG2 = 15;

const int PAT_5[N_TUPLES][5] = {
    {0, 1, 2, 3, 4}, {5, 6, 7, 8, 9}, {6, 7, 8, 9, 10}, {10, 11, 12, 13, 14},
    {0, 4, 8, 12, 1}, {1, 5, 9, 13, 2}, {2, 6, 10, 14, 3}, {3, 7, 11, 15, 0},
    {0, 1, 4, 5, -1}, {2, 3, 6, 7, -1}, {8, 9, 12, 13, -1}, {10, 11, 14, 15, -1}
};
const int PAT_6[N_TUPLES][6] = {
    {0, 1, 2, 3, 4, 5}, {4, 5, 6, 7, 8, 9}, {8, 9, 10, 11, 12, 13}, {10, 11, 12, 13, 14, 15},
    {0, 4, 8, 12, 1, 5}, {1, 5, 9, 13, 2, 6}, {2, 6, 10, 14, 3, 7}, {3, 7, 11, 15, 0, 4},
    {0, 1, 4, 5, -1, -1}, {2, 3, 6, 7, -1, -1}, {8, 9, 12, 13, -1, -1}, {10, 11, 14, 15, -1, -1}
};

struct Layout {
    int tuple_len;
    int patterns[N_TUPLES][MAX_TUPLE_LEN];
    int pat_lens[N_TUPLES];
    int table_sizes[N_TUPLES];
    int powers[N_TUPLES][MAX_TUPLE_LEN];
};

void build_layout(int tuple_len, Layout& layout) {
    if (tuple_len != 5 && tuple_len != 6) {
        throw std::invalid_argument("tuple_len must be 5 or 6");
    }
    layout.tuple_len = tuple_len;

    for (int i = 0; i < N_TUPLES; ++i) {
        int len = 0;
        for (int j = 0; j < MAX_TUPLE_LEN; ++j) {
            int v;
            if (tuple_len == 5) {
                v = (j < 5) ? PAT_5[i][j] : -1;
            } else {
                v = PAT_6[i][j];
            }
            layout.patterns[i][j] = v;
            if (v != -1) len = j + 1;
        }
        layout.pat_lens[i] = len;

        int size = 1;
        for (int k = 0; k < len; ++k) size *= 16;
        layout.table_sizes[i] = size;

        int p = 1;
        for (int j = len - 1; j >= 0; --j) {
            layout.powers[i][j] = p;
            p *= 16;
        }
        for (int j = len; j < MAX_TUPLE_LEN; ++j) {
            layout.powers[i][j] = 0;
        }
    }
}

int CUR_TUPLE_LEN = 5;

void init_powers(int tuple_len) {
    Layout layout;
    build_layout(tuple_len, layout);
    CUR_TUPLE_LEN = tuple_len;
}

int tuple_len_from_table_size(size_t size) {
    size_t s5 = 1, s6 = 1;
    for (int i = 0; i < 5; ++i) s5 *= 16;
    for (int i = 0; i < 6; ++i) s6 *= 16;
    if (size == s6) return 6;
    if (size == s5) return 5;
    return 0;
}

// ==========================================
// 棋盘操作
// ==========================================
void slide_left(const int* row, int* out, int& reward) {
    int compact[4];
    int n = 0;
    for (int i = 0; i < 4; ++i) {
        if (row[i] != 0) compact[n++] = row[i];
    }

    int out_idx = 0;
    int i = 0;
    while (i < n) {
        if (i + 1 < n && compact[i] == compact[i + 1]) {
            int merged = compact[i] + 1;
            reward += (1 << merged);
            out[out_idx++] = merged;
            i += 2;
        } else {
            out[out_idx++] = compact[i];
            ++i;
        }
    }
    while (out_idx < 4) out[out_idx++] = 0;
}

bool move_grid(const int* grid, int dir, int* new_grid, int& reward) {
    reward = 0;
    for (int k = 0; k < 16; ++k) new_grid[k] = grid[k];
    int line[4], out[4];
    for (int idx = 0; idx < 4; ++idx) {
        if (dir == 0) {
            for (int r = 0; r < 4; r++) line[r] = new_grid[r * 4 + idx];
            slide_left(line, out, reward);
            for (int r = 0; r < 4; r++) new_grid[r * 4 + idx] = out[r];
        } else if (dir == 1) {
            for (int r = 0; r < 4; r++) line[r] = new_grid[(3 - r) * 4 + idx];
            slide_left(line, out, reward);
            for (int r = 0; r < 4; r++) new_grid[(3 - r) * 4 + idx] = out[r];
        } else if (dir == 2) {
            for (int c = 0; c < 4; c++) line[c] = new_grid[idx * 4 + c];
            slide_left(line, out, reward);
            for (int c = 0; c < 4; c++) new_grid[idx * 4 + c] = out[c];
        } else {
            for (int c = 0; c < 4; c++) line[c] = new_grid[idx * 4 + (3 - c)];
            slide_left(line, out, reward);
            for (int c = 0; c < 4; c++) new_grid[idx * 4 + (3 - c)] = out[c];
        }
    }
    for (int i = 0; i < 16; ++i) {
        if (grid[i] != new_grid[i]) return true;
    }
    return false;
}

bool is_game_over(const int* grid) {
    for (int i = 0; i < 16; ++i) {
        if (grid[i] == 0) return false;
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            int idx = r * 4 + c;
            if (c < 3 && grid[idx] == grid[idx + 1]) return false;
            if (r < 3 && grid[idx] == grid[idx + 4]) return false;
        }
    }
    return true;
}

std::tuple<std::vector<int>, int, bool> move_grid_py(std::vector<int> grid, int dir) {
    if (grid.size() != 16) {
        throw std::invalid_argument("grid must have 16 log2 values");
    }
    if (dir < 0 || dir > 3) {
        throw std::invalid_argument("direction must be 0..3");
    }
    int after[16];
    int reward = 0;
    bool changed = move_grid(grid.data(), dir, after, reward);
    return {std::vector<int>(after, after + 16), reward, changed};
}

// ==========================================
// n-tuple 网络
// ==========================================
class NtupleNet {
public:
    int tuple_len;
    Layout layout;
    std::vector<std::vector<float>> weights;

    explicit NtupleNet(int tuple_len_ = 5) : tuple_len(tuple_len_) {
        build_layout(tuple_len, layout);
        weights.resize(N_TUPLES);
        for (int i = 0; i < N_TUPLES; ++i) {
            weights[i].assign(layout.table_sizes[i], 0.0f);
        }
    }

    NtupleNet(int tuple_len_, const std::vector<std::vector<float>>& w) : tuple_len(tuple_len_) {
        build_layout(tuple_len, layout);
        load(w);
    }

    void load(const std::vector<std::vector<float>>& w) {
        if (static_cast<int>(w.size()) != N_TUPLES) {
            throw std::invalid_argument("expected 12 weight tables");
        }
        for (int i = 0; i < N_TUPLES; ++i) {
            if (static_cast<int>(w[i].size()) != layout.table_sizes[i]) {
                throw std::invalid_argument(
                    "weight table " + std::to_string(i) + " has size " +
                    std::to_string(w[i].size()) + ", expected " +
                    std::to_string(layout.table_sizes[i]) +
                    " (tuple_len mismatch?)"
                );
            }
        }
        weights = w;
    }

    inline float evaluate(const int* grid) const {
        float val = 0.0f;
        for (int i = 0; i < N_TUPLES; ++i) {
            int idx = 0;
            const int* pat = layout.patterns[i];
            for (int j = 0; j < layout.pat_lens[i]; ++j) {
                int v = grid[pat[j]];
                if (v > MAX_LOG2) v = MAX_LOG2;
                idx += v * layout.powers[i][j];
            }
            val += weights[i][idx];
        }
        return val;
    }

    void update(const int* grid, float target, float alpha) {
        int idxs[N_TUPLES];
        float current = 0.0f;
        for (int i = 0; i < N_TUPLES; ++i) {
            int idx = 0;
            const int* pat = layout.patterns[i];
            for (int j = 0; j < layout.pat_lens[i]; ++j) {
                int v = grid[pat[j]];
                if (v > MAX_LOG2) v = MAX_LOG2;
                idx += v * layout.powers[i][j];
            }
            idxs[i] = idx;
            current += weights[i][idx];
        }
        float delta = (target - current) * alpha;
        for (int i = 0; i < N_TUPLES; ++i) {
            weights[i][idxs[i]] += delta;
        }
    }

    float evaluate_atomic(const int* grid) {
        float val = 0.0f;
        for (int i = 0; i < N_TUPLES; ++i) {
            int idx = 0;
            const int* pat = layout.patterns[i];
            for (int j = 0; j < layout.pat_lens[i]; ++j) {
                int v = grid[pat[j]];
                if (v > MAX_LOG2) v = MAX_LOG2;
                idx += v * layout.powers[i][j];
            }
            float w;
            #pragma omp atomic read
            w = weights[i][idx];
            val += w;
        }
        return val;
    }

    void update_atomic(const int* grid, float target, float alpha) {
        int idxs[N_TUPLES];
        float current = 0.0f;
        for (int i = 0; i < N_TUPLES; ++i) {
            int idx = 0;
            const int* pat = layout.patterns[i];
            for (int j = 0; j < layout.pat_lens[i]; ++j) {
                int v = grid[pat[j]];
                if (v > MAX_LOG2) v = MAX_LOG2;
                idx += v * layout.powers[i][j];
            }
            idxs[i] = idx;
            float w;
            #pragma omp atomic read
            w = weights[i][idx];
            current += w;
        }
        float delta = (target - current) * alpha;
        for (int i = 0; i < N_TUPLES; ++i) {
            #pragma omp atomic
            weights[i][idxs[i]] += delta;
        }
    }
};

template <bool ATOMIC>
std::pair<int, int> play_episode_impl(NtupleNet& net, float alpha, float p4, std::mt19937& rng) {
    std::uniform_int_distribution<int> pos_dist(0, 15);
    std::uniform_real_distribution<float> rand_01(0.0f, 1.0f);

    int grid[16] = {0};
    for (int i = 0; i < 2; ++i) {
        int p = pos_dist(rng);
        while (grid[p] != 0) p = pos_dist(rng);
        grid[p] = 1;
    }

    int score = 0;
    int afterstate[16], next_grid[16];
    while (true) {
        int best_dir = -1;
        float best_val = -1e9f;
        int best_after[16] = {0};
        int best_reward = 0;
        for (int d = 0; d < 4; ++d) {
            int rw;
            if (move_grid(grid, d, afterstate, rw)) {
                float val;
                if constexpr (ATOMIC) { val = net.evaluate_atomic(afterstate); } else { val = net.evaluate(afterstate); }
                if (val > best_val) {
                    best_val = val;
                    best_dir = d;
                    best_reward = rw;
                    for (int k = 0; k < 16; ++k) best_after[k] = afterstate[k];
                }
            }
        }
        if (best_dir == -1) break;

        for (int k = 0; k < 16; ++k) afterstate[k] = best_after[k];
        score += best_reward;

        for (int k = 0; k < 16; ++k) next_grid[k] = afterstate[k];
        int empty[16];
        int empty_cnt = 0;
        for (int i = 0; i < 16; ++i) {
            if (next_grid[i] == 0) empty[empty_cnt++] = i;
        }
        if (empty_cnt == 0) break;

        std::uniform_int_distribution<int> empty_dist(0, empty_cnt - 1);
        int spawn_idx = empty[empty_dist(rng)];
        next_grid[spawn_idx] = (rand_01(rng) < p4) ? 2 : 1;

        float target = static_cast<float>(best_reward);
        bool can_continue = (empty_cnt > 1) || !is_game_over(next_grid);
        if (can_continue) {
            float max_next = -1e9f;
            for (int d = 0; d < 4; ++d) {
                int dummy[16], rw;
                if (move_grid(next_grid, d, dummy, rw)) {
                    float v;
                    if constexpr (ATOMIC) { v = net.evaluate_atomic(dummy); } else { v = net.evaluate(dummy); }
                    if (v > max_next) max_next = v;
                }
            }
            target += max_next;
        }
        if constexpr (ATOMIC) { net.update_atomic(afterstate, target, alpha); } else { net.update(afterstate, target, alpha); }

        for (int k = 0; k < 16; ++k) grid[k] = next_grid[k];
    }

    int max_tile_log2 = 0;
    for (int i = 0; i < 16; ++i) {
        if (grid[i] > max_tile_log2) max_tile_log2 = grid[i];
    }
    return {score, 1 << max_tile_log2};
}

std::pair<int, int> play_episode(NtupleNet& net, float alpha, float p4, std::mt19937& rng) {
    return play_episode_impl<false>(net, alpha, p4, rng);
}

std::pair<int, int> play_episode_hogwild(NtupleNet& net, float alpha, float p4, std::mt19937& rng) {
    return play_episode_impl<true>(net, alpha, p4, rng);
}

std::pair<std::vector<int>, std::vector<int>> flatten_thread_results(
    const std::vector<std::vector<int>>& thread_scores,
    const std::vector<std::vector<int>>& thread_max_tiles)
{
    size_t total = 0;
    for (const auto& scores : thread_scores) total += scores.size();

    std::vector<int> flat_scores, flat_max;
    flat_scores.reserve(total);
    flat_max.reserve(total);
    for (size_t t = 0; t < thread_scores.size(); ++t) {
        flat_scores.insert(flat_scores.end(), thread_scores[t].begin(), thread_scores[t].end());
        flat_max.insert(flat_max.end(), thread_max_tiles[t].begin(), thread_max_tiles[t].end());
    }
    return {std::move(flat_scores), std::move(flat_max)};
}

std::mt19937 make_thread_rng(uint64_t seed, uint64_t batch, int tid) {
    std::seed_seq seq{
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32),
        static_cast<uint32_t>(batch),
        static_cast<uint32_t>(batch >> 32),
        static_cast<uint32_t>(tid)
    };
    return std::mt19937(seq);
}

std::pair<std::vector<int>, std::vector<int>> train_inplace(
    std::vector<std::vector<float>>& global_weights,
    int tuple_len,
    int episodes_per_thread,
    float alpha,
    float p4_min,
    float p4_max,
    int num_threads,
    uint64_t seed = 0,
    uint64_t batch = 0)
{
    if (num_threads < 1) throw std::invalid_argument("num_threads must be >= 1");
    if (episodes_per_thread < 0) throw std::invalid_argument("episodes_per_thread must be >= 0");
    if (!(0.0f <= p4_min && p4_min <= p4_max && p4_max <= 1.0f)) {
        throw std::invalid_argument("require 0 <= p4_min <= p4_max <= 1");
    }

    Layout layout;
    build_layout(tuple_len, layout);

    if (static_cast<int>(global_weights.size()) != N_TUPLES) {
        throw std::invalid_argument("expected 12 weight tables");
    }
    for (int i = 0; i < N_TUPLES; ++i) {
        if (static_cast<int>(global_weights[i].size()) != layout.table_sizes[i]) {
            throw std::invalid_argument(
                "weight table " + std::to_string(i) + " has size " +
                std::to_string(global_weights[i].size()) + ", expected " +
                std::to_string(layout.table_sizes[i]) +
                " (tuple_len mismatch?)"
            );
        }
    }

    CUR_TUPLE_LEN = tuple_len;

    std::vector<NtupleNet> local_nets;
    local_nets.reserve(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        local_nets.emplace_back(tuple_len, global_weights);
    }

    std::vector<std::vector<int>> thread_scores(num_threads);
    std::vector<std::vector<int>> thread_max_tiles(num_threads);
    int active_threads = 1;

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        #pragma omp single
        active_threads = omp_get_num_threads();

        NtupleNet& local_net = local_nets[tid];
        std::mt19937 rng = make_thread_rng(seed, batch, tid);
        std::uniform_real_distribution<float> p4_dist(p4_min, p4_max);

        for (int ep = 0; ep < episodes_per_thread; ++ep) {
            auto res = play_episode(local_net, alpha, p4_dist(rng), rng);
            thread_scores[tid].push_back(res.first);
            thread_max_tiles[tid].push_back(res.second);
        }
    }

    thread_scores.resize(active_threads);
    thread_max_tiles.resize(active_threads);
    const float inv = 1.0f / static_cast<float>(active_threads);
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int i = 0; i < N_TUPLES; ++i) {
        const int size = layout.table_sizes[i];
        float* dst = global_weights[i].data();
        for (int j = 0; j < size; ++j) {
            float sum = 0.0f;
            for (int t = 0; t < active_threads; ++t) {
                sum += local_nets[t].weights[i][j];
            }
            dst[j] = sum * inv;
        }
    }

    return flatten_thread_results(thread_scores, thread_max_tiles);
}


std::pair<std::vector<int>, std::vector<int>> train_hogwild_inplace(
    std::vector<std::vector<float>>& global_weights,
    int tuple_len,
    int episodes_per_thread,
    float alpha,
    float p4_min,
    float p4_max,
    int num_threads,
    uint64_t seed = 0,
    uint64_t batch = 0)
{
    if (num_threads < 1) throw std::invalid_argument("num_threads must be >= 1");
    if (episodes_per_thread < 0) throw std::invalid_argument("episodes_per_thread must be >= 0");
    if (!(0.0f <= p4_min && p4_min <= p4_max && p4_max <= 1.0f)) {
        throw std::invalid_argument("require 0 <= p4_min <= p4_max <= 1");
    }

    Layout layout;
    build_layout(tuple_len, layout);

    if (static_cast<int>(global_weights.size()) != N_TUPLES) {
        throw std::invalid_argument("expected 12 weight tables");
    }
    for (int i = 0; i < N_TUPLES; ++i) {
        if (static_cast<int>(global_weights[i].size()) != layout.table_sizes[i]) {
            throw std::invalid_argument(
                "weight table " + std::to_string(i) + " has size " +
                std::to_string(global_weights[i].size()) + ", expected " +
                std::to_string(layout.table_sizes[i]) +
                " (tuple_len mismatch?)"
            );
        }
    }

    CUR_TUPLE_LEN = tuple_len;
    NtupleNet net(tuple_len, global_weights);

    std::vector<std::vector<int>> thread_scores(num_threads);
    std::vector<std::vector<int>> thread_max_tiles(num_threads);
    int active_threads = 1;

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        #pragma omp single
        active_threads = omp_get_num_threads();

        std::mt19937 rng = make_thread_rng(seed, batch, tid);
        std::uniform_real_distribution<float> p4_dist(p4_min, p4_max);

        for (int ep = 0; ep < episodes_per_thread; ++ep) {
            auto res = play_episode_hogwild(net, alpha, p4_dist(rng), rng);
            thread_scores[tid].push_back(res.first);
            thread_max_tiles[tid].push_back(res.second);
        }
    }

    thread_scores.resize(active_threads);
    thread_max_tiles.resize(active_threads);
    global_weights = net.weights;
    return flatten_thread_results(thread_scores, thread_max_tiles);
}

std::tuple<std::vector<std::vector<float>>, std::vector<int>, std::vector<int>> train_parallel(
    std::vector<std::vector<float>> global_weights,
    int episodes_per_thread,
    float alpha,
    float p4_min,
    float p4_max,
    int num_threads)
{
    int tuple_len = CUR_TUPLE_LEN;
    if (!global_weights.empty()) {
        int inferred = tuple_len_from_table_size(global_weights[0].size());
        if (inferred == 0) {
            throw std::invalid_argument(
                "cannot infer tuple_len from w0 size; call init_powers(5|6) first"
            );
        }
        tuple_len = inferred;
    }

    static std::atomic<uint64_t> call_counter{0};
    auto batch = call_counter.fetch_add(1, std::memory_order_relaxed);
    auto res = train_inplace(
        global_weights, tuple_len, episodes_per_thread, alpha, p4_min, p4_max,
        num_threads, 0, batch
    );
    return {std::move(global_weights), std::move(res.first), std::move(res.second)};
}

std::vector<std::vector<float>> get_empty_network(int tuple_len) {
    init_powers(tuple_len);
    NtupleNet net(tuple_len);
    return net.weights;
}

std::vector<std::vector<int>> get_patterns(int tuple_len) {
    init_powers(tuple_len);
    Layout layout;
    build_layout(tuple_len, layout);
    std::vector<std::vector<int>> out(N_TUPLES);
    for (int i = 0; i < N_TUPLES; ++i) {
        out[i].assign(layout.patterns[i], layout.patterns[i] + layout.pat_lens[i]);
    }
    return out;
}

std::vector<int> get_table_sizes() {
    Layout layout;
    build_layout(CUR_TUPLE_LEN, layout);
    return std::vector<int>(layout.table_sizes, layout.table_sizes + N_TUPLES);
}

// ==========================================
// 训练器：权重常驻 C++，避免每轮和 Python 之间来回转换
// ==========================================
class Trainer {
public:
    NtupleNet net;
    uint64_t seed;
    uint64_t batch_index = 0;

    explicit Trainer(int tuple_len, uint64_t seed_ = 0) : net(tuple_len), seed(seed_) {
        init_powers(tuple_len);
    }

    void set_weights(const std::vector<std::vector<float>>& w) {
        net.load(w);
    }

    std::vector<std::vector<float>> get_weights() const {
        return net.weights;
    }

    void set_weights_np(py::list arrays) {
        if (py::len(arrays) != N_TUPLES) {
            throw std::invalid_argument("expected 12 weight arrays");
        }
        using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;
        for (int i = 0; i < N_TUPLES; ++i) {
            Array arr = Array::ensure(arrays[i]);
            if (!arr) {
                throw std::invalid_argument(
                    "weight array " + std::to_string(i) + " is not a float32 array"
                );
            }
            if (arr.ndim() != 1 || static_cast<int>(arr.size()) != net.layout.table_sizes[i]) {
                throw std::invalid_argument(
                    "weight array " + std::to_string(i) + " has invalid size"
                );
            }
            std::memcpy(
                net.weights[i].data(), arr.data(),
                static_cast<size_t>(arr.size()) * sizeof(float)
            );
        }
    }

    py::list get_weights_np() const {
        py::list out;
        for (const auto& w : net.weights) {
            py::array_t<float> arr(w.size());
            std::memcpy(
                arr.mutable_data(), w.data(),
                w.size() * sizeof(float)
            );
            out.append(arr);
        }
        return out;
    }

    std::tuple<std::vector<int>, std::vector<int>> train(
        int episodes_per_thread,
        float alpha,
        float p4_min,
        float p4_max,
        int num_threads)
    {
        auto res = train_inplace(
            net.weights, net.tuple_len, episodes_per_thread,
            alpha, p4_min, p4_max, num_threads, seed, batch_index++
        );
        return {std::move(res.first), std::move(res.second)};
    }

    std::tuple<std::vector<int>, std::vector<int>> train_hogwild(
        int episodes_per_thread,
        float alpha,
        float p4_min,
        float p4_max,
        int num_threads)
    {
        auto res = train_hogwild_inplace(
            net.weights, net.tuple_len, episodes_per_thread,
            alpha, p4_min, p4_max, num_threads, seed, batch_index++
        );
        return {std::move(res.first), std::move(res.second)};
    }

    std::vector<int> table_sizes() const {
        return std::vector<int>(net.layout.table_sizes, net.layout.table_sizes + N_TUPLES);
    }

    int tuple_len() const {
        return net.tuple_len;
    }
};

// ==========================================
// 搜索置换表：精确缓存 (棋盘, 剩余深度, 节点类型)
// ==========================================
struct SearchStateKey {
    uint64_t a = 0;
    uint64_t b = 0;

    bool operator==(const SearchStateKey& other) const {
        return a == other.a && b == other.b;
    }
};

struct SearchNodeKey {
    SearchStateKey state;
    int depth = 0;
    int type = 0;  // 0 = chance, 1 = max

    bool operator==(const SearchNodeKey& other) const {
        return depth == other.depth && type == other.type && state == other.state;
    }
};

struct SearchNodeKeyHash {
    size_t operator()(const SearchNodeKey& key) const noexcept {
        uint64_t h = key.state.a;
        h ^= key.state.b + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.depth)) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.type)) * 0xbf58476d1ce4e5b9ULL;
        return static_cast<size_t>(h);
    }
};

inline SearchStateKey make_search_state_key(const int* grid) {
    SearchStateKey key;
    for (int i = 0; i < 8; ++i) {
        key.a |= static_cast<uint64_t>(static_cast<uint8_t>(grid[i])) << (i * 8);
    }
    for (int i = 8; i < 16; ++i) {
        key.b |= static_cast<uint64_t>(static_cast<uint8_t>(grid[i])) << ((i - 8) * 8);
    }
    return key;
}

using SearchTable = std::unordered_map<SearchNodeKey, float, SearchNodeKeyHash>;

// ==========================================
// 搜索器：在 C++ 内做 Expectimax，供提示和自动游玩使用
// ==========================================
class Searcher {
public:
    Trainer impl;

    explicit Searcher(int tuple_len) : impl(tuple_len) {}

    void set_weights_np(py::list arrays) {
        impl.set_weights_np(arrays);
    }

    py::list get_weights_np() const {
        return impl.get_weights_np();
    }

    int tuple_len() const {
        return impl.tuple_len();
    }

    std::pair<int, float> best_move(
        py::array_t<int, py::array::c_style | py::array::forcecast> grid,
        int depth) const
    {
        if (depth < 1) {
            throw std::invalid_argument("depth must be >= 1");
        }
        if (grid.ndim() != 1 || grid.size() != 16) {
            throw std::invalid_argument("grid must have 16 log2 values");
        }

        const int* g = grid.data();
        py::gil_scoped_release release;
        return best_move_raw(g, depth);
    }

    std::pair<int, float> best_move_raw(const int* g, int depth) const {
        if (depth < 1) {
            throw std::invalid_argument("depth must be >= 1");
        }
        SearchTable table;
        SearchTable* tt = nullptr;
        if (depth >= 4) {
            table.reserve(4096);
            tt = &table;
        }

        float best_val = -std::numeric_limits<float>::infinity();
        int best_dir = -1;
        int after[16];
        int reward;

        for (int d = 0; d < 4; ++d) {
            if (!move_grid(g, d, after, reward)) {
                continue;
            }
            float val = expectimax_value(after, depth - 1, tt);
            if (val > best_val) {
                best_val = val;
                best_dir = d;
            }
        }
        return {best_dir, best_val};
    }

private:
    float expectimax_value(const int* grid, int depth, SearchTable* tt) const {
        int empty_idx[16];
        int n_empty = 0;
        for (int i = 0; i < 16; ++i) {
            if (grid[i] == 0) {
                empty_idx[n_empty++] = i;
            }
        }
        if (n_empty == 0 || depth <= 0) {
            return impl.net.evaluate(grid);
        }

        SearchNodeKey key;
        if (tt != nullptr) {
            key = {make_search_state_key(grid), depth, 0};
            auto it = tt->find(key);
            if (it != tt->end()) {
                return it->second;
            }
        }

        int next[16];
        float total = 0.0f;
        for (int k = 0; k < n_empty; ++k) {
            std::memcpy(next, grid, sizeof(next));
            next[empty_idx[k]] = 1;  // spawn 2
            total += 0.9f * max_node_value(next, depth - 1, tt);
            next[empty_idx[k]] = 2;  // spawn 4
            total += 0.1f * max_node_value(next, depth - 1, tt);
        }
        float result = total / static_cast<float>(n_empty);
        if (tt != nullptr) {
            tt->emplace(key, result);
        }
        return result;
    }

    float max_node_value(const int* grid, int depth, SearchTable* tt) const {
        if (depth <= 0) {
            return impl.net.evaluate(grid);
        }

        SearchNodeKey key;
        if (tt != nullptr) {
            key = {make_search_state_key(grid), depth, 1};
            auto it = tt->find(key);
            if (it != tt->end()) {
                return it->second;
            }
        }

        float best = -std::numeric_limits<float>::infinity();
        int after[16];
        int reward;
        for (int d = 0; d < 4; ++d) {
            if (!move_grid(grid, d, after, reward)) {
                continue;
            }
            float val = expectimax_value(after, depth - 1, tt);
            if (val > best) {
                best = val;
            }
        }
        if (best == -std::numeric_limits<float>::infinity()) {
            best = impl.net.evaluate(grid);
        }
        if (tt != nullptr) {
            tt->emplace(key, best);
        }
        return best;
    }
};

std::pair<int, int> evaluate_episode(
    const Searcher& searcher,
    float p4,
    int depth,
    std::mt19937& rng)
{
    std::uniform_int_distribution<int> pos_dist(0, 15);
    std::uniform_real_distribution<float> rand_01(0.0f, 1.0f);

    int grid[16] = {0};
    for (int i = 0; i < 2; ++i) {
        int p = pos_dist(rng);
        while (grid[p] != 0) p = pos_dist(rng);
        grid[p] = 1;
    }

    int score = 0;
    int after[16], next_grid[16];
    while (true) {
        auto [best_dir, best_val] = searcher.best_move_raw(grid, depth);
        (void)best_val;
        if (best_dir < 0) break;

        int reward = 0;
        if (!move_grid(grid, best_dir, after, reward)) break;
        score += reward;

        int empty[16];
        int n_empty = 0;
        for (int i = 0; i < 16; ++i) {
            if (after[i] == 0) empty[n_empty++] = i;
        }
        if (n_empty == 0) break;

        std::uniform_int_distribution<int> empty_dist(0, n_empty - 1);
        std::memcpy(next_grid, after, sizeof(next_grid));
        next_grid[empty[empty_dist(rng)]] = (rand_01(rng) < p4) ? 2 : 1;
        std::memcpy(grid, next_grid, sizeof(grid));
    }

    int max_tile_log2 = 0;
    for (int i = 0; i < 16; ++i) {
        if (grid[i] > max_tile_log2) max_tile_log2 = grid[i];
    }
    return {score, 1 << max_tile_log2};
}

std::tuple<std::vector<std::vector<int>>, std::vector<std::vector<int>>>
evaluate_model(
    py::list arrays,
    int tuple_len,
    std::vector<float> p4_values,
    int games,
    int depth,
    int threads,
    int seed)
{
    if (tuple_len != 5 && tuple_len != 6) {
        throw std::invalid_argument("tuple_len must be 5 or 6");
    }
    if (p4_values.empty()) {
        throw std::invalid_argument("p4_values must not be empty");
    }
    if (games < 1) {
        throw std::invalid_argument("games must be >= 1");
    }
    if (depth < 1) {
        throw std::invalid_argument("depth must be >= 1");
    }
    if (threads < 1) {
        throw std::invalid_argument("threads must be >= 1");
    }
    for (float p4 : p4_values) {
        if (!(0.0f <= p4 && p4 <= 1.0f)) {
            throw std::invalid_argument("p4 must be in [0, 1]");
        }
    }

    Searcher searcher(tuple_len);
    searcher.set_weights_np(arrays);

    std::vector<std::vector<int>> scores(p4_values.size(), std::vector<int>(games));
    std::vector<std::vector<int>> max_tiles(p4_values.size(), std::vector<int>(games));

    py::gil_scoped_release release;
    for (size_t pi = 0; pi < p4_values.size(); ++pi) {
        const float p4 = p4_values[pi];
        #pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int game = 0; game < games; ++game) {
            std::seed_seq seq{
                static_cast<uint32_t>(seed),
                static_cast<uint32_t>(pi),
                static_cast<uint32_t>(game)
            };
            std::mt19937 rng(seq);
            auto result = evaluate_episode(searcher, p4, depth, rng);
            scores[pi][game] = result.first;
            max_tiles[pi][game] = result.second;
        }
    }
    return {scores, max_tiles};
}

PYBIND11_MODULE(core, m) {
    m.def("train_parallel", &train_parallel, py::call_guard<py::gil_scoped_release>(), "Parallel train");
    m.def("move", &move_grid_py, py::arg("grid"), py::arg("direction"), "Apply one move");
    m.def(
        "evaluate_model", &evaluate_model,
        py::arg("weights"), py::arg("tuple_len"), py::arg("p4_values"),
        py::arg("games") = 100, py::arg("depth") = 2,
        py::arg("threads") = 1, py::arg("seed") = 0,
        "Evaluate a model with greedy Expectimax self-play; returns (scores, max_tiles)"
    );
    m.def("get_empty_network", &get_empty_network, "Get empty network");
    m.def("init_powers", &init_powers, "Init powers and sizes");
    m.def("get_patterns", &get_patterns, "Get patterns for a tuple length");
    m.def("get_table_sizes", &get_table_sizes, "Get current table sizes");
    m.def("get_tuple_len", []() { return CUR_TUPLE_LEN; });

    py::class_<Trainer>(m, "Trainer")
        .def(
            py::init<int, uint64_t>(),
            py::arg("tuple_len"), py::arg("seed") = 0
        )
        .def(
            "train", &Trainer::train,
            py::call_guard<py::gil_scoped_release>(),
            py::arg("episodes_per_thread"), py::arg("alpha"),
            py::arg("p4_min"), py::arg("p4_max"), py::arg("num_threads"),
            "Train in place and return (scores, max_tiles)"
        )
        .def(
            "train_hogwild", &Trainer::train_hogwild,
            py::call_guard<py::gil_scoped_release>(),
            py::arg("episodes_per_thread"), py::arg("alpha"),
            py::arg("p4_min"), py::arg("p4_max"), py::arg("num_threads"),
            "Train with shared weights and atomic updates; returns (scores, max_tiles)"
        )
        .def("set_weights", &Trainer::set_weights, py::arg("weights"))
        .def("get_weights", &Trainer::get_weights)
        .def("set_weights_np", &Trainer::set_weights_np, py::arg("arrays"))
        .def("get_weights_np", &Trainer::get_weights_np)
        .def("table_sizes", &Trainer::table_sizes)
        .def("tuple_len", &Trainer::tuple_len);

    py::class_<Searcher>(m, "Searcher")
        .def(py::init<int>(), py::arg("tuple_len"))
        .def("set_weights_np", &Searcher::set_weights_np, py::arg("arrays"))
        .def("get_weights_np", &Searcher::get_weights_np)
        .def("tuple_len", &Searcher::tuple_len)
        .def(
            "best_move", &Searcher::best_move,
            py::arg("grid"), py::arg("depth") = 2,
            "Return (direction, value); direction is -1 when no move is legal"
        );
}
