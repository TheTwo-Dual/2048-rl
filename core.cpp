#ifdef _MSC_VER
#pragma warning(disable: 4819)
#pragma warning(disable: 4244)
#endif

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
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

int TABLE_SIZES[N_TUPLES];
int PAT_LENS[N_TUPLES];
int POWERS[N_TUPLES][MAX_TUPLE_LEN];
int CUR_PATTERNS[N_TUPLES][MAX_TUPLE_LEN];
int CUR_TUPLE_LEN = 5;
bool INITIALIZED = false;

void init_powers(int tuple_len) {
    if (tuple_len != 5 && tuple_len != 6) {
        throw std::invalid_argument("tuple_len must be 5 or 6");
    }
    CUR_TUPLE_LEN = tuple_len;

    for (int i = 0; i < N_TUPLES; ++i) {
        int len = 0;
        for (int j = 0; j < MAX_TUPLE_LEN; ++j) {
            int v;
            if (tuple_len == 5) {
                v = (j < 5) ? PAT_5[i][j] : -1;
            } else {
                v = PAT_6[i][j];
            }
            CUR_PATTERNS[i][j] = v;
            if (v != -1) len = j + 1;
        }
        PAT_LENS[i] = len;

        int size = 1;
        for (int k = 0; k < len; ++k) size *= 16;
        TABLE_SIZES[i] = size;

        for (int j = 0; j < MAX_TUPLE_LEN; ++j) POWERS[i][j] = 0;
        for (int j = 0; j < len; ++j) {
            int p = 1;
            for (int k = 0; k < len - 1 - j; ++k) p *= 16;
            POWERS[i][j] = p;
        }
    }
    INITIALIZED = true;
}

void ensure_initialized() {
    if (!INITIALIZED) init_powers(CUR_TUPLE_LEN);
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
    int out_idx = 0;
    int i = 0;
    while (i < 4) {
        if (row[i] == 0) { ++i; continue; }
        if (i + 1 < 4 && row[i] == row[i + 1]) {
            int merged = row[i] + 1;
            reward += (1 << merged);
            out[out_idx++] = merged;
            i += 2;
        } else {
            out[out_idx++] = row[i];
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

// ==========================================
// n-tuple 网络
// ==========================================
class NtupleNet {
public:
    std::vector<std::vector<float>> weights;

    NtupleNet() {
        ensure_initialized();
        weights.resize(N_TUPLES);
        for (int i = 0; i < N_TUPLES; ++i) {
            weights[i].assign(TABLE_SIZES[i], 0.0f);
        }
    }

    void load(const std::vector<std::vector<float>>& w) {
        ensure_initialized();
        if (static_cast<int>(w.size()) != N_TUPLES) {
            throw std::invalid_argument("expected 12 weight tables");
        }
        for (int i = 0; i < N_TUPLES; ++i) {
            if (static_cast<int>(w[i].size()) != TABLE_SIZES[i]) {
                throw std::invalid_argument(
                    "weight table " + std::to_string(i) + " has size " +
                    std::to_string(w[i].size()) + ", expected " +
                    std::to_string(TABLE_SIZES[i]) +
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
            const int* pat = CUR_PATTERNS[i];
            for (int j = 0; j < PAT_LENS[i]; ++j) {
                int v = grid[pat[j]];
                if (v > MAX_LOG2) v = MAX_LOG2;
                idx += v * POWERS[i][j];
            }
            val += weights[i][idx];
        }
        return val;
    }

    void update(const int* grid, float target, float alpha) {
        float current = evaluate(grid);
        float delta = (target - current) * alpha;
        for (int i = 0; i < N_TUPLES; ++i) {
            int idx = 0;
            const int* pat = CUR_PATTERNS[i];
            for (int j = 0; j < PAT_LENS[i]; ++j) {
                int v = grid[pat[j]];
                if (v > MAX_LOG2) v = MAX_LOG2;
                idx += v * POWERS[i][j];
            }
            weights[i][idx] += delta;
        }
    }
};

std::pair<int, int> play_episode(NtupleNet& net, float alpha, float p4, std::mt19937& rng) {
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
        for (int d = 0; d < 4; ++d) {
            int rw;
            if (move_grid(grid, d, afterstate, rw)) {
                float val = net.evaluate(afterstate);
                if (val > best_val) {
                    best_val = val;
                    best_dir = d;
                }
            }
        }
        if (best_dir == -1) break;

        int reward;
        move_grid(grid, best_dir, afterstate, reward);
        score += reward;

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

        float target = static_cast<float>(reward);
        if (!is_game_over(next_grid)) {
            float max_next = -1e9f;
            for (int d = 0; d < 4; ++d) {
                int dummy[16], rw;
                if (move_grid(next_grid, d, dummy, rw)) {
                    float v = net.evaluate(dummy);
                    if (v > max_next) max_next = v;
                }
            }
            target += max_next;
        }
        net.update(afterstate, target, alpha);

        for (int k = 0; k < 16; ++k) grid[k] = next_grid[k];
    }

    int max_tile = 0;
    for (int i = 0; i < 16; ++i) {
        if (grid[i] > max_tile) max_tile = grid[i];
    }
    return {score, max_tile};
}

std::tuple<std::vector<std::vector<float>>, std::vector<int>, std::vector<int>> train_parallel(
    std::vector<std::vector<float>> global_weights,
    int episodes_per_thread,
    float alpha,
    float p4_min,
    float p4_max,
    int num_threads)
{
    if (num_threads < 1) throw std::invalid_argument("num_threads must be >= 1");
    if (episodes_per_thread < 0) throw std::invalid_argument("episodes_per_thread must be >= 0");
    if (!(0.0f <= p4_min && p4_min <= p4_max && p4_max <= 1.0f)) {
        throw std::invalid_argument("require 0 <= p4_min <= p4_max <= 1");
    }

    if (!INITIALIZED) {
        int inferred = 5;
        if (!global_weights.empty()) {
            inferred = tuple_len_from_table_size(global_weights[0].size());
            if (inferred == 0) {
                throw std::invalid_argument(
                    "cannot infer tuple_len from w0 size; call init_powers(5|6) first"
                );
            }
        }
        init_powers(inferred);
    }

    if (static_cast<int>(global_weights.size()) != N_TUPLES) {
        throw std::invalid_argument("expected 12 weight tables");
    }
    for (int i = 0; i < N_TUPLES; ++i) {
        if (static_cast<int>(global_weights[i].size()) != TABLE_SIZES[i]) {
            throw std::invalid_argument(
                "weight table " + std::to_string(i) + " has size " +
                std::to_string(global_weights[i].size()) + ", expected " +
                std::to_string(TABLE_SIZES[i]) +
                " (tuple_len mismatch?)"
            );
        }
    }

    std::vector<std::vector<std::vector<float>>> local_weights(num_threads);
    std::vector<std::vector<int>> thread_scores(num_threads);
    std::vector<std::vector<int>> thread_max_tiles(num_threads);

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        NtupleNet local_net;
        local_net.load(global_weights);
        std::mt19937 rng(42 + tid * 1000);
        std::uniform_real_distribution<float> p4_dist(p4_min, p4_max);

        for (int ep = 0; ep < episodes_per_thread; ++ep) {
            auto res = play_episode(local_net, alpha, p4_dist(rng), rng);
            thread_scores[tid].push_back(res.first);
            thread_max_tiles[tid].push_back(res.second);
        }
        local_weights[tid] = local_net.weights;
    }

    #pragma omp parallel for
    for (int i = 0; i < N_TUPLES; ++i) {
        for (int j = 0; j < TABLE_SIZES[i]; ++j) {
            float sum = 0.0f;
            for (int t = 0; t < num_threads; ++t) sum += local_weights[t][i][j];
            global_weights[i][j] = sum / static_cast<float>(num_threads);
        }
    }

    std::vector<int> flat_scores, flat_max;
    for (int t = 0; t < num_threads; ++t) {
        flat_scores.insert(flat_scores.end(), thread_scores[t].begin(), thread_scores[t].end());
        flat_max.insert(flat_max.end(), thread_max_tiles[t].begin(), thread_max_tiles[t].end());
    }
    return std::make_tuple(global_weights, flat_scores, flat_max);
}

std::vector<std::vector<float>> get_empty_network(int tuple_len) {
    init_powers(tuple_len);
    NtupleNet net;
    return net.weights;
}

std::vector<std::vector<int>> get_patterns(int tuple_len) {
    init_powers(tuple_len);
    std::vector<std::vector<int>> out(N_TUPLES);
    for (int i = 0; i < N_TUPLES; ++i) {
        out[i].assign(CUR_PATTERNS[i], CUR_PATTERNS[i] + PAT_LENS[i]);
    }
    return out;
}

std::vector<int> get_table_sizes() {
    ensure_initialized();
    return std::vector<int>(TABLE_SIZES, TABLE_SIZES + N_TUPLES);
}

PYBIND11_MODULE(core, m) {
    m.def("train_parallel", &train_parallel, py::call_guard<py::gil_scoped_release>(), "Parallel train");
    m.def("get_empty_network", &get_empty_network, "Get empty network");
    m.def("init_powers", &init_powers, "Init powers and sizes");
    m.def("get_patterns", &get_patterns, "Get patterns for a tuple length");
    m.def("get_table_sizes", &get_table_sizes, "Get current table sizes");
    m.def("get_tuple_len", []() { return CUR_TUPLE_LEN; });
}
