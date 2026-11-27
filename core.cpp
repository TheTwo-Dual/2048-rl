#ifdef _MSC_VER
#pragma warning(disable: 4819)
#pragma warning(disable: 4244)
#endif

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <random>
#include <cmath>
#include <iostream>
#include <omp.h>

namespace py = pybind11;

// ==========================================
// 定义 5-tuple 和 6-tuple 两套模式
// ==========================================
const int PAT_5[12][5] = {
    {0, 1, 2, 3, 4}, {5, 6, 7, 8, 9}, {6, 7, 8, 9, 10}, {10, 11, 12, 13, 14},
    {0, 4, 8, 12, 1}, {1, 5, 9, 13, 2}, {2, 6, 10, 14, 3}, {3, 7, 11, 15, 0},
    {0, 1, 4, 5, -1}, {2, 3, 6, 7, -1}, {8, 9, 12, 13, -1}, {10, 11, 14, 15, -1}
};
const int PAT_6[12][6] = {
    {0, 1, 2, 3, 4, 5}, {4, 5, 6, 7, 8, 9}, {8, 9, 10, 11, 12, 13}, {10, 11, 12, 13, 14, 15},
    {0, 4, 8, 12, 1, 5}, {1, 5, 9, 13, 2, 6}, {2, 6, 10, 14, 3, 7}, {3, 7, 11, 15, 0, 4},
    {0, 1, 4, 5, -1, -1}, {2, 3, 6, 7, -1, -1}, {8, 9, 12, 13, -1, -1}, {10, 11, 14, 15, -1, -1}
};

int TABLE_SIZES[12];
int POWERS[12][6];
int CUR_TUPLE_LEN = 5;
const int (*CUR_PATTERNS)[6] = nullptr;
int (*CUR_PAT_5)[5] = nullptr; // 用于 5-tuple 的指针强转

void init_powers(int tuple_len) {
    CUR_TUPLE_LEN = tuple_len;
    for (int i = 0; i < 12; ++i) {
        int len = 0;
        if (tuple_len == 5) {
            len = (PAT_5[i][4] == -1) ? 4 : 5;
            TABLE_SIZES[i] = (int)std::pow(16, len);
            for (int j = 0; j < len; ++j) {
                int p = 1; for (int k = 0; k < len - 1 - j; ++k) p *= 16;
                POWERS[i][j] = p;
            }
        } else {
            len = (PAT_6[i][5] == -1) ? 4 : 6;
            TABLE_SIZES[i] = (int)std::pow(16, len);
            for (int j = 0; j < len; ++j) {
                int p = 1; for (int k = 0; k < len - 1 - j; ++k) p *= 16;
                POWERS[i][j] = p;
            }
        }
    }
}

void slide_left(const int* row, int* out, int& reward) {
    int out_idx = 0; int i = 0;
    while (i < 4) {
        if (row[i] == 0) { i++; continue; }
        if (i + 1 < 4 && row[i] == row[i+1]) {
            out[out_idx] = row[i] + 1; reward += (1 << out[out_idx]); i += 2;
        } else { out[out_idx] = row[i]; i += 1; }
        out_idx++;
    }
    while (out_idx < 4) out[out_idx++] = 0;
}

bool move_grid(const int* grid, int dir, int* new_grid, int& reward) {
    reward = 0;
    for (int k = 0; k < 16; ++k) new_grid[k] = grid[k];
    int line[4], out[4];
    for (int idx = 0; idx < 4; ++idx) {
        if (dir == 0) { for(int r=0; r<4; r++) line[r] = new_grid[r*4+idx]; slide_left(line, out, reward); for(int r=0; r<4; r++) new_grid[r*4+idx] = out[r]; }
        else if (dir == 1) { for(int r=0; r<4; r++) line[r] = new_grid[(3-r)*4+idx]; slide_left(line, out, reward); for(int r=0; r<4; r++) new_grid[(3-r)*4+idx] = out[r]; }
        else if (dir == 2) { for(int c=0; c<4; c++) line[c] = new_grid[idx*4+c]; slide_left(line, out, reward); for(int c=0; c<4; c++) new_grid[idx*4+c] = out[c]; }
        else if (dir == 3) { for(int c=0; c<4; c++) line[c] = new_grid[idx*4+(3-c)]; slide_left(line, out, reward); for(int c=0; c<4; c++) new_grid[idx*4+(3-c)] = out[c]; }
    }
    for (int i = 0; i < 16; ++i) if (grid[i] != new_grid[i]) return true;
    return false;
}

bool is_game_over(const int* grid) {
    for (int i = 0; i < 16; ++i) if (grid[i] == 0) return false;
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
        int idx = r * 4 + c;
        if (c < 3 && grid[idx] == grid[idx+1]) return false;
        if (r < 3 && grid[idx] == grid[idx+4]) return false;
    }
    return true;
}

class NtupleNet {
public:
    std::vector<std::vector<float>> weights;
    NtupleNet() {
        weights.resize(12);
        for (int i = 0; i < 12; ++i) weights[i].resize(TABLE_SIZES[i], 0.0f);
    }
    void load(const std::vector<std::vector<float>>& w) { weights = w; }
    inline float evaluate(const int* grid) const {
        float val = 0.0f;
        for (int i = 0; i < 12; ++i) {
            int idx = 0;
            for (int j = 0; j < 6; ++j) {
                int p = (CUR_TUPLE_LEN == 5) ? PAT_5[i][j] : PAT_6[i][j];
                if (p == -1) break;
                idx += grid[p] * POWERS[i][j];
            }
            val += weights[i][idx];
        }
        return val;
    }
    void update(const int* grid, float target, float alpha) {
        float current = evaluate(grid);
        float delta = (target - current) * alpha;
        for (int i = 0; i < 12; ++i) {
            int idx = 0;
            for (int j = 0; j < 6; ++j) {
                int p = (CUR_TUPLE_LEN == 5) ? PAT_5[i][j] : PAT_6[i][j];
                if (p == -1) break;
                idx += grid[p] * POWERS[i][j];
            }
            weights[i][idx] += delta;
        }
    }
};

std::pair<int, int> play_episode(NtupleNet& net, float alpha, float p4, std::mt19937& rng) {
    std::uniform_int_distribution<int> pos_dist(0, 15);
    std::uniform_real_distribution<float> rand_01(0.0f, 1.0f);
    int grid[16] = {0};
    for (int i = 0; i < 2; ++i) { int p = pos_dist(rng); while(grid[p] != 0) p = pos_dist(rng); grid[p] = 1; }
    int score = 0; int afterstate[16], next_grid[16];
    while (true) {
        int best_dir = -1; float best_val = -1e9f;
        for (int d = 0; d < 4; ++d) {
            int rw;
            if (move_grid(grid, d, afterstate, rw)) {
                float val = net.evaluate(afterstate);
                if (val > best_val) { best_val = val; best_dir = d; }
            }
        }
        if (best_dir == -1) break;
        int reward;
        move_grid(grid, best_dir, afterstate, reward);
        score += reward;
        for (int k = 0; k < 16; ++k) next_grid[k] = afterstate[k];
        int empty[16]; int empty_cnt = 0;
        for (int i = 0; i < 16; ++i) if (next_grid[i] == 0) empty[empty_cnt++] = i;
        int spawn_idx = empty[pos_dist(rng) % empty_cnt];
        next_grid[spawn_idx] = (rand_01(rng) < p4) ? 2 : 1; 
        float target = reward;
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
    for (int i = 0; i < 16; ++i) if (grid[i] > max_tile) max_tile = grid[i];
    return {score, max_tile};
}

std::tuple<std::vector<std::vector<float>>, std::vector<int>, std::vector<int>> train_parallel(
    std::vector<std::vector<float>> global_weights, int episodes_per_thread, float alpha, float p4_min, float p4_max, int num_threads) 
{
    std::vector<std::vector<std::vector<float>>> local_weights(num_threads);
    std::vector<std::vector<int>> thread_scores(num_threads);
    std::vector<std::vector<int>> thread_max_tiles(num_threads);

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        NtupleNet local_net; local_net.load(global_weights);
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
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < TABLE_SIZES[i]; ++j) {
            float sum = 0;
            for (int t = 0; t < num_threads; ++t) sum += local_weights[t][i][j];
            global_weights[i][j] = sum / num_threads;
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

PYBIND11_MODULE(core, m) {
    m.def("train_parallel", &train_parallel, "Parallel train");
    m.def("get_empty_network", &get_empty_network, "Get empty network");
    m.def("init_powers", &init_powers, "Init powers and sizes");
}