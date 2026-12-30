import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import sacrebleu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common

CPP_SOURCE = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <omp.h>

using namespace std;

static inline uint64_t pack2(uint32_t a, uint32_t b) {
    return (uint64_t(a) << 32) | uint64_t(b);
}

struct Vocab {
    unordered_map<string, uint32_t> w2i;
    vector<string> i2w;
    Vocab() {
        w2i["<NULL>"] = 0; i2w.push_back("<NULL>");
        w2i["<s>"] = 1;    i2w.push_back("<s>");
        w2i["</s>"] = 2;   i2w.push_back("</s>");
    }
    uint32_t add(const string& w) {
        auto it = w2i.find(w);
        if (it != w2i.end()) return it->second;
        uint32_t id = (uint32_t)i2w.size();
        w2i[w] = id;
        i2w.push_back(w);
        return id;
    }
    int64_t get(const string& w) const {
        auto it = w2i.find(w);
        return (it == w2i.end()) ? -1 : (int64_t)it->second;
    }
};

static vector<string> split_ws(const string& line) {
    vector<string> out;
    istringstream iss(line);
    string w;
    while (iss >> w) out.push_back(w);
    return out;
}

struct CSRTransTable {
    uint32_t num_src = 0;
    vector<size_t> row_ptr;
    vector<uint32_t> col_idx;
    vector<float> prob;

    void build_structure(const vector<vector<uint32_t>>& src_sents,
                         const vector<vector<uint32_t>>& tgt_sents,
                         uint32_t src_vocab_sz,
                         uint32_t tgt_vocab_sz) {
        num_src = src_vocab_sz;
        vector<uint64_t> pairs;
        size_t est = 0;
        for (size_t n = 0; n < src_sents.size(); ++n)
            est += (src_sents[n].size() + 1) * tgt_sents[n].size();
        pairs.reserve(min<size_t>(est, 60000000ULL));

        for (size_t n = 0; n < src_sents.size(); ++n) {
            const auto& s = src_sents[n];
            const auto& t = tgt_sents[n];
            for (uint32_t tw : t) {
                pairs.push_back(pack2(0, tw));
                for (uint32_t sw : s) pairs.push_back(pack2(sw, tw));
            }
            if (pairs.size() > 45000000ULL) {
                sort(pairs.begin(), pairs.end());
                pairs.erase(unique(pairs.begin(), pairs.end()), pairs.end());
            }
        }
        sort(pairs.begin(), pairs.end());
        pairs.erase(unique(pairs.begin(), pairs.end()), pairs.end());

        row_ptr.assign(num_src + 1, 0);
        col_idx.resize(pairs.size());
        prob.assign(pairs.size(), 1.0f / float(max<uint32_t>(1, tgt_vocab_sz)));

        for (size_t k = 0; k < pairs.size(); ++k) {
            uint32_t sw = uint32_t(pairs[k] >> 32);
            uint32_t tw = uint32_t(pairs[k] & 0xFFFFFFFFULL);
            col_idx[k] = tw;
            row_ptr[sw + 1]++;
        }
        for (uint32_t i = 0; i < num_src; ++i) row_ptr[i + 1] += row_ptr[i];
    }

    inline int64_t find_edge(uint32_t sw, uint32_t tw) const {
        size_t b = row_ptr[sw], e = row_ptr[sw + 1];
        auto it = lower_bound(col_idx.begin() + b, col_idx.begin() + e, tw);
        return (it != col_idx.begin() + e && *it == tw) ? int64_t(it - col_idx.begin()) : -1;
    }

    inline float get_prob(uint32_t sw, uint32_t tw) const {
        if (sw >= num_src) return 1e-9f;
        int64_t idx = find_edge(sw, tw);
        return (idx >= 0) ? prob[idx] : 1e-9f;
    }
};

static void train_ibm1_diag2(
    CSRTransTable& tbl,
    const vector<vector<uint32_t>>& src_sents,
    const vector<vector<uint32_t>>& tgt_sents,
    int ibm1_iters = 5,
    int diag2_iters = 6,
    float diag_tension = 4.5f,
    float p_null = 0.08f
) {
    const size_t N = src_sents.size();
    const size_t nnz = tbl.prob.size();
    vector<float> counts(nnz, 0.0f);

    int total_iters = ibm1_iters + diag2_iters;
    for (int it = 0; it < total_iters; ++it) {
        bool use_diag = (it >= ibm1_iters);
        fill(counts.begin(), counts.end(), 0.0f);

        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t n = 0; n < N; ++n) {
            const auto& s = src_sents[n];
            const auto& t = tgt_sents[n];
            int m = (int)s.size(), l = (int)t.size();
            if (m == 0 || l == 0) continue;

            vector<int64_t> edges(m + 1);
            vector<float> weights(m + 1);

            for (int j = 0; j < l; ++j) {
                uint32_t tw = t[j];
                double z = 0.0;
                int64_t e0 = tbl.find_edge(0, tw);
                edges[0] = e0;
                float a0 = use_diag ? p_null : (1.0f / float(m + 1));
                float w0 = a0 * ((e0 >= 0) ? tbl.prob[e0] : 1e-9f);
                weights[0] = w0;
                z += w0;

                float rel_j = float(j + 1) / float(l + 1);
                for (int i = 0; i < m; ++i) {
                    int64_t ei = tbl.find_edge(s[i], tw);
                    edges[i + 1] = ei;
                    float ai = use_diag
                        ? ((1.0f - p_null) * expf(-diag_tension * fabsf(float(i + 1) / float(m + 1) - rel_j)))
                        : (1.0f / float(m + 1));
                    float wi = ai * ((ei >= 0) ? tbl.prob[ei] : 1e-9f);
                    weights[i + 1] = wi;
                    z += wi;
                }
                if (z <= 1e-15) continue;
                float inv_z = float(1.0 / z);
                for (int i = 0; i <= m; ++i) {
                    int64_t ei = edges[i];
                    if (ei >= 0) {
                        float c = weights[i] * inv_z;
                        #pragma omp atomic
                        counts[ei] += c;
                    }
                }
            }
        }

        #pragma omp parallel for schedule(dynamic, 1024)
        for (uint32_t sw = 0; sw < tbl.num_src; ++sw) {
            size_t b = tbl.row_ptr[sw], e = tbl.row_ptr[sw + 1];
            double sum_c = 0.0;
            for (size_t k = b; k < e; ++k) sum_c += counts[k];
            if (sum_c > 0.0) {
                double inv = 1.0 / sum_c;
                for (size_t k = b; k < e; ++k)
                    tbl.prob[k] = float(max(double(counts[k]) * inv, 1e-9));
            }
        }
    }
}

static vector<pair<int, int>> grow_diag_final_and(
    int slen, int tlen, const vector<int>& f2e, const vector<int>& e2f
) {
    vector<vector<bool>> A(slen, vector<bool>(tlen, false));
    vector<vector<bool>> unionA(slen, vector<bool>(tlen, false));
    vector<bool> s_al(slen, false), t_al(tlen, false);

    for (int i = 0; i < slen; ++i)
        if (f2e[i] >= 0) unionA[i][f2e[i]] = true;
    for (int j = 0; j < tlen; ++j) {
        if (e2f[j] >= 0) {
            unionA[e2f[j]][j] = true;
            if (f2e[e2f[j]] == j) {
                A[e2f[j]][j] = true;
                s_al[e2f[j]] = true;
                t_al[j] = true;
            }
        }
    }

    const int dx[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    const int dy[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    bool added = true;
    while (added) {
        added = false;
        for (int i = 0; i < slen; ++i) {
            for (int j = 0; j < tlen; ++j) {
                if (!A[i][j]) continue;
                for (int d = 0; d < 8; ++d) {
                    int ni = i + dx[d], nj = j + dy[d];
                    if (ni >= 0 && ni < slen && nj >= 0 && nj < tlen) {
                        if ((!s_al[ni] || !t_al[nj]) && unionA[ni][nj] && !A[ni][nj]) {
                            A[ni][nj] = true;
                            s_al[ni] = true;
                            t_al[nj] = true;
                            added = true;
                        }
                    }
                }
            }
        }
    }
    for (int i = 0; i < slen; ++i)
        for (int j = 0; j < tlen; ++j)
            if (!s_al[i] && !t_al[j] && unionA[i][j] && !A[i][j]) {
                A[i][j] = true; s_al[i] = true; t_al[j] = true;
            }

    vector<pair<int, int>> pts;
    for (int i = 0; i < slen; ++i)
        for (int j = 0; j < tlen; ++j)
            if (A[i][j]) pts.push_back({i, j});
    return pts;
}

struct VecHash {
    size_t operator()(const vector<uint32_t>& v) const noexcept {
        size_t h = 1469598103934665603ULL;
        for (uint32_t x : v) h ^= size_t(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

// 5-gram Interpolated Modified Kneser-Ney Language Model
struct KneserNey5GramLM {
    struct CtxStats {
        uint32_t total = 0, n1 = 0, n2 = 0, n3p = 0;
    };
    uint32_t V = 0;
    uint64_t total_bigram_types = 1;
    vector<uint32_t> uni_cont;

    unordered_map<uint64_t, uint32_t> c2;
    unordered_map<vector<uint32_t>, uint32_t, VecHash> c3, c4, c5;

    vector<CtxStats> ctx1;
    unordered_map<uint64_t, CtxStats> ctx2;
    unordered_map<vector<uint32_t>, CtxStats, VecHash> ctx3, ctx4;
    float D[6][4];

    void train(const vector<vector<uint32_t>>& sents, uint32_t vocab_sz) {
        V = vocab_sz;
        c2.reserve(2500000);
        c3.reserve(4500000);
        c4.reserve(6000000);
        c5.reserve(6000000);

        for (const auto& t : sents) {
            vector<uint32_t> pad = {1, 1, 1, 1};
            pad.insert(pad.end(), t.begin(), t.end());
            pad.push_back(2);
            for (size_t i = 4; i < pad.size(); ++i) {
                c2[pack2(pad[i - 1], pad[i])]++;
                c3[{pad[i - 2], pad[i - 1], pad[i]}]++;
                c4[{pad[i - 3], pad[i - 2], pad[i - 1], pad[i]}]++;
                c5[{pad[i - 4], pad[i - 3], pad[i - 2], pad[i - 1], pad[i]}]++;
            }
        }

        auto compute_D = [&](int order, uint64_t n1, uint64_t n2, uint64_t n3, uint64_t n4) {
            double Y = (n1 + 2.0 * n2 > 0) ? (double(n1) / double(n1 + 2.0 * n2)) : 0.5;
            D[order][1] = float(clamp(1.0 - 2.0 * Y * (double(n2) / max<double>(1.0, n1)), 0.2, 0.95));
            D[order][2] = float(clamp(2.0 - 3.0 * Y * (double(n3) / max<double>(1.0, n2)), 0.4, 1.50));
            D[order][3] = float(clamp(3.0 - 4.0 * Y * (double(n4) / max<double>(1.0, n3)), 0.6, 2.20));
        };

        uni_cont.assign(V, 0);
        ctx1.assign(V, {});
        total_bigram_types = max<size_t>(1, c2.size());
        uint64_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;
        for (const auto& kv : c2) {
            uint32_t u = uint32_t(kv.first >> 32), w = uint32_t(kv.first & 0xFFFFFFFFULL), c = kv.second;
            uni_cont[w]++;
            ctx1[u].total += c;
            if (c == 1) { ctx1[u].n1++; n1++; }
            else if (c == 2) { ctx1[u].n2++; n2++; }
            else { ctx1[u].n3p++; if (c == 3) n3++; else if (c == 4) n4++; }
        }
        compute_D(2, n1, n2, n3, n4);

        ctx2.reserve(c2.size());
        n1 = n2 = n3 = n4 = 0;
        for (const auto& kv : c3) {
            const auto& k = kv.first; uint32_t c = kv.second;
            auto& st = ctx2[pack2(k[0], k[1])];
            st.total += c;
            if (c == 1) { st.n1++; n1++; }
            else if (c == 2) { st.n2++; n2++; }
            else { st.n3p++; if (c == 3) n3++; else if (c == 4) n4++; }
        }
        compute_D(3, n1, n2, n3, n4);

        ctx3.reserve(c3.size());
        n1 = n2 = n3 = n4 = 0;
        for (const auto& kv : c4) {
            const auto& k = kv.first; uint32_t c = kv.second;
            auto& st = ctx3[{k[0], k[1], k[2]}];
            st.total += c;
            if (c == 1) { st.n1++; n1++; }
            else if (c == 2) { st.n2++; n2++; }
            else { st.n3p++; if (c == 3) n3++; else if (c == 4) n4++; }
        }
        compute_D(4, n1, n2, n3, n4);

        ctx4.reserve(c4.size());
        n1 = n2 = n3 = n4 = 0;
        for (const auto& kv : c5) {
            const auto& k = kv.first; uint32_t c = kv.second;
            auto& st = ctx4[{k[0], k[1], k[2], k[3]}];
            st.total += c;
            if (c == 1) { st.n1++; n1++; }
            else if (c == 2) { st.n2++; n2++; }
            else { st.n3p++; if (c == 3) n3++; else if (c == 4) n4++; }
        }
        compute_D(5, n1, n2, n3, n4);
    }

    inline float disc(int order, uint32_t c) const {
        if (c == 0) return 0.0f;
        return D[order][min<uint32_t>(c, 3)];
    }

    inline float prob(uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3, uint32_t w) const {
        float p1 = (w < V) ? ((float(uni_cont[w]) + 0.1f) / (float(total_bigram_types) + 0.1f * float(V)))
                           : (0.1f / (float(total_bigram_types) + 0.1f * float(V)));
        float p2 = p1;
        if (h3 < V && ctx1[h3].total > 0) {
            const auto& st = ctx1[h3];
            auto it = c2.find(pack2(h3, w));
            uint32_t cnt = (it != c2.end()) ? it->second : 0;
            float gamma = (D[2][1] * st.n1 + D[2][2] * st.n2 + D[2][3] * st.n3p) / float(st.total);
            p2 = max(0.0f, float(cnt) - disc(2, cnt)) / float(st.total) + gamma * p1;
        }
        float p3 = p2;
        auto it2 = ctx2.find(pack2(h2, h3));
        if (it2 != ctx2.end() && it2->second.total > 0) {
            const auto& st = it2->second;
            auto it = c3.find({h2, h3, w});
            uint32_t cnt = (it != c3.end()) ? it->second : 0;
            float gamma = (D[3][1] * st.n1 + D[3][2] * st.n2 + D[3][3] * st.n3p) / float(st.total);
            p3 = max(0.0f, float(cnt) - disc(3, cnt)) / float(st.total) + gamma * p2;
        }
        float p4 = p3;
        auto it3 = ctx3.find({h1, h2, h3});
        if (it3 != ctx3.end() && it3->second.total > 0) {
            const auto& st = it3->second;
            auto it = c4.find({h1, h2, h3, w});
            uint32_t cnt = (it != c4.end()) ? it->second : 0;
            float gamma = (D[4][1] * st.n1 + D[4][2] * st.n2 + D[4][3] * st.n3p) / float(st.total);
            p4 = max(0.0f, float(cnt) - disc(4, cnt)) / float(st.total) + gamma * p3;
        }
        float p5 = p4;
        auto it4 = ctx4.find({h0, h1, h2, h3});
        if (it4 != ctx4.end() && it4->second.total > 0) {
            const auto& st = it4->second;
            auto it = c5.find({h0, h1, h2, h3, w});
            uint32_t cnt = (it != c5.end()) ? it->second : 0;
            float gamma = (D[5][1] * st.n1 + D[5][2] * st.n2 + D[5][3] * st.n3p) / float(st.total);
            p5 = max(0.0f, float(cnt) - disc(5, cnt)) / float(st.total) + gamma * p4;
        }
        return logf(max(p5, 1e-12f));
    }
};

struct ExtractedPair {
    vector<uint32_t> sp;
    vector<uint32_t> tp;
    float lex_t_s;
    float lex_s_t;
    uint8_t orient; // 0 = Monotone, 1 = Swap, 2 = Discontinuous
};

struct PhraseEntry {
    vector<uint32_t> tgt;
    float log_phi_ts;
    float log_phi_st;
    float log_lex_ts;
    float log_lex_st;
    float log_msd[3]; // [M, S, D]
    float sort_key;
};

struct DecoderWeights {
    float w_phi_ts = 0.50f;
    float w_phi_st = 0.28f;
    float w_lex_ts = 0.22f;
    float w_lex_st = 0.14f;
    float w_lm     = 0.45f;
    float w_dist   = 0.45f;
    float w_reord  = 0.30f;
    float w_word   = 0.35f;
    float w_phrase = -0.15f;
};

int main(int argc, char** argv) {
    if (argc < 4) {
        cerr << "Usage: mt_iter3_core train_src train_tgt eval_file1:out1 [eval_file2:out2 ...]\n";
        return 1;
    }
    string train_src_path = argv[1];
    string train_tgt_path = argv[2];

    // Mode: argv[3] can be "--server" reading weight configs + input/output paths on stdin!
    bool server_mode = (string(argv[3]) == "--interactive");

    Vocab svoc, tvoc;
    vector<vector<uint32_t>> train_s, train_t;
    {
        ifstream fs(train_src_path), ft(train_tgt_path);
        string ls, lt;
        while (getline(fs, ls) && getline(ft, lt)) {
            auto ws = split_ws(ls);
            auto wt = split_ws(lt);
            if (ws.empty() || wt.empty() || ws.size() > 85 || wt.size() > 85) continue;
            vector<uint32_t> is, it;
            is.reserve(ws.size()); it.reserve(wt.size());
            for (const auto& w : ws) is.push_back(svoc.add(w));
            for (const auto& w : wt) it.push_back(tvoc.add(w));
            train_s.push_back(move(is));
            train_t.push_back(move(it));
        }
    }
    const size_t N = train_s.size();

    CSRTransTable p_t_s, p_s_t;
    p_t_s.build_structure(train_s, train_t, (uint32_t)svoc.i2w.size(), (uint32_t)tvoc.i2w.size());
    p_s_t.build_structure(train_t, train_s, (uint32_t)tvoc.i2w.size(), (uint32_t)svoc.i2w.size());

    train_ibm1_diag2(p_t_s, train_s, train_t, 5, 6, 4.5f, 0.08f);
    train_ibm1_diag2(p_s_t, train_t, train_s, 5, 6, 4.5f, 0.08f);

    KneserNey5GramLM lm;
    lm.train(train_t, (uint32_t)tvoc.i2w.size());

    // Extract up to 6-gram phrases + Lexicalized MSD Reordering statistics!
    const int MAX_PHRASE = 6;
    int nthreads = omp_get_max_threads();
    vector<vector<ExtractedPair>> thread_pairs(nthreads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& out_vec = thread_pairs[tid];
        out_vec.reserve(N * 9 / nthreads + 1024);

        #pragma omp for schedule(dynamic, 256)
        for (size_t n = 0; n < N; ++n) {
            const auto& s = train_s[n];
            const auto& t = train_t[n];
            int m = (int)s.size(), l = (int)t.size();

            vector<int> f2e(m, -1), e2f(l, -1);
            for (int i = 0; i < m; ++i) {
                float best_p = 0.08f * p_s_t.get_prob(0, s[i]);
                int best_j = -1;
                float rel_i = float(i + 1) / float(m + 1);
                for (int j = 0; j < l; ++j) {
                    float p = 0.92f * expf(-4.5f * fabsf(rel_i - float(j + 1) / float(l + 1))) * p_s_t.get_prob(t[j], s[i]);
                    if (p > best_p) { best_p = p; best_j = j; }
                }
                f2e[i] = best_j;
            }
            for (int j = 0; j < l; ++j) {
                float best_p = 0.08f * p_t_s.get_prob(0, t[j]);
                int best_i = -1;
                float rel_j = float(j + 1) / float(l + 1);
                for (int i = 0; i < m; ++i) {
                    float p = 0.92f * expf(-4.5f * fabsf(float(i + 1) / float(m + 1) - rel_j)) * p_t_s.get_prob(s[i], t[j]);
                    if (p > best_p) { best_p = p; best_i = i; }
                }
                e2f[j] = best_i;
            }

            auto pts = grow_diag_final_and(m, l, f2e, e2f);
            if (pts.empty()) continue;

            vector<vector<bool>> A_mat(m, vector<bool>(l, false));
            vector<int> s_min(m, 1e9), s_max(m, -1), t_cnt(l, 0);
            vector<vector<int>> s_to_t(m), t_to_s(l);
            for (auto [i, j] : pts) {
                A_mat[i][j] = true;
                s_min[i] = min(s_min[i], j);
                s_max[i] = max(s_max[i], j);
                t_cnt[j]++;
                s_to_t[i].push_back(j);
                t_to_s[j].push_back(i);
            }

            for (int i1 = 0; i1 < m; ++i1) {
                int j_lo = 1e9, j_hi = -1;
                int max_i2 = min(m, i1 + MAX_PHRASE);
                for (int i2 = i1; i2 < max_i2; ++i2) {
                    if (s_max[i2] >= 0) {
                        j_lo = min(j_lo, s_min[i2]);
                        j_hi = max(j_hi, s_max[i2]);
                    }
                    if (j_hi < 0 || (j_hi - j_lo + 1) > MAX_PHRASE) continue;

                    int inside = 0;
                    for (int ii = i1; ii <= i2; ++ii)
                        for (int jj : s_to_t[ii])
                            if (jj >= j_lo && jj <= j_hi) inside++;
                    int tot_t = 0;
                    for (int jj = j_lo; jj <= j_hi; ++jj) tot_t += t_cnt[jj];
                    if (inside != tot_t || inside == 0) continue;

                    for (int e_lo = j_lo; e_lo >= 0 && (j_hi - e_lo + 1) <= MAX_PHRASE; --e_lo) {
                        if (e_lo < j_lo && t_cnt[e_lo] > 0) break;
                        for (int e_hi = j_hi; e_hi < l && (e_hi - e_lo + 1) <= MAX_PHRASE; ++e_hi) {
                            if (e_hi > j_hi && t_cnt[e_hi] > 0) break;

                            float log_lex_ts = 0.0f;
                            for (int jj = e_lo; jj <= e_hi; ++jj) {
                                int cnt_a = 0; float sum_p = 0.0f;
                                for (int ii : t_to_s[jj])
                                    if (ii >= i1 && ii <= i2) { sum_p += p_t_s.get_prob(s[ii], t[jj]); cnt_a++; }
                                float wp = (cnt_a > 0) ? (sum_p / float(cnt_a)) : p_t_s.get_prob(0, t[jj]);
                                log_lex_ts += logf(max(wp, 1e-9f));
                            }
                            float log_lex_st = 0.0f;
                            for (int ii = i1; ii <= i2; ++ii) {
                                int cnt_a = 0; float sum_p = 0.0f;
                                for (int jj : s_to_t[ii])
                                    if (jj >= e_lo && jj <= e_hi) { sum_p += p_s_t.get_prob(t[jj], s[ii]); cnt_a++; }
                                float wp = (cnt_a > 0) ? (sum_p / float(cnt_a)) : p_s_t.get_prob(0, s[ii]);
                                log_lex_st += logf(max(wp, 1e-9f));
                            }

                            // Lexicalized MSD Orientation relative to previous target token (e_lo - 1)
                            uint8_t orient = 2; // Discontinuous
                            if (e_lo == 0 && i1 == 0) {
                                orient = 0; // Monotone start
                            } else if (e_lo > 0) {
                                if (i1 > 0 && A_mat[i1 - 1][e_lo - 1]) orient = 0;      // Monotone
                                else if (i2 + 1 < m && A_mat[i2 + 1][e_lo - 1]) orient = 1; // Swap
                            }

                            out_vec.push_back({
                                vector<uint32_t>(s.begin() + i1, s.begin() + i2 + 1),
                                vector<uint32_t>(t.begin() + e_lo, t.begin() + e_hi + 1),
                                log_lex_ts, log_lex_st, orient
                            });
                        }
                    }
                }
            }
        }
    }

    struct AggStat {
        uint32_t cnt = 0;
        uint32_t msd[3] = {0, 0, 0};
        float max_lex_ts = -1e30f;
        float max_lex_st = -1e30f;
    };
    struct PairVecHash {
        size_t operator()(const pair<vector<uint32_t>, vector<uint32_t>>& p) const noexcept {
            VecHash vh;
            size_t h1 = vh(p.first), h2 = vh(p.second);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    unordered_map<pair<vector<uint32_t>, vector<uint32_t>>, AggStat, PairVecHash> pair_stats;
    unordered_map<vector<uint32_t>, uint32_t, VecHash> src_cnt, tgt_cnt;
    size_t total_ext = 0;
    for (int th = 0; th < nthreads; ++th) total_ext += thread_pairs[th].size();
    pair_stats.reserve(min<size_t>(total_ext / 2 + 1024, 6500000ULL));
    src_cnt.reserve(2200000);
    tgt_cnt.reserve(2200000);

    for (int th = 0; th < nthreads; ++th) {
        for (auto& ep : thread_pairs[th]) {
            src_cnt[ep.sp]++;
            tgt_cnt[ep.tp]++;
            auto& st = pair_stats[{move(ep.sp), move(ep.tp)}];
            st.cnt++;
            st.msd[ep.orient]++;
            if (ep.lex_t_s > st.max_lex_ts) st.max_lex_ts = ep.lex_t_s;
            if (ep.lex_s_t > st.max_lex_st) st.max_lex_st = ep.lex_s_t;
        }
        vector<ExtractedPair>().swap(thread_pairs[th]);
    }

    unordered_map<vector<uint32_t>, vector<PhraseEntry>, VecHash> phrase_table;
    phrase_table.reserve(src_cnt.size());

    for (const auto& kv : pair_stats) {
        const auto& sp = kv.first.first;
        const auto& tp = kv.first.second;
        const auto& st = kv.second;
        if (st.cnt == 1 && (sp.size() > 3 || tp.size() > 3)) continue;
        uint32_t cs = src_cnt[sp], ct = tgt_cnt[tp];
        float c_disc = max(0.15f, float(st.cnt) - 0.30f);
        float lp_ts = logf(c_disc / float(cs));
        float lp_st = logf(c_disc / float(ct));
        // Smoothed MSD reordering distribution (prior M=0.70, S=0.15, D=0.15 with weight 2.0)
        float denom_msd = float(st.cnt) + 2.0f;
        float lm_m = logf((float(st.msd[0]) + 1.40f) / denom_msd);
        float lm_s = logf((float(st.msd[1]) + 0.30f) / denom_msd);
        float lm_d = logf((float(st.msd[2]) + 0.30f) / denom_msd);
        float sk = 0.50f * lp_ts + 0.25f * lp_st + 0.22f * st.max_lex_ts + 0.12f * st.max_lex_st;
        phrase_table[sp].push_back({tp, lp_ts, lp_st, st.max_lex_ts, st.max_lex_st, {lm_m, lm_s, lm_d}, sk});
    }

    for (uint32_t sw = 3; sw < (uint32_t)svoc.i2w.size(); ++sw) {
        vector<uint32_t> sp = {sw};
        if (phrase_table.find(sp) != phrase_table.end()) continue;
        size_t b = p_t_s.row_ptr[sw], e = p_t_s.row_ptr[sw + 1];
        vector<pair<float, uint32_t>> cands;
        for (size_t k = b; k < e; ++k) {
            uint32_t tw = p_t_s.col_idx[k];
            if (tw > 2 && p_t_s.prob[k] > 0.012f) cands.push_back({p_t_s.prob[k], tw});
        }
        sort(cands.rbegin(), cands.rend());
        for (size_t k = 0; k < min<size_t>(6, cands.size()); ++k) {
            uint32_t tw = cands[k].second;
            float lp_ts = logf(cands[k].first);
            float lp_st = logf(max(p_s_t.get_prob(tw, sw), 1e-7f));
            float sk = 0.72f * lp_ts + 0.37f * lp_st - 0.4f;
            phrase_table[sp].push_back({{tw}, lp_ts, lp_st, lp_ts, lp_st, {logf(0.70f), logf(0.15f), logf(0.15f)}, sk});
        }
    }

    for (auto& kv : phrase_table) {
        auto& vec = kv.second;
        sort(vec.begin(), vec.end(), [](const PhraseEntry& a, const PhraseEntry& b) {
            return a.sort_key > b.sort_key;
        });
        if (vec.size() > 18) vec.resize(18);
    }

    auto decode_file = [&](const string& in_path, const string& out_path, const DecoderWeights& W, int beam_sz) {
        vector<vector<string>> eval_raw;
        {
            ifstream fe(in_path);
            string line;
            while (getline(fe, line)) eval_raw.push_back(split_ws(line));
        }
        vector<string> decoded(eval_raw.size());
        const int DIST_LIMIT = 5;

        auto decode_segment = [&](const vector<string>& ws) -> string {
            int L = (int)ws.size();
            if (L == 0) return "";
            vector<int64_t> sids(L);
            for (int i = 0; i < L; ++i) sids[i] = svoc.get(ws[i]);

            vector<vector<const vector<PhraseEntry>*>> span_phrases(L, vector<const vector<PhraseEntry>*>(MAX_PHRASE + 1, nullptr));
            for (int i = 0; i < L; ++i) {
                vector<uint32_t> sp;
                for (int len = 1; len <= MAX_PHRASE && i + len <= L; ++len) {
                    if (sids[i + len - 1] < 0) break;
                    sp.push_back((uint32_t)sids[i + len - 1]);
                    auto it = phrase_table.find(sp);
                    if (it != phrase_table.end()) span_phrases[i][len] = &(it->second);
                }
            }

            struct Hyp {
                float score;
                uint64_t cov;
                int prev_start;
                int last_end;
                uint32_t h0, h1, h2, h3;
                int prev_stack;
                int prev_idx;
                const vector<uint32_t>* phrase_ptr;
                string oov_word;
            };

            vector<vector<Hyp>> stacks(L + 1);
            stacks[0].push_back({0.0f, 0ULL, -1, 0, 1, 1, 1, 1, -1, -1, nullptr, ""});

            for (int c = 0; c < L; ++c) {
                auto& stk = stacks[c];
                if (stk.empty()) continue;
                sort(stk.begin(), stk.end(), [](const Hyp& a, const Hyp& b) {
                    return a.score > b.score;
                });

                vector<Hyp> pruned;
                pruned.reserve(beam_sz);
                unordered_set<uint64_t> seen_state;
                for (auto& h : stk) {
                    uint64_t st_hash = h.cov ^ (uint64_t(h.h2) * 0x9e3779b97f4a7c15ULL)
                                             ^ (uint64_t(h.h3) * 0xbf58476d1ce4e5b9ULL)
                                             ^ (uint64_t(h.last_end + 1) << 48);
                    if (seen_state.insert(st_hash).second) {
                        pruned.push_back(move(h));
                        if ((int)pruned.size() >= beam_sz) break;
                    }
                }
                stk.swap(pruned);

                for (int hi = 0; hi < (int)stk.size(); ++hi) {
                    const Hyp h = stk[hi];
                    int first_uncov = 0;
                    while (first_uncov < L && ((h.cov >> first_uncov) & 1ULL)) first_uncov++;
                    if (first_uncov >= L) continue;

                    int max_start = min(L - 1, first_uncov + DIST_LIMIT);
                    for (int s_pos = first_uncov; s_pos <= max_start; ++s_pos) {
                        if ((h.cov >> s_pos) & 1ULL) continue;
                        int dist = abs(s_pos - h.last_end);
                        if (s_pos > first_uncov && dist > DIST_LIMIT) continue;

                        bool any_matched = false;
                        for (int len = 1; len <= MAX_PHRASE && s_pos + len <= L; ++len) {
                            if ((h.cov >> (s_pos + len - 1)) & 1ULL) break;
                            if (s_pos > first_uncov && (s_pos + len - first_uncov) > DIST_LIMIT + 1) break;

                            const auto* cands_ptr = span_phrases[s_pos][len];
                            if (!cands_ptr) continue;
                            any_matched = true;
                            uint64_t new_cov = h.cov | (((1ULL << len) - 1ULL) << s_pos);
                            float dist_pen = -W.w_dist * float(dist);

                            int orient = 2;
                            if (s_pos == h.last_end) orient = 0;
                            else if (h.prev_start >= 0 && s_pos + len == h.prev_start) orient = 1;

                            for (const auto& pe : *cands_ptr) {
                                float tm_sc = W.w_phi_ts * pe.log_phi_ts + W.w_phi_st * pe.log_phi_st
                                            + W.w_lex_ts * pe.log_lex_ts + W.w_lex_st * pe.log_lex_st;
                                float sc = h.score + tm_sc + dist_pen + W.w_reord * pe.log_msd[orient]
                                         + W.w_phrase + W.w_word * float(pe.tgt.size());
                                uint32_t w0 = h.h0, w1 = h.h1, w2 = h.h2, w3 = h.h3;
                                for (uint32_t tw : pe.tgt) {
                                    sc += W.w_lm * lm.prob(w0, w1, w2, w3, tw);
                                    w0 = w1; w1 = w2; w2 = w3; w3 = tw;
                                }
                                stacks[c + len].push_back({
                                    sc, new_cov, s_pos, s_pos + len, w0, w1, w2, w3, c, hi, &(pe.tgt), ""
                                });
                            }
                        }

                        if (s_pos == first_uncov && !any_matched && span_phrases[s_pos][1] == nullptr) {
                            uint64_t new_cov = h.cov | (1ULL << s_pos);
                            float dist_pen = -W.w_dist * float(dist);
                            stacks[c + 1].push_back({
                                h.score - 5.5f + dist_pen + W.w_word,
                                new_cov, s_pos, s_pos + 1, h.h0, h.h1, h.h2, h.h3, c, hi, nullptr, ws[s_pos]
                            });
                        }
                    }
                }
            }

            if (stacks[L].empty()) {
                ostringstream oss;
                for (int i = 0; i < L; ++i) { if (i) oss << ' '; oss << ws[i]; }
                return oss.str();
            }

            int best_k = 0;
            float best_sc = -1e30f;
            for (int k = 0; k < (int)stacks[L].size(); ++k) {
                const auto& h = stacks[L][k];
                float sc = h.score + W.w_lm * lm.prob(h.h0, h.h1, h.h2, h.h3, 2) - W.w_dist * float(L - h.last_end);
                if (sc > best_sc) { best_sc = sc; best_k = k; }
            }

            vector<const Hyp*> chain;
            int cur_s = L, cur_i = best_k;
            while (cur_s > 0 && cur_i >= 0) {
                const Hyp* hp = &stacks[cur_s][cur_i];
                chain.push_back(hp);
                int ns = hp->prev_stack, ni = hp->prev_idx;
                cur_s = ns; cur_i = ni;
            }
            reverse(chain.begin(), chain.end());

            ostringstream oss;
            bool first = true;
            for (const Hyp* hp : chain) {
                if (hp->phrase_ptr) {
                    for (uint32_t tw : *(hp->phrase_ptr)) {
                        if (!first) oss << ' ';
                        oss << tvoc.i2w[tw];
                        first = false;
                    }
                } else if (!hp->oov_word.empty()) {
                    if (!first) oss << ' ';
                    oss << hp->oov_word;
                    first = false;
                }
            }
            return oss.str();
        };

        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t idx = 0; idx < eval_raw.size(); ++idx) {
            const auto& ws = eval_raw[idx];
            int L = (int)ws.size();
            if (L <= 60) {
                decoded[idx] = decode_segment(ws);
            } else {
                ostringstream full_out;
                bool first_seg = true;
                for (int off = 0; off < L; ) {
                    int clen = min(52, L - off);
                    if (off + clen < L) {
                        for (int k = clen; k >= max(20, clen - 18); --k) {
                            const string& tk = ws[off + k - 1];
                            if (tk == "," || tk == ";" || tk == ":" || tk == "." || tk == "?" || tk == "!") {
                                clen = k; break;
                            }
                        }
                    }
                    vector<string> sub(ws.begin() + off, ws.begin() + off + clen);
                    off += clen;
                    string seg = decode_segment(sub);
                    if (!seg.empty()) {
                        if (!first_seg) full_out << ' ';
                        full_out << seg;
                        first_seg = false;
                    }
                }
                decoded[idx] = full_out.str();
            }
        }

        ofstream fo(out_path);
        for (const auto& s : decoded) fo << s << "\n";
    };

    if (server_mode) {
        cout << "READY" << endl;
        string cmd;
        while (getline(cin, cmd)) {
            if (cmd == "QUIT" || cmd.empty()) break;
            istringstream iss(cmd);
            string in_p, out_p;
            int beam_sz;
            DecoderWeights W;
            iss >> in_p >> out_p >> beam_sz >> W.w_lm >> W.w_dist >> W.w_reord >> W.w_word >> W.w_phrase >> W.w_phi_st;
            decode_file(in_p, out_p, W, beam_sz);
            cout << "DONE" << endl;
        }
    } else {
        DecoderWeights W;
        string arg = argv[3];
        size_t pos = arg.find(':');
        decode_file(arg.substr(0, pos), arg.substr(pos + 1), W, 30);
    }
    return 0;
}
"""

_FR_APOS_RE = re.compile(
    r"\b([ldjcmtsnqLDJCMTSNQ]|qu|Qu|jusqu|Jusqu|lorsqu|Lorsqu|puisqu|Puisqu|quelqu|Quelqu)'(?=\w)",
    re.UNICODE,
)
_EN_APOS_RE = re.compile(r"(\w)(n't|'s|'re|'ve|'ll|'d|'m)\b", re.IGNORECASE)
_PUNCT_SEP_RE = re.compile(r"([.,!?;:()\[\]{}\"«»„“”])")


def tokenize_mt(text, lang):
    s = text.strip()
    if lang == "fr":
        s = _FR_APOS_RE.sub(r"\1' ", s)
    elif lang == "en":
        s = _EN_APOS_RE.sub(r"\1 \2", s)
    s = _PUNCT_SEP_RE.sub(r" \1 ", s)
    return " ".join(s.split())


def fit_truecaser_and_stem_map(tokenized_sents):
    case_counts = collections.defaultdict(collections.Counter)
    word_freq = collections.Counter()
    after_eos = {".", "!", "?", ":", '"', "«", "„", "(", "["}
    for s in tokenized_sents:
        toks = s.split()
        for i, w in enumerate(toks):
            word_freq[w] += 1
            if i == 0 or (i > 0 and toks[i - 1] in after_eos):
                continue
            if any(c.isalpha() for c in w):
                case_counts[w.lower()][w] += 1

    tc_map = {low: cnts.most_common(1)[0][0] for low, cnts in case_counts.items()}

    # Build morphological 5-char prefix index for OOV inflection backoff strictly from train words (freq >= 3)
    prefix_buckets = collections.defaultdict(list)
    for w, c in word_freq.items():
        if c >= 3 and len(w) >= 5 and w.isalpha() and w.islower():
            prefix_buckets[w[:5]].append((c, w))
    for k in prefix_buckets:
        prefix_buckets[k].sort(reverse=True)
    return tc_map, word_freq, prefix_buckets


def apply_truecase_and_oov_morph(tok_sent, tc_map, known_vocab=None, prefix_buckets=None):
    toks = tok_sent.split()
    if not toks:
        return ""
    after_eos = {".", "!", "?", '"', "«", "„", "("}
    for i, w in enumerate(toks):
        if (i == 0 or toks[i - 1] in after_eos) and w[0].isupper() and not (w.isupper() and len(w) > 1):
            low = w.lower()
            if low in tc_map:
                w = tc_map[low]
                toks[i] = w

        # OOV morphological stem backoff for unseen lowercase inflected words (e.g. "walked" -> "walk")
        if known_vocab is not None and w not in known_vocab:
            low = w.lower()
            if low in known_vocab:
                toks[i] = low
            elif prefix_buckets is not None and len(low) >= 6 and low.isalpha() and w.islower():
                cands = prefix_buckets.get(low[:5])
                if cands:
                    # Pick candidate with longest common prefix and small length delta
                    best_w = None
                    best_sc = -100
                    for freq, cw in cands[:12]:
                        if abs(len(cw) - len(low)) > 3:
                            continue
                        lcp = 0
                        for a, b in zip(low, cw):
                            if a == b:
                                lcp += 1
                            else:
                                break
                        sc = lcp * 10 - abs(len(cw) - len(low)) * 3 + min(freq, 50) * 0.05
                        if sc > best_sc:
                            best_sc = sc
                            best_w = cw
                    if best_w is not None:
                        toks[i] = best_w
    return " ".join(toks)


def detokenize_mt(text, lang):
    toks = text.strip().split()
    if not toks:
        return ""
    out = []
    attach_right = {"(", "[", "{", "«", "„"}
    attach_left = {".", ",", "!", "?", ";", ":", ")", "]", "}", "»", "”"}
    en_clitics = {"n't", "'s", "'re", "'ve", "'ll", "'d", "'m"}
    fr_hyph = {
        "-il", "-elle", "-ils", "-elles", "-on", "-tu", "-vous",
        "-nous", "-je", "-ce", "-là", "-ci", "-même", "-t-il", "-t-elle", "-t-on",
    }
    in_quote = False
    for tok in toks:
        if tok == '"':
            if not in_quote:
                prefix = " " if (out and not out[-1].endswith((" ", "(", "[", "«"))) else ""
                out.append(prefix + '"')
                in_quote = True
            else:
                out.append('"')
                in_quote = False
            continue
        if not out:
            out.append(tok)
            continue
        prev = out[-1]
        if (
            prev in attach_right
            or (prev.endswith('"') and in_quote)
            or (lang == "fr" and prev.endswith("'") and len(prev.lstrip()) <= 8)
        ):
            out.append(tok)
        elif tok in attach_left or tok.lower() in en_clitics:
            out.append(tok)
        elif lang == "fr" and tok.lower() in fr_hyph:
            out.append(tok)
        else:
            out.append(" " + tok)
    res = "".join(out).strip()
    chars = list(res)
    for idx, ch in enumerate(chars):
        if ch.isalpha():
            chars[idx] = ch.upper()
            break
    return "".join(chars)


def ensure_binary():
    bin_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    os.makedirs(bin_dir, exist_ok=True)
    cpp_path = os.path.join(bin_dir, "mt_iter3_core.cpp")
    bin_path = os.path.join(bin_dir, "mt_iter3_core")
    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write(CPP_SOURCE)
    subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", cpp_path, "-o", bin_path],
        check=True,
    )
    return bin_path


def load_mt_dataset(dataset):
    dpath = os.path.join(common.BENCHMARK_ROOT, "machine_translation", dataset)
    if dataset == "multi30k_en_de":
        tr = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
        ev = common.load_jsonl(os.path.join(dpath, "test.jsonl"))
        return [(r["en"], r["de"]) for r in tr], [(r["en"], r["de"]) for r in ev], "en", "de", "test"
    elif dataset == "iwslt2017_en_de":
        tr = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
        ev = common.load_jsonl(os.path.join(dpath, "test.jsonl"))
        return (
            [(r["translation"]["en"], r["translation"]["de"]) for r in tr],
            [(r["translation"]["en"], r["translation"]["de"]) for r in ev],
            "en",
            "de",
            "test",
        )
    elif dataset == "opus_books_en_fr":
        all_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
        with open(os.path.join(dpath, "split_indices.json"), "r", encoding="utf-8") as f:
            splits = json.load(f)
        tr = [all_rows[i] for i in splits["train"]]
        ev = [all_rows[i] for i in splits["test"]]
        return (
            [(r["translation"]["en"], r["translation"]["fr"]) for r in tr],
            [(r["translation"]["en"], r["translation"]["fr"]) for r in ev],
            "en",
            "fr",
            "test",
        )
    raise ValueError(dataset)


def run_mt(dataset, bin_path):
    if common.result_exists(3, "machine_translation", dataset):
        return
    t0 = time.time()
    train_pairs, eval_pairs, src_lang, tgt_lang, eval_split = load_mt_dataset(dataset)

    # 1. Carve 500 internal dev sentences strictly from train_pairs for Coordinate MERT decoder weight tuning!
    import numpy as np
    rng = np.random.RandomState(42)
    dev_indices = set(rng.choice(len(train_pairs), size=500, replace=False).tolist())
    sub_train_pairs = [p for i, p in enumerate(train_pairs) if i not in dev_indices]
    dev_pairs = [train_pairs[i] for i in sorted(dev_indices)]

    work_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    with tempfile.TemporaryDirectory(dir=work_dir) as tmpd:
        # Phase A: Tune log-linear PBSMT weights (w_lm, w_dist, w_reord, w_word, w_phrase, w_phi_st) strictly on internal train-dev!
        sub_tok_src = [tokenize_mt(s, src_lang) for s, _ in sub_train_pairs]
        sub_tok_tgt = [tokenize_mt(t, tgt_lang) for _, t in sub_train_pairs]
        tc_src_sub, freq_sub, pfx_sub = fit_truecaser_and_stem_map(sub_tok_src)
        tc_tgt_sub, _, _ = fit_truecaser_and_stem_map(sub_tok_tgt)

        sub_tc_src = [apply_truecase_and_oov_morph(s, tc_src_sub) for s in sub_tok_src]
        sub_tc_tgt = [apply_truecase_and_oov_morph(t, tc_tgt_sub) for t in sub_tok_tgt]
        known_sub = {w for s in sub_tc_src for w in s.split()}

        dev_tc_src = [apply_truecase_and_oov_morph(tokenize_mt(s, src_lang), tc_src_sub, known_sub, pfx_sub) for s, _ in dev_pairs]
        dev_refs = [t for _, t in dev_pairs]

        f_sub_s = os.path.join(tmpd, "sub.src")
        f_sub_t = os.path.join(tmpd, "sub.tgt")
        f_dev_s = os.path.join(tmpd, "dev.src")
        f_dev_h = os.path.join(tmpd, "dev.hyp")
        with open(f_sub_s, "w", encoding="utf-8") as f:
            f.write("\n".join(sub_tc_src) + "\n")
        with open(f_sub_t, "w", encoding="utf-8") as f:
            f.write("\n".join(sub_tc_tgt) + "\n")
        with open(f_dev_s, "w", encoding="utf-8") as f:
            f.write("\n".join(dev_tc_src) + "\n")

        proc = subprocess.Popen(
            [bin_path, f_sub_s, f_sub_t, "--interactive"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        ready = proc.stdout.readline().strip()
        assert ready == "READY", f"Unexpected decoder header: {ready}"

        def eval_weights_on_dev(w_tuple):
            cmd = f"{f_dev_s} {f_dev_h} 16 {w_tuple[0]:.4f} {w_tuple[1]:.4f} {w_tuple[2]:.4f} {w_tuple[3]:.4f} {w_tuple[4]:.4f} {w_tuple[5]:.4f}\n"
            proc.stdin.write(cmd)
            proc.stdin.flush()
            ack = proc.stdout.readline().strip()
            assert ack == "DONE"
            with open(f_dev_h, "r", encoding="utf-8") as fh:
                hyps_d = [detokenize_mt(l, tgt_lang) for l in fh]
            return float(sacrebleu.corpus_bleu(hyps_d, [dev_refs]).score)

        # Coordinate MERT search over (w_lm, w_dist, w_reord, w_word, w_phrase, w_phi_st)
        best_w = [0.45, 0.45, 0.35, 0.35, -0.15, 0.28]
        best_bleu = eval_weights_on_dev(best_w)
        grids = [
            (3, [0.05, 0.20, 0.35, 0.50, 0.65]),   # w_word (target length / brevity calibration!)
            (0, [0.30, 0.42, 0.55, 0.70]),         # w_lm
            (1, [0.25, 0.45, 0.70, 1.00]),         # w_dist
            (2, [0.15, 0.35, 0.60]),               # w_reord (lexicalized MSD weight)
            (5, [0.15, 0.28, 0.45]),               # w_phi_st
        ]
        for dim, vals in grids:
            cur_val = best_w[dim]
            for v in vals:
                if abs(v - cur_val) < 1e-6:
                    continue
                cand = list(best_w)
                cand[dim] = v
                sc = eval_weights_on_dev(cand)
                if sc > best_bleu:
                    best_bleu = sc
                    best_w = cand
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait()
        print(f"  [{dataset} internal train-dev MERT] best BLEU={best_bleu:.2f}, weights={best_w}", flush=True)

        # Phase B: Fit on 100% of train_pairs and decode official eval_pairs ONCE with beam=32 & tuned weights!
        full_tok_src = [tokenize_mt(s, src_lang) for s, _ in train_pairs]
        full_tok_tgt = [tokenize_mt(t, tgt_lang) for _, t in train_pairs]
        tc_src, _, pfx_full = fit_truecaser_and_stem_map(full_tok_src)
        tc_tgt, _, _ = fit_truecaser_and_stem_map(full_tok_tgt)

        full_tc_src = [apply_truecase_and_oov_morph(s, tc_src) for s in full_tok_src]
        full_tc_tgt = [apply_truecase_and_oov_morph(t, tc_tgt) for t in full_tok_tgt]
        known_full = {w for s in full_tc_src for w in s.split()}
        ev_tc_src = [apply_truecase_and_oov_morph(tokenize_mt(s, src_lang), tc_src, known_full, pfx_full) for s, _ in eval_pairs]

        f_tr_s = os.path.join(tmpd, "full.src")
        f_tr_t = os.path.join(tmpd, "full.tgt")
        f_ev_s = os.path.join(tmpd, "eval.src")
        f_ev_h = os.path.join(tmpd, "eval.hyp")
        with open(f_tr_s, "w", encoding="utf-8") as f:
            f.write("\n".join(full_tc_src) + "\n")
        with open(f_tr_t, "w", encoding="utf-8") as f:
            f.write("\n".join(full_tc_tgt) + "\n")
        with open(f_ev_s, "w", encoding="utf-8") as f:
            f.write("\n".join(ev_tc_src) + "\n")

        proc_full = subprocess.Popen(
            [bin_path, f_tr_s, f_tr_t, "--interactive"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        assert proc_full.stdout.readline().strip() == "READY"
        cmd_ev = f"{f_ev_s} {f_ev_h} 32 {best_w[0]:.4f} {best_w[1]:.4f} {best_w[2]:.4f} {best_w[3]:.4f} {best_w[4]:.4f} {best_w[5]:.4f}\nQUIT\n"
        proc_full.stdin.write(cmd_ev)
        proc_full.stdin.flush()
        assert proc_full.stdout.readline().strip() == "DONE"
        proc_full.wait()

        with open(f_ev_h, "r", encoding="utf-8") as fo:
            raw_hyps = [line.rstrip("\n") for line in fo]

    hyps = [detokenize_mt(h, tgt_lang) for h in raw_hyps]
    refs = [t for _, t in eval_pairs]

    metrics = common.eval_mt(hyps, refs)
    common.save_result(
        iteration=3,
        category="machine_translation",
        dataset=dataset,
        method="CSR IBM1+Diagonal-IBM2 EM + 6-gram Phrase Table with Lexicalized MSD Reordering + 5-gram Modified Kneser-Ney LM + Morphological OOV Backoff + Train-Dev Coordinate MERT",
        eval_split=eval_split,
        num_train=len(train_pairs),
        num_eval=len(eval_pairs),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


if __name__ == "__main__":
    all_ds = ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"]
    pending = [ds for ds in all_ds if not common.result_exists(3, "machine_translation", ds)]
    if pending:
        bin_path = ensure_binary()
        for ds in pending:
            run_mt(ds, bin_path)
