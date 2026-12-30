import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time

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

// Fast CSR Sparse Translation Table P(tgt | src)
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
        for (size_t n = 0; n < src_sents.size(); ++n) {
            est += (src_sents[n].size() + 1) * tgt_sents[n].size();
        }
        pairs.reserve(min<size_t>(est, 60000000ULL));
        for (size_t n = 0; n < src_sents.size(); ++n) {
            const auto& s = src_sents[n];
            const auto& t = tgt_sents[n];
            for (uint32_t tw : t) {
                pairs.push_back(pack2(0, tw));
                for (uint32_t sw : s) {
                    pairs.push_back(pack2(sw, tw));
                }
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
        for (uint32_t i = 0; i < num_src; ++i) {
            row_ptr[i + 1] += row_ptr[i];
        }
    }

    inline int64_t find_edge(uint32_t sw, uint32_t tw) const {
        size_t b = row_ptr[sw], e = row_ptr[sw + 1];
        auto it = lower_bound(col_idx.begin() + b, col_idx.begin() + e, tw);
        if (it != col_idx.begin() + e && *it == tw) {
            return int64_t(it - col_idx.begin());
        }
        return -1;
    }

    inline float get_prob(uint32_t sw, uint32_t tw) const {
        if (sw >= num_src) return 1e-9f;
        int64_t idx = find_edge(sw, tw);
        return (idx >= 0) ? prob[idx] : 1e-9f;
    }
};

// Train 5 iters IBM Model 1 + 5 iters Diagonal-Tension IBM Model 2 (FastAlign style) in CSR!
static void train_ibm1_diag2(
    CSRTransTable& tbl,
    const vector<vector<uint32_t>>& src_sents,
    const vector<vector<uint32_t>>& tgt_sents,
    int ibm1_iters = 5,
    int diag2_iters = 5,
    float diag_tension = 4.0f,
    float p_null = 0.08f
) {
    const size_t N = src_sents.size();
    const size_t nnz = tbl.prob.size();
    vector<float> counts(nnz, 0.0f);
    vector<double> row_sums(tbl.num_src, 0.0);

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
                    float ai = 1.0f;
                    if (use_diag) {
                        float rel_i = float(i + 1) / float(m + 1);
                        ai = (1.0f - p_null) * expf(-diag_tension * fabsf(rel_i - rel_j));
                    } else {
                        ai = 1.0f / float(m + 1);
                    }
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
                for (size_t k = b; k < e; ++k) {
                    tbl.prob[k] = float(max(double(counts[k]) * inv, 1e-9));
                }
            }
        }
    }
}

// Grow-diag-final-and symmetrization
static vector<pair<int, int>> grow_diag_final_and(
    int slen, int tlen,
    const vector<int>& f2e,
    const vector<int>& e2f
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
    // final-and: only add points where BOTH source and target are currently unaligned!
    for (int i = 0; i < slen; ++i) {
        for (int j = 0; j < tlen; ++j) {
            if (!s_al[i] && !t_al[j] && unionA[i][j] && !A[i][j]) {
                A[i][j] = true;
                s_al[i] = true;
                t_al[j] = true;
            }
        }
    }
    vector<pair<int, int>> pts;
    for (int i = 0; i < slen; ++i)
        for (int j = 0; j < tlen; ++j)
            if (A[i][j]) pts.push_back({i, j});
    return pts;
}

// 4-gram Interpolated Modified Kneser-Ney Language Model
struct VecHash {
    size_t operator()(const vector<uint32_t>& v) const noexcept {
        size_t h = 1469598103934665603ULL;
        for (uint32_t x : v) {
            h ^= size_t(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct KneserNey4GramLM {
    struct CtxStats {
        uint32_t total = 0;
        uint32_t n1 = 0, n2 = 0, n3p = 0;
    };
    uint32_t V = 0;
    uint64_t total_bigram_types = 1;
    vector<uint32_t> uni_cont; // N_{1+}(*, w)

    // Keyed by exact ngram tokens of length 2, 3, 4
    unordered_map<uint64_t, uint32_t> c2;
    unordered_map<vector<uint32_t>, uint32_t, VecHash> c3, c4;

    vector<CtxStats> ctx1; // for 1-word history
    unordered_map<uint64_t, CtxStats> ctx2; // for 2-word history
    unordered_map<vector<uint32_t>, CtxStats, VecHash> ctx3; // for 3-word history

    float D[5][4]; // D[order][1, 2, 3+]

    void train(const vector<vector<uint32_t>>& sents, uint32_t vocab_sz) {
        V = vocab_sz;
        c2.reserve(2500000);
        c3.reserve(4500000);
        c4.reserve(6000000);

        for (const auto& t : sents) {
            vector<uint32_t> pad = {1, 1, 1};
            pad.insert(pad.end(), t.begin(), t.end());
            pad.push_back(2);
            for (size_t i = 3; i < pad.size(); ++i) {
                c2[pack2(pad[i - 1], pad[i])]++;
                c3[{pad[i - 2], pad[i - 1], pad[i]}]++;
                c4[{pad[i - 3], pad[i - 2], pad[i - 1], pad[i]}]++;
            }
        }

        // Compute discounts D1, D2, D3+ per order (Chen & Goodman 1998)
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
            uint32_t u = uint32_t(kv.first >> 32);
            uint32_t w = uint32_t(kv.first & 0xFFFFFFFFULL);
            uint32_t c = kv.second;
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
            const auto& k = kv.first;
            uint32_t c = kv.second;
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
            const auto& k = kv.first;
            uint32_t c = kv.second;
            auto& st = ctx3[{k[0], k[1], k[2]}];
            st.total += c;
            if (c == 1) { st.n1++; n1++; }
            else if (c == 2) { st.n2++; n2++; }
            else { st.n3p++; if (c == 3) n3++; else if (c == 4) n4++; }
        }
        compute_D(4, n1, n2, n3, n4);
    }

    inline float disc(int order, uint32_t c) const {
        if (c == 0) return 0.0f;
        if (c == 1) return D[order][1];
        if (c == 2) return D[order][2];
        return D[order][3];
    }

    inline float prob(uint32_t h1, uint32_t h2, uint32_t h3, uint32_t w) const {
        // Order 1: Kneser-Ney unigram continuation probability
        float p1 = (w < V) ? ((float(uni_cont[w]) + 0.1f) / (float(total_bigram_types) + 0.1f * float(V)))
                           : (0.1f / (float(total_bigram_types) + 0.1f * float(V)));

        // Order 2: P_KN(w | h3)
        float p2 = p1;
        if (h3 < V && ctx1[h3].total > 0) {
            const auto& st = ctx1[h3];
            auto it = c2.find(pack2(h3, w));
            uint32_t cnt = (it != c2.end()) ? it->second : 0;
            float gamma = (D[2][1] * st.n1 + D[2][2] * st.n2 + D[2][3] * st.n3p) / float(st.total);
            p2 = max(0.0f, float(cnt) - disc(2, cnt)) / float(st.total) + gamma * p1;
        }

        // Order 3: P_KN(w | h2, h3)
        float p3 = p2;
        auto it_c2 = ctx2.find(pack2(h2, h3));
        if (it_c2 != ctx2.end() && it_c2->second.total > 0) {
            const auto& st = it_c2->second;
            auto it = c3.find({h2, h3, w});
            uint32_t cnt = (it != c3.end()) ? it->second : 0;
            float gamma = (D[3][1] * st.n1 + D[3][2] * st.n2 + D[3][3] * st.n3p) / float(st.total);
            p3 = max(0.0f, float(cnt) - disc(3, cnt)) / float(st.total) + gamma * p2;
        }

        // Order 4: P_KN(w | h1, h2, h3)
        float p4 = p3;
        auto it_c3 = ctx3.find({h1, h2, h3});
        if (it_c3 != ctx3.end() && it_c3->second.total > 0) {
            const auto& st = it_c3->second;
            auto it = c4.find({h1, h2, h3, w});
            uint32_t cnt = (it != c4.end()) ? it->second : 0;
            float gamma = (D[4][1] * st.n1 + D[4][2] * st.n2 + D[4][3] * st.n3p) / float(st.total);
            p4 = max(0.0f, float(cnt) - disc(4, cnt)) / float(st.total) + gamma * p3;
        }
        return logf(max(p4, 1e-12f));
    }
};

struct ExtractedPair {
    vector<uint32_t> sp;
    vector<uint32_t> tp;
    float lex_t_s;
    float lex_s_t;
    bool operator<(const ExtractedPair& o) const {
        if (sp != o.sp) return sp < o.sp;
        return tp < o.tp;
    }
};

struct PhraseEntry {
    vector<uint32_t> tgt;
    float tm_score;
};

int main(int argc, char** argv) {
    if (argc < 5) {
        cerr << "Usage: mt_iter2_core train_src train_tgt eval_src out_hyps [lm_w] [dist_w] [word_pen]\n";
        return 1;
    }
    string train_src_path = argv[1];
    string train_tgt_path = argv[2];
    string eval_src_path  = argv[3];
    string out_hyps_path  = argv[4];
    float LM_WEIGHT   = (argc > 5) ? stof(argv[5]) : 0.45f;
    float DIST_WEIGHT = (argc > 6) ? stof(argv[6]) : 0.45f;
    float WORD_PEN    = (argc > 7) ? stof(argv[7]) : 0.42f;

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

    // 1. Bidirectional CSR IBM1 (5 iters) + Diagonal-Tension IBM2 (5 iters)
    CSRTransTable p_t_s, p_s_t;
    p_t_s.build_structure(train_s, train_t, (uint32_t)svoc.i2w.size(), (uint32_t)tvoc.i2w.size());
    p_s_t.build_structure(train_t, train_s, (uint32_t)tvoc.i2w.size(), (uint32_t)svoc.i2w.size());

    train_ibm1_diag2(p_t_s, train_s, train_t, 5, 5, 4.0f, 0.08f);
    train_ibm1_diag2(p_s_t, train_t, train_s, 5, 5, 4.0f, 0.08f);

    // 2. 4-gram Modified Kneser-Ney Target Language Model
    KneserNey4GramLM lm;
    lm.train(train_t, (uint32_t)tvoc.i2w.size());

    // 3. Parallel Phrase Extraction (max_len = 5) with Lexical Weighting!
    const int MAX_PHRASE = 5;
    int nthreads = omp_get_max_threads();
    vector<vector<ExtractedPair>> thread_pairs(nthreads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& out_vec = thread_pairs[tid];
        out_vec.reserve(N * 8 / nthreads + 1024);

        #pragma omp for schedule(dynamic, 256)
        for (size_t n = 0; n < N; ++n) {
            const auto& s = train_s[n];
            const auto& t = train_t[n];
            int m = (int)s.size(), l = (int)t.size();

            // Viterbi alignment under Diagonal-IBM2
            vector<int> f2e(m, -1), e2f(l, -1);
            for (int i = 0; i < m; ++i) {
                float best_p = 0.08f * p_s_t.get_prob(0, s[i]);
                int best_j = -1;
                float rel_i = float(i + 1) / float(m + 1);
                for (int j = 0; j < l; ++j) {
                    float rel_j = float(j + 1) / float(l + 1);
                    float p = 0.92f * expf(-4.0f * fabsf(rel_i - rel_j)) * p_s_t.get_prob(t[j], s[i]);
                    if (p > best_p) { best_p = p; best_j = j; }
                }
                f2e[i] = best_j;
            }
            for (int j = 0; j < l; ++j) {
                float best_p = 0.08f * p_t_s.get_prob(0, t[j]);
                int best_i = -1;
                float rel_j = float(j + 1) / float(l + 1);
                for (int i = 0; i < m; ++i) {
                    float rel_i = float(i + 1) / float(m + 1);
                    float p = 0.92f * expf(-4.0f * fabsf(rel_i - rel_j)) * p_t_s.get_prob(s[i], t[j]);
                    if (p > best_p) { best_p = p; best_i = i; }
                }
                e2f[j] = best_i;
            }

            auto pts = grow_diag_final_and(m, l, f2e, e2f);
            if (pts.empty()) continue;

            vector<int> s_min(m, 1e9), s_max(m, -1), t_cnt(l, 0);
            vector<vector<int>> s_to_t(m), t_to_s(l);
            for (auto [i, j] : pts) {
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

                            // Compute Koehn lexical weights lex(t|s) and lex(s|t)
                            float log_lex_ts = 0.0f;
                            for (int jj = e_lo; jj <= e_hi; ++jj) {
                                int cnt_a = 0;
                                float sum_p = 0.0f;
                                for (int ii : t_to_s[jj]) {
                                    if (ii >= i1 && ii <= i2) {
                                        sum_p += p_t_s.get_prob(s[ii], t[jj]);
                                        cnt_a++;
                                    }
                                }
                                float wp = (cnt_a > 0) ? (sum_p / float(cnt_a)) : p_t_s.get_prob(0, t[jj]);
                                log_lex_ts += logf(max(wp, 1e-9f));
                            }

                            float log_lex_st = 0.0f;
                            for (int ii = i1; ii <= i2; ++ii) {
                                int cnt_a = 0;
                                float sum_p = 0.0f;
                                for (int jj : s_to_t[ii]) {
                                    if (jj >= e_lo && jj <= e_hi) {
                                        sum_p += p_s_t.get_prob(t[jj], s[ii]);
                                        cnt_a++;
                                    }
                                }
                                float wp = (cnt_a > 0) ? (sum_p / float(cnt_a)) : p_s_t.get_prob(0, s[ii]);
                                log_lex_st += logf(max(wp, 1e-9f));
                            }

                            out_vec.push_back({
                                vector<uint32_t>(s.begin() + i1, s.begin() + i2 + 1),
                                vector<uint32_t>(t.begin() + e_lo, t.begin() + e_hi + 1),
                                log_lex_ts,
                                log_lex_st
                            });
                        }
                    }
                }
            }
        }
    }

    // Aggregate phrase statistics cleanly
    struct AggStat {
        uint32_t cnt = 0;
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
    pair_stats.reserve(min<size_t>(total_ext / 2 + 1024, 6000000ULL));
    src_cnt.reserve(2000000);
    tgt_cnt.reserve(2000000);

    for (int th = 0; th < nthreads; ++th) {
        for (auto& ep : thread_pairs[th]) {
            src_cnt[ep.sp]++;
            tgt_cnt[ep.tp]++;
            auto& st = pair_stats[{move(ep.sp), move(ep.tp)}];
            st.cnt++;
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
        uint32_t cs = src_cnt[sp];
        uint32_t ct = tgt_cnt[tp];
        // Good-Turing / Kneser-Ney style count discounting d = 0.35 on singleton phrases
        float c_disc = max(0.15f, float(st.cnt) - 0.30f);
        float log_phi_ts = logf(c_disc / float(cs));
        float log_phi_st = logf(c_disc / float(ct));
        float tm_sc = 0.50f * log_phi_ts + 0.25f * log_phi_st + 0.22f * st.max_lex_ts + 0.12f * st.max_lex_st;
        phrase_table[sp].push_back({tp, tm_sc});
    }

    // Add CSR word-level fallback for source words without extracted phrases
    for (uint32_t sw = 3; sw < (uint32_t)svoc.i2w.size(); ++sw) {
        vector<uint32_t> sp = {sw};
        if (phrase_table.find(sp) != phrase_table.end()) continue;
        size_t b = p_t_s.row_ptr[sw], e = p_t_s.row_ptr[sw + 1];
        vector<pair<float, uint32_t>> cands;
        for (size_t k = b; k < e; ++k) {
            uint32_t tw = p_t_s.col_idx[k];
            if (tw > 2 && p_t_s.prob[k] > 0.015f) {
                cands.push_back({p_t_s.prob[k], tw});
            }
        }
        sort(cands.rbegin(), cands.rend());
        for (size_t k = 0; k < min<size_t>(6, cands.size()); ++k) {
            uint32_t tw = cands[k].second;
            float p_inv = p_s_t.get_prob(tw, sw);
            float sc = 0.72f * logf(cands[k].first) + 0.37f * logf(max(p_inv, 1e-7f)) - 0.4f;
            phrase_table[sp].push_back({{tw}, sc});
        }
    }

    for (auto& kv : phrase_table) {
        auto& vec = kv.second;
        sort(vec.begin(), vec.end(), [](const PhraseEntry& a, const PhraseEntry& b) {
            return a.tm_score > b.tm_score;
        });
        if (vec.size() > 16) vec.resize(16);
    }

    // 4. Bounded-Distortion Phrase-Based Stack Beam Search (Koehn Moses-style DP!)
    vector<vector<string>> eval_raw;
    {
        ifstream fe(eval_src_path);
        string line;
        while (getline(fe, line)) eval_raw.push_back(split_ws(line));
    }

    vector<string> decoded(eval_raw.size());
    const int BEAM_SIZE = 28;
    const int DIST_LIMIT = 4;
    const float PHRASE_PEN = -0.18f;

    auto decode_chunk = [&](const vector<string>& ws) -> string {
        int L = (int)ws.size();
        if (L == 0) return "";
        // Chunk >62-word sentences at punctuation or 50-word boundaries so uint64_t bitmask is exact!
        if (L > 62) {
            int split_at = L / 2;
            for (int d = 0; d < 15; ++d) {
                if (split_at + d < L - 3 && (ws[split_at + d] == "," || ws[split_at + d] == ";" || ws[split_at + d] == ".")) {
                    split_at = split_at + d + 1; break;
                }
                if (split_at - d > 3 && (ws[split_at - d] == "," || ws[split_at - d] == ";" || ws[split_at - d] == ".")) {
                    split_at = split_at - d + 1; break;
                }
            }
            vector<string> p1(ws.begin(), ws.begin() + split_at);
            vector<string> p2(ws.begin() + split_at, ws.end());
            // Recursive lambda via helper not needed: loop chunks <= 56
            string res;
            for (int offset = 0; offset < L; ) {
                int clen = min(56, L - offset);
                if (offset + clen < L) {
                    for (int k = clen; k >= max(20, clen - 16); --k) {
                        const string& tk = ws[offset + k - 1];
                        if (tk == "," || tk == ";" || tk == ":" || tk == ".") { clen = k; break; }
                    }
                }
                vector<string> sub(ws.begin() + offset, ws.begin() + offset + clen);
                offset += clen;
                // Decode sub below by falling through? We'll call a lambda!
            }
        }
        return "";
    };
    (void)decode_chunk;

    auto decode_segment = [&](const vector<string>& ws) -> string {
        int L = (int)ws.size();
        if (L == 0) return "";
        vector<int64_t> sids(L);
        for (int i = 0; i < L; ++i) sids[i] = svoc.get(ws[i]);

        // Pre-fetch matching phrases for all spans [i..j)
        vector<vector<const vector<PhraseEntry>*>> span_phrases(L, vector<const vector<PhraseEntry>*>(MAX_PHRASE + 1, nullptr));
        for (int i = 0; i < L; ++i) {
            vector<uint32_t> sp;
            for (int len = 1; len <= MAX_PHRASE && i + len <= L; ++len) {
                if (sids[i + len - 1] < 0) break;
                sp.push_back((uint32_t)sids[i + len - 1]);
                auto it = phrase_table.find(sp);
                if (it != phrase_table.end()) {
                    span_phrases[i][len] = &(it->second);
                }
            }
        }

        struct Hyp {
            float score;
            uint64_t cov;
            int last_end;
            uint32_t h1, h2, h3;
            int prev_stack;
            int prev_idx;
            const vector<uint32_t>* phrase_ptr;
            string oov_word;
        };

        vector<vector<Hyp>> stacks(L + 1);
        stacks[0].push_back({0.0f, 0ULL, 0, 1, 1, 1, -1, -1, nullptr, ""});

        for (int c = 0; c < L; ++c) {
            auto& stk = stacks[c];
            if (stk.empty()) continue;
            sort(stk.begin(), stk.end(), [](const Hyp& a, const Hyp& b) {
                return a.score > b.score;
            });

            // Recombine hypotheses with identical (cov, last_end, h2, h3)
            vector<Hyp> pruned;
            pruned.reserve(BEAM_SIZE);
            unordered_set<uint64_t> seen_state;
            for (auto& h : stk) {
                uint64_t st_hash = h.cov ^ (uint64_t(h.h2) * 0x9e3779b97f4a7c15ULL)
                                         ^ (uint64_t(h.h3) * 0xbf58476d1ce4e5b9ULL)
                                         ^ (uint64_t(h.last_end + 1) << 48);
                if (seen_state.insert(st_hash).second) {
                    pruned.push_back(move(h));
                    if ((int)pruned.size() >= BEAM_SIZE) break;
                }
            }
            stk.swap(pruned);

            for (int hi = 0; hi < (int)stk.size(); ++hi) {
                const Hyp h = stk[hi];
                // Find first uncovered source position
                int first_uncov = 0;
                while (first_uncov < L && ((h.cov >> first_uncov) & 1ULL)) first_uncov++;
                if (first_uncov >= L) continue;

                // Candidate next start positions within distortion window of first_uncov
                int max_start = min(L - 1, first_uncov + DIST_LIMIT);
                for (int s_pos = first_uncov; s_pos <= max_start; ++s_pos) {
                    if ((h.cov >> s_pos) & 1ULL) continue;
                    // Check distortion from previous phrase end
                    int dist = abs(s_pos - h.last_end);
                    if (s_pos > first_uncov && dist > DIST_LIMIT) continue;

                    bool any_matched = false;
                    for (int len = 1; len <= MAX_PHRASE && s_pos + len <= L; ++len) {
                        if ((h.cov >> (s_pos + len - 1)) & 1ULL) break; // must be contiguous uncovered
                        // Ensure jumping past first_uncov won't leave first_uncov stranded > DIST_LIMIT
                        if (s_pos > first_uncov && (s_pos + len - first_uncov) > DIST_LIMIT + 1) break;

                        const auto* cands_ptr = span_phrases[s_pos][len];
                        if (!cands_ptr) continue;
                        any_matched = true;
                        uint64_t new_cov = h.cov | (((1ULL << len) - 1ULL) << s_pos);
                        float dist_pen = -DIST_WEIGHT * float(dist);

                        for (const auto& pe : *cands_ptr) {
                            float sc = h.score + pe.tm_score + dist_pen + PHRASE_PEN + WORD_PEN * float(pe.tgt.size());
                            uint32_t w1 = h.h1, w2 = h.h2, w3 = h.h3;
                            for (uint32_t tw : pe.tgt) {
                                sc += LM_WEIGHT * lm.prob(w1, w2, w3, tw);
                                w1 = w2; w2 = w3; w3 = tw;
                            }
                            stacks[c + len].push_back({
                                sc, new_cov, s_pos + len, w1, w2, w3, c, hi, &(pe.tgt), ""
                            });
                        }
                    }

                    // OOV copy-through at first_uncov if no single-word phrase exists
                    if (s_pos == first_uncov && !any_matched && span_phrases[s_pos][1] == nullptr) {
                        uint64_t new_cov = h.cov | (1ULL << s_pos);
                        float dist_pen = -DIST_WEIGHT * float(dist);
                        stacks[c + 1].push_back({
                            h.score - 5.5f + dist_pen + WORD_PEN,
                            new_cov, s_pos + 1, h.h1, h.h2, h.h3, c, hi, nullptr, ws[s_pos]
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
            float sc = h.score + LM_WEIGHT * lm.prob(h.h1, h.h2, h.h3, 2) - DIST_WEIGHT * float(L - h.last_end);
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

    ofstream fo(out_hyps_path);
    for (const auto& s : decoded) fo << s << "\n";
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


def fit_truecaser(tokenized_sents):
    """Learns dominant mid-sentence casing strictly from training sentences."""
    case_counts = collections.defaultdict(collections.Counter)
    after_eos = {".", "!", "?", ":", '"', "«", "„", "(", "["}
    for s in tokenized_sents:
        toks = s.split()
        for i, w in enumerate(toks):
            if i == 0 or (i > 0 and toks[i - 1] in after_eos):
                continue
            if any(c.isalpha() for c in w):
                case_counts[w.lower()][w] += 1

    tc_map = {}
    for low, cnts in case_counts.items():
        best_form, _ = cnts.most_common(1)[0]
        tc_map[low] = best_form
    return tc_map


def apply_truecase(tok_sent, tc_map):
    toks = tok_sent.split()
    if not toks:
        return ""
    after_eos = {".", "!", "?", '"', "«", "„", "("}
    for i, w in enumerate(toks):
        if (i == 0 or toks[i - 1] in after_eos) and w[0].isupper() and not (w.isupper() and len(w) > 1):
            low = w.lower()
            if low in tc_map:
                toks[i] = tc_map[low]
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
    # Capitalize first alphabetic character of sentence
    chars = list(res)
    for idx, ch in enumerate(chars):
        if ch.isalpha():
            chars[idx] = ch.upper()
            break
    return "".join(chars)


def ensure_binary():
    bin_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    os.makedirs(bin_dir, exist_ok=True)
    cpp_path = os.path.join(bin_dir, "mt_iter2_core.cpp")
    bin_path = os.path.join(bin_dir, "mt_iter2_core")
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
    if common.result_exists(2, "machine_translation", dataset):
        return
    t0 = time.time()
    train_pairs, eval_pairs, src_lang, tgt_lang, eval_split = load_mt_dataset(dataset)

    tok_tr_src = [tokenize_mt(s, src_lang) for s, _ in train_pairs]
    tok_tr_tgt = [tokenize_mt(t, tgt_lang) for _, t in train_pairs]
    tc_src = fit_truecaser(tok_tr_src)
    tc_tgt = fit_truecaser(tok_tr_tgt)

    tc_tr_src = [apply_truecase(s, tc_src) for s in tok_tr_src]
    tc_tr_tgt = [apply_truecase(t, tc_tgt) for t in tok_tr_tgt]
    tc_ev_src = [apply_truecase(tokenize_mt(s, src_lang), tc_src) for s, _ in eval_pairs]

    work_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    with tempfile.TemporaryDirectory(dir=work_dir) as tmpd:
        tr_src_f = os.path.join(tmpd, "train.src")
        tr_tgt_f = os.path.join(tmpd, "train.tgt")
        ev_src_f = os.path.join(tmpd, "eval.src")
        out_hyp_f = os.path.join(tmpd, "hyps.txt")

        with open(tr_src_f, "w", encoding="utf-8") as fs:
            fs.write("\n".join(tc_tr_src) + "\n")
        with open(tr_tgt_f, "w", encoding="utf-8") as ft:
            ft.write("\n".join(tc_tr_tgt) + "\n")
        with open(ev_src_f, "w", encoding="utf-8") as fe:
            fe.write("\n".join(tc_ev_src) + "\n")

        subprocess.run([bin_path, tr_src_f, tr_tgt_f, ev_src_f, out_hyp_f], check=True)

        with open(out_hyp_f, "r", encoding="utf-8") as fo:
            raw_hyps = [line.rstrip("\n") for line in fo]

    hyps = [detokenize_mt(h, tgt_lang) for h in raw_hyps]
    refs = [t for _, t in eval_pairs]

    metrics = common.eval_mt(hyps, refs)
    common.save_result(
        iteration=2,
        category="machine_translation",
        dataset=dataset,
        method="CSR IBM1+Diagonal-IBM2 EM + Grow-Diag-Final-And Lexicalized 5-gram Phrase Table + 4-gram Modified Kneser-Ney LM + Distortion Stack Beam Search + Train Truecasing",
        eval_split=eval_split,
        num_train=len(train_pairs),
        num_eval=len(eval_pairs),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


if __name__ == "__main__":
    all_ds = ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"]
    pending = [ds for ds in all_ds if not common.result_exists(2, "machine_translation", ds)]
    if pending:
        bin_path = ensure_binary()
        for ds in pending:
            run_mt(ds, bin_path)
