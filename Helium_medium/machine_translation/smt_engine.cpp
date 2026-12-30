#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t hash_pair(uint32_t a, uint32_t b) {
    return (uint64_t(a) << 32) | uint64_t(b);
}

static inline uint64_t hash_seq(const uint32_t* data, int len) {
    uint64_t h = 0x517cc1b727220a95ULL ^ uint64_t(len);
    for (int i = 0; i < len; ++i) {
        h = mix64(h ^ (uint64_t(data[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
    }
    return h;
}

struct Vocab {
    unordered_map<string, uint32_t> str2id;
    vector<string> id2str;

    Vocab() {
        add("<NULL>"); // 0
        add("<s>");    // 1
        add("</s>");   // 2
        add("<unk>");  // 3
    }

    uint32_t add(const string& s) {
        auto it = str2id.find(s);
        if (it != str2id.end()) return it->second;
        uint32_t id = (uint32_t)id2str.size();
        str2id.emplace(s, id);
        id2str.push_back(s);
        return id;
    }

    uint32_t get(const string& s) const {
        auto it = str2id.find(s);
        return (it == str2id.end()) ? 3u : it->second;
    }
};

static vector<string> split_ws(const string& line) {
    vector<string> out;
    size_t i = 0, n = line.size();
    while (i < n) {
        while (i < n && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) ++i;
        if (i >= n) break;
        size_t j = i;
        while (j < n && line[j] != ' ' && line[j] != '\t' && line[j] != '\r') ++j;
        out.emplace_back(line.substr(i, j - i));
        i = j;
    }
    return out;
}

static vector<vector<uint32_t>> read_corpus(const string& path, Vocab& vocab, bool add_new) {
    ifstream in(path);
    if (!in) {
        cerr << "Failed to open: " << path << "\n";
        exit(1);
    }
    vector<vector<uint32_t>> corpus;
    string line;
    while (getline(in, line)) {
        auto toks = split_ws(line);
        vector<uint32_t> ids;
        ids.reserve(toks.size());
        for (const auto& t : toks) {
            ids.push_back(add_new ? vocab.add(t) : vocab.get(t));
        }
        corpus.push_back(move(ids));
    }
    return corpus;
}

struct AlignModel {
    unordered_map<uint64_t, float> t_prob;
    vector<vector<int>> viterbi;
    double tension = 4.0;
    double p0 = 0.08;

    static inline double diag_weight(int i, int j, int l_s, int l_t, double tension) {
        double fi = double(i + 1) / double(l_s);
        double fj = double(j + 1) / double(l_t);
        return exp(-tension * fabs(fi - fj));
    }

    void train(const vector<vector<uint32_t>>& src,
               const vector<vector<uint32_t>>& tgt,
               int ibm1_iters, int ibm2_iters, double tension_, double p0_,
               int max_len = 80) {
        tension = tension_;
        p0 = p0_;
        size_t N = src.size();

        unordered_map<uint64_t, float> counts;
        counts.reserve(N * 20);
        unordered_map<uint32_t, uint32_t> src_deg;
        src_deg.reserve(100000);

        for (size_t s = 0; s < N; ++s) {
            const auto& ss = src[s];
            const auto& ts = tgt[s];
            if (ss.empty() || ts.empty() || (int)ss.size() > max_len || (int)ts.size() > max_len) continue;
            for (uint32_t sw : ss) {
                for (uint32_t tw : ts) {
                    uint64_t key = hash_pair(sw, tw);
                    if (counts.emplace(key, 0.0f).second) {
                        src_deg[sw]++;
                    }
                }
            }
            for (uint32_t tw : ts) {
                uint64_t key = hash_pair(0u, tw);
                if (counts.emplace(key, 0.0f).second) {
                    src_deg[0u]++;
                }
            }
        }

        t_prob.clear();
        t_prob.reserve(counts.size() * 1.2);
        for (const auto& kv : counts) {
            uint32_t sw = uint32_t(kv.first >> 32);
            uint32_t d = src_deg[sw];
            t_prob.emplace(kv.first, d > 0 ? float(1.0 / double(d)) : 1e-6f);
        }

        int total_iters = ibm1_iters + ibm2_iters;
        vector<double> weights;
        unordered_map<uint32_t, double> totals;
        totals.reserve(src_deg.size() * 1.2);

        for (int it = 0; it < total_iters; ++it) {
            bool use_diag = (it >= ibm1_iters);
            for (auto& kv : counts) kv.second = 0.0f;
            totals.clear();

            for (size_t s = 0; s < N; ++s) {
                const auto& ss = src[s];
                const auto& ts = tgt[s];
                int ls = (int)ss.size(), lt = (int)ts.size();
                if (ls == 0 || lt == 0 || ls > max_len || lt > max_len) continue;
                weights.resize(ls);
                for (int j = 0; j < lt; ++j) {
                    uint32_t tw = ts[j];
                    auto it0 = t_prob.find(hash_pair(0u, tw));
                    double p_null = (it0 != t_prob.end() ? it0->second : 1e-6) * p0;
                    double sum_nonnull = 0.0;
                    double sum_az = 0.0;
                    for (int i = 0; i < ls; ++i) {
                        uint32_t sw = ss[i];
                        auto it1 = t_prob.find(hash_pair(sw, tw));
                        double tp = (it1 != t_prob.end() ? it1->second : 1e-6);
                        double az = use_diag ? diag_weight(i, j, ls, lt, tension) : 1.0;
                        weights[i] = tp * az;
                        sum_az += az;
                        sum_nonnull += weights[i];
                    }
                    double nonnull_scale = (sum_az > 0.0) ? ((1.0 - p0) / sum_az) : 0.0;
                    double denom = p_null + sum_nonnull * nonnull_scale;
                    if (denom <= 0.0) continue;
                    double inv_d = 1.0 / denom;

                    if (p_null > 0.0) {
                        double c0 = p_null * inv_d;
                        counts[hash_pair(0u, tw)] += float(c0);
                        totals[0u] += c0;
                    }
                    for (int i = 0; i < ls; ++i) {
                        double c = (weights[i] * nonnull_scale) * inv_d;
                        if (c > 0.0) {
                            counts[hash_pair(ss[i], tw)] += float(c);
                            totals[ss[i]] += c;
                        }
                    }
                }
            }

            for (const auto& kv : counts) {
                uint32_t sw = uint32_t(kv.first >> 32);
                double tot = totals[sw];
                t_prob[kv.first] = (tot > 0.0) ? float(std::max(1e-7, double(kv.second) / tot)) : 1e-7f;
            }
        }

        viterbi.assign(N, {});
        for (size_t s = 0; s < N; ++s) {
            const auto& ss = src[s];
            const auto& ts = tgt[s];
            int ls = (int)ss.size(), lt = (int)ts.size();
            viterbi[s].assign(lt, -1);
            if (ls == 0 || lt == 0 || ls > max_len || lt > max_len) continue;
            for (int j = 0; j < lt; ++j) {
                uint32_t tw = ts[j];
                auto it0 = t_prob.find(hash_pair(0u, tw));
                double best_p = (it0 != t_prob.end() ? it0->second : 1e-6) * p0;
                int best_i = -1;
                double sum_az = 0.0;
                for (int i = 0; i < ls; ++i) sum_az += diag_weight(i, j, ls, lt, tension);
                double scale = (sum_az > 0.0) ? ((1.0 - p0) / sum_az) : 0.0;
                for (int i = 0; i < ls; ++i) {
                    auto it1 = t_prob.find(hash_pair(ss[i], tw));
                    double tp = (it1 != t_prob.end() ? it1->second : 1e-6);
                    double p = tp * diag_weight(i, j, ls, lt, tension) * scale;
                    if (p > best_p) {
                        best_p = p;
                        best_i = i;
                    }
                }
                viterbi[s][j] = best_i;
            }
        }
    }

    inline float prob(uint32_t sw, uint32_t tw) const {
        auto it = t_prob.find(hash_pair(sw, tw));
        return (it != t_prob.end()) ? it->second : 1e-7f;
    }
};

static vector<pair<int, int>> grow_diag_final_and(int ls, int lt,
                                                  const vector<int>& fwd,
                                                  const vector<int>& bwd) {
    vector<uint8_t> aligned(ls * lt, 0);
    vector<uint8_t> uni(ls * lt, 0);
    vector<uint8_t> src_cov(ls, 0), tgt_cov(lt, 0);

    for (int j = 0; j < lt; ++j) {
        int i = fwd[j];
        if (i >= 0 && i < ls) uni[i * lt + j] = 1;
    }
    for (int i = 0; i < ls; ++i) {
        int j = bwd[i];
        if (j >= 0 && j < lt) {
            if (uni[i * lt + j]) {
                aligned[i * lt + j] = 1;
                src_cov[i] = 1;
                tgt_cov[j] = 1;
            }
            uni[i * lt + j] = 1;
        }
    }

    static const int dx[8] = {-1, 0, 1, 0, -1, -1, 1, 1};
    static const int dy[8] = {0, -1, 0, 1, -1, 1, -1, 1};

    bool added = true;
    while (added) {
        added = false;
        for (int i = 0; i < ls; ++i) {
            for (int j = 0; j < lt; ++j) {
                if (!aligned[i * lt + j]) continue;
                for (int d = 0; d < 8; ++d) {
                    int ni = i + dx[d], nj = j + dy[d];
                    if (ni < 0 || ni >= ls || nj < 0 || nj >= lt) continue;
                    if (uni[ni * lt + nj] && (!src_cov[ni] || !tgt_cov[nj])) {
                        aligned[ni * lt + nj] = 1;
                        src_cov[ni] = 1;
                        tgt_cov[nj] = 1;
                        added = true;
                    }
                }
            }
        }
    }

    for (int i = 0; i < ls; ++i) {
        for (int j = 0; j < lt; ++j) {
            if (uni[i * lt + j] && !src_cov[i] && !tgt_cov[j]) {
                aligned[i * lt + j] = 1;
                src_cov[i] = 1;
                tgt_cov[j] = 1;
            }
        }
    }

    vector<pair<int, int>> res;
    for (int i = 0; i < ls; ++i)
        for (int j = 0; j < lt; ++j)
            if (aligned[i * lt + j]) res.emplace_back(i, j);
    return res;
}

struct NgramLM {
    int order = 4;
    vector<unordered_map<uint64_t, uint32_t>> cnt;
    vector<unordered_map<uint64_t, uint32_t>> ctx_tot;
    vector<unordered_map<uint64_t, uint32_t>> ctx_uniq;
    uint32_t total_unigrams = 0;
    uint32_t vocab_size = 1;
    vector<double> disc;

    void train(const vector<vector<uint32_t>>& sents, int order_) {
        order = order_;
        cnt.assign(order + 1, {});
        ctx_tot.assign(order + 1, {});
        ctx_uniq.assign(order + 1, {});
        disc.assign(order + 1, 0.75);
        total_unigrams = 0;

        vector<uint32_t> padded;
        for (const auto& s : sents) {
            padded.clear();
            for (int k = 1; k < order; ++k) padded.push_back(1u);
            for (uint32_t w : s) padded.push_back(w);
            padded.push_back(2u);
            int L = (int)padded.size();
            for (int pos = order - 1; pos < L; ++pos) {
                for (int n = 1; n <= order; ++n) {
                    uint64_t h = hash_seq(&padded[pos - n + 1], n);
                    auto& m = cnt[n];
                    auto it = m.find(h);
                    if (it == m.end()) {
                        m.emplace(h, 1u);
                        if (n >= 2) {
                            uint64_t ch = hash_seq(&padded[pos - n + 1], n - 1);
                            ctx_uniq[n][ch]++;
                        }
                    } else {
                        it->second++;
                    }
                    if (n >= 2) {
                        uint64_t ch = hash_seq(&padded[pos - n + 1], n - 1);
                        ctx_tot[n][ch]++;
                    } else {
                        total_unigrams++;
                    }
                }
            }
        }
        vocab_size = std::max(1u, (uint32_t)cnt[1].size());

        for (int n = 2; n <= order; ++n) {
            double n1 = 0, n2 = 0;
            for (const auto& kv : cnt[n]) {
                if (kv.second == 1) n1 += 1.0;
                else if (kv.second == 2) n2 += 1.0;
            }
            if (n1 + 2.0 * n2 > 0.0) {
                disc[n] = std::clamp(n1 / (n1 + 2.0 * n2), 0.1, 0.95);
            }
        }
    }

    inline double logp(const uint32_t* seq, int len) const {
        uint32_t w = seq[len - 1];
        uint64_t h1 = hash_seq(&w, 1);
        auto it1 = cnt[1].find(h1);
        double c1 = (it1 != cnt[1].end()) ? double(it1->second) : 0.0;
        double p = (c1 + 0.5) / (double(total_unigrams) + 0.5 * double(vocab_size + 1));

        int max_n = std::min(order, len);
        for (int n = 2; n <= max_n; ++n) {
            uint64_t ch = hash_seq(&seq[len - n], n - 1);
            auto itt = ctx_tot[n].find(ch);
            if (itt == ctx_tot[n].end() || itt->second == 0) continue;
            double tot = double(itt->second);
            uint32_t uniq = ctx_uniq[n].at(ch);
            double D = disc[n];
            uint64_t h = hash_seq(&seq[len - n], n);
            auto itc = cnt[n].find(h);
            double c = (itc != cnt[n].end()) ? double(itc->second) : 0.0;
            double lambda = (D * double(uniq)) / tot;
            p = std::max(0.0, c - D) / tot + lambda * p;
        }
        return log(std::max(1e-12, p));
    }
};

struct PhraseCand {
    vector<uint32_t> tgt;
    float log_pf;
    float log_pb;
    float log_lf;
    float log_lb;
};

struct PhraseTable {
    unordered_map<uint64_t, vector<PhraseCand>> table;
    int max_len = 5;

    void build(const vector<vector<uint32_t>>& src,
               const vector<vector<uint32_t>>& tgt,
               const vector<vector<int>>& fwd_align,
               const vector<vector<int>>& bwd_align,
               const AlignModel& m_fwd,
               const AlignModel& m_bwd,
               int max_len_,
               int max_cands,
               int min_count = 1) {
        max_len = max_len_;
        size_t N = src.size();

        struct PairInfo {
            uint64_t src_h;
            vector<uint32_t> tgt;
            uint32_t count = 0;
            float sum_lf = 0.0f;
            float sum_lb = 0.0f;
        };

        unordered_map<uint64_t, uint32_t> src_cnt;
        unordered_map<uint64_t, uint32_t> tgt_cnt;
        unordered_map<uint64_t, PairInfo> pair_cnt;
        src_cnt.reserve(N * 6);
        tgt_cnt.reserve(N * 6);
        pair_cnt.reserve(N * 12);

        for (size_t s = 0; s < N; ++s) {
            const auto& ss = src[s];
            const auto& ts = tgt[s];
            int ls = (int)ss.size(), lt = (int)ts.size();
            if (ls == 0 || lt == 0 || ls > 80 || lt > 80) continue;

            auto links = grow_diag_final_and(ls, lt, fwd_align[s], bwd_align[s]);
            vector<int> s_min(ls, lt), s_max(ls, -1), t_min(lt, ls), t_max(lt, -1);
            vector<vector<int>> s2t(ls), t2s(lt);
            for (auto& lk : links) {
                int i = lk.first, j = lk.second;
                s_min[i] = min(s_min[i], j);
                s_max[i] = max(s_max[i], j);
                t_min[j] = min(t_min[j], i);
                t_max[j] = max(t_max[j], i);
                s2t[i].push_back(j);
                t2s[j].push_back(i);
            }

            for (int f1 = 0; f1 < ls; ++f1) {
                int e_min = lt, e_max = -1;
                for (int f2 = f1; f2 < min(ls, f1 + max_len); ++f2) {
                    if (s_max[f2] >= 0) {
                        e_min = min(e_min, s_min[f2]);
                        e_max = max(e_max, s_max[f2]);
                    }
                    if (e_max < 0 || e_max - e_min + 1 > max_len) continue;

                    bool ok = true;
                    for (int j = e_min; j <= e_max; ++j) {
                        if (t_max[j] >= 0 && (t_min[j] < f1 || t_max[j] > f2)) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;

                    uint64_t sh = hash_seq(&ss[f1], f2 - f1 + 1);
                    int lo_start = e_min;
                    while (lo_start > 0 && t_max[lo_start - 1] < 0 && (e_max - (lo_start - 1) + 1) <= max_len && (e_min - (lo_start - 1)) <= 1) {
                        --lo_start;
                    }
                    int hi_end = e_max;
                    while (hi_end + 1 < lt && t_max[hi_end + 1] < 0 && ((hi_end + 1) - e_min + 1) <= max_len && ((hi_end + 1) - e_max) <= 1) {
                        ++hi_end;
                    }

                    for (int e1 = lo_start; e1 <= e_min; ++e1) {
                        for (int e2 = e_max; e2 <= hi_end; ++e2) {
                            if (e2 - e1 + 1 > max_len) continue;
                            uint64_t th = hash_seq(&ts[e1], e2 - e1 + 1);
                            uint64_t pk = mix64(sh ^ (th * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL));
                            src_cnt[sh]++;
                            tgt_cnt[th]++;

                            double lf = 1.0, lb = 1.0;
                            for (int j = e1; j <= e2; ++j) {
                                int c = 0;
                                double sp = 0.0;
                                for (int i : t2s[j]) {
                                    if (i >= f1 && i <= f2) {
                                        sp += m_fwd.prob(ss[i], ts[j]);
                                        ++c;
                                    }
                                }
                                if (c > 0) lf *= (sp / double(c));
                                else lf *= std::max(1e-5, double(m_fwd.prob(0u, ts[j])));
                            }
                            for (int i = f1; i <= f2; ++i) {
                                int c = 0;
                                double sp = 0.0;
                                for (int j : s2t[i]) {
                                    if (j >= e1 && j <= e2) {
                                        sp += m_bwd.prob(ts[j], ss[i]);
                                        ++c;
                                    }
                                }
                                if (c > 0) lb *= (sp / double(c));
                                else lb *= std::max(1e-5, double(m_bwd.prob(0u, ss[i])));
                            }

                            auto it = pair_cnt.find(pk);
                            if (it == pair_cnt.end()) {
                                PairInfo pi;
                                pi.src_h = sh;
                                pi.tgt.assign(ts.begin() + e1, ts.begin() + e2 + 1);
                                pi.count = 1;
                                pi.sum_lf = float(lf);
                                pi.sum_lb = float(lb);
                                pair_cnt.emplace(pk, move(pi));
                            } else {
                                it->second.count++;
                                it->second.sum_lf += float(lf);
                                it->second.sum_lb += float(lb);
                            }
                        }
                    }
                }
            }
        }

        table.clear();
        table.reserve(src_cnt.size() * 1.1);
        for (auto& kv : pair_cnt) {
            auto& pi = kv.second;
            if ((int)pi.count < min_count && pi.tgt.size() > 1) continue;
            uint64_t th = hash_seq(pi.tgt.data(), (int)pi.tgt.size());
            double sc = double(src_cnt[pi.src_h]);
            double tc = double(tgt_cnt[th]);
            double pf = double(pi.count) / std::max(1.0, sc);
            double pb = double(pi.count) / std::max(1.0, tc);
            double lf = double(pi.sum_lf) / double(pi.count);
            double lb = double(pi.sum_lb) / double(pi.count);

            PhraseCand cand;
            cand.tgt = move(pi.tgt);
            cand.log_pf = float(log(std::max(1e-9, pf)));
            cand.log_pb = float(log(std::max(1e-9, pb)));
            cand.log_lf = float(log(std::max(1e-9, lf)));
            cand.log_lb = float(log(std::max(1e-9, lb)));
            table[pi.src_h].push_back(move(cand));
        }

        for (auto& kv : table) {
            auto& v = kv.second;
            if ((int)v.size() > max_cands) {
                sort(v.begin(), v.end(), [](const PhraseCand& a, const PhraseCand& b) {
                    double sa = 0.4 * a.log_pf + 0.25 * a.log_pb + 0.2 * a.log_lf + 0.15 * a.log_lb;
                    double sb = 0.4 * b.log_pf + 0.25 * b.log_pb + 0.2 * b.log_lf + 0.15 * b.log_lb;
                    return sa > sb;
                });
                v.resize(max_cands);
            }
        }
    }
};

struct DecoderWeights {
    double w_lm   = 0.50;
    double w_pf   = 0.40;
    double w_pb   = 0.25;
    double w_lf   = 0.20;
    double w_lb   = 0.15;
    double w_wp   = -0.15;
    double w_pp   = 0.00;
    double w_dist = -0.10;
};

struct Hyp {
    uint64_t cov = 0;
    int last_end = 0;
    uint32_t ctx[4] = {1u, 1u, 1u, 1u};
    double score = 0.0;
    int prev_stack = -1;
    int prev_idx = -1;
    const PhraseCand* phrase = nullptr;
    uint32_t copy_tok = 0;
};

static vector<uint32_t> decode_segment(const vector<uint32_t>& src,
                                       const PhraseTable& pt,
                                       const NgramLM& lm,
                                       const DecoderWeights& w,
                                       int beam_size,
                                       int dist_limit) {
    int L = (int)src.size();
    if (L == 0) return {};
    if (L > 60) {
        vector<uint32_t> out;
        for (int i = 0; i < L; i += 40) {
            int j = min(L, i + 40);
            vector<uint32_t> sub(src.begin() + i, src.begin() + j);
            auto dsub = decode_segment(sub, pt, lm, w, beam_size, dist_limit);
            out.insert(out.end(), dsub.begin(), dsub.end());
        }
        return out;
    }

    int ctx_len = min(4, lm.order - 1);
    vector<vector<Hyp>> stacks(L + 1);
    Hyp init;
    init.cov = 0;
    init.last_end = 0;
    for (int k = 0; k < 4; ++k) init.ctx[k] = 1u;
    init.score = 0.0;
    stacks[0].push_back(init);

    vector<vector<const vector<PhraseCand>*>> span_cands(L, vector<const vector<PhraseCand>*>(L, nullptr));
    for (int f1 = 0; f1 < L; ++f1) {
        for (int f2 = f1; f2 < min(L, f1 + pt.max_len); ++f2) {
            uint64_t sh = hash_seq(&src[f1], f2 - f1 + 1);
            auto it = pt.table.find(sh);
            if (it != pt.table.end()) span_cands[f1][f2] = &it->second;
        }
    }

    for (int c = 0; c < L; ++c) {
        auto& st = stacks[c];
        if (st.empty()) continue;
        if ((int)st.size() > beam_size) {
            partial_sort(st.begin(), st.begin() + beam_size, st.end(),
                         [](const Hyp& a, const Hyp& b) { return a.score > b.score; });
            st.resize(beam_size);
        }

        for (int hi = 0; hi < (int)st.size(); ++hi) {
            const Hyp& h = st[hi];
            int first_uncov = 0;
            while (first_uncov < L && ((h.cov >> first_uncov) & 1ULL)) ++first_uncov;

            for (int f1 = first_uncov; f1 < min(L, first_uncov + dist_limit + 1); ++f1) {
                if ((h.cov >> f1) & 1ULL) continue;
                int dist = abs(f1 - h.last_end);
                if (dist > dist_limit && f1 != first_uncov) continue;

                uint64_t span_mask = 0;
                for (int f2 = f1; f2 < min(L, f1 + pt.max_len); ++f2) {
                    if ((h.cov >> f2) & 1ULL) break;
                    span_mask |= (1ULL << f2);
                    int next_c = c + (f2 - f1 + 1);
                    const auto* cands = span_cands[f1][f2];

                    if (cands) {
                        for (const auto& pc : *cands) {
                            Hyp nh;
                            nh.cov = h.cov | span_mask;
                            nh.last_end = f2 + 1;
                            nh.prev_stack = c;
                            nh.prev_idx = hi;
                            nh.phrase = &pc;

                            double sc = h.score
                                + w.w_pf * pc.log_pf
                                + w.w_pb * pc.log_pb
                                + w.w_lf * pc.log_lf
                                + w.w_lb * pc.log_lb
                                + w.w_wp * double(pc.tgt.size())
                                + w.w_pp
                                + w.w_dist * double(dist);

                            uint32_t seq[16];
                            for (int k = 0; k < ctx_len; ++k) seq[k] = h.ctx[k];
                            int slen = ctx_len;
                            double lm_sc = 0.0;
                            for (uint32_t tw : pc.tgt) {
                                seq[slen++] = tw;
                                lm_sc += lm.logp(seq, slen);
                                if (slen > ctx_len) {
                                    for (int k = 0; k < ctx_len; ++k) seq[k] = seq[slen - ctx_len + k];
                                    slen = ctx_len;
                                }
                            }
                            for (int k = 0; k < ctx_len; ++k) nh.ctx[k] = seq[k];
                            nh.score = sc + w.w_lm * lm_sc;
                            stacks[next_c].push_back(nh);
                        }
                    } else if (f1 == f2) {
                        Hyp nh;
                        nh.cov = h.cov | span_mask;
                        nh.last_end = f2 + 1;
                        nh.prev_stack = c;
                        nh.prev_idx = hi;
                        nh.phrase = nullptr;
                        nh.copy_tok = src[f1];

                        uint32_t seq[8];
                        for (int k = 0; k < ctx_len; ++k) seq[k] = h.ctx[k];
                        seq[ctx_len] = src[f1];
                        double lm_sc = lm.logp(seq, ctx_len + 1);
                        for (int k = 0; k < ctx_len; ++k) nh.ctx[k] = seq[k + 1];
                        nh.score = h.score + w.w_lm * lm_sc + w.w_wp + w.w_dist * double(dist) - 2.0;
                        stacks[next_c].push_back(nh);
                    }
                }
            }
        }
    }

    auto& fin = stacks[L];
    if (fin.empty()) return src;

    int best_i = 0;
    double best_sc = -1e18;
    for (int i = 0; i < (int)fin.size(); ++i) {
        uint32_t seq[8];
        for (int k = 0; k < ctx_len; ++k) seq[k] = fin[i].ctx[k];
        seq[ctx_len] = 2u;
        double s = fin[i].score + w.w_lm * lm.logp(seq, ctx_len + 1);
        if (s > best_sc) {
            best_sc = s;
            best_i = i;
        }
    }

    vector<vector<uint32_t>> rev_phrases;
    int cs = L, ci = best_i;
    while (cs > 0) {
        const Hyp& h = stacks[cs][ci];
        if (h.phrase) rev_phrases.push_back(h.phrase->tgt);
        else rev_phrases.push_back({h.copy_tok});
        int ps = h.prev_stack, pi = h.prev_idx;
        cs = ps;
        ci = pi;
    }
    vector<uint32_t> out;
    for (int k = (int)rev_phrases.size() - 1; k >= 0; --k) {
        out.insert(out.end(), rev_phrases[k].begin(), rev_phrases[k].end());
    }
    return out;
}

static double corpus_bleu_tok(const vector<vector<uint32_t>>& hyps,
                              const vector<vector<uint32_t>>& refs) {
    double match[4] = {0, 0, 0, 0};
    double total[4] = {0, 0, 0, 0};
    double hyp_len = 0, ref_len = 0;
    for (size_t i = 0; i < hyps.size(); ++i) {
        const auto& h = hyps[i];
        const auto& r = refs[i];
        hyp_len += double(h.size());
        ref_len += double(r.size());
        for (int n = 1; n <= 4; ++n) {
            if ((int)h.size() < n) continue;
            unordered_map<uint64_t, int> rc;
            for (int j = 0; j + n <= (int)r.size(); ++j) rc[hash_seq(&r[j], n)]++;
            unordered_map<uint64_t, int> hc;
            for (int j = 0; j + n <= (int)h.size(); ++j) hc[hash_seq(&h[j], n)]++;
            total[n - 1] += double((int)h.size() - n + 1);
            for (const auto& kv : hc) {
                auto it = rc.find(kv.first);
                if (it != rc.end()) match[n - 1] += double(min(kv.second, it->second));
            }
        }
    }
    double bp = (hyp_len > ref_len) ? 1.0 : (hyp_len <= 0 ? 0.0 : exp(1.0 - ref_len / hyp_len));
    double log_p = 0.0;
    for (int n = 0; n < 4; ++n) {
        double p = (total[n] > 0) ? ((match[n] + 1e-9) / (total[n] + 1e-9)) : 1e-9;
        log_p += 0.25 * log(p);
    }
    return 100.0 * bp * exp(log_p);
}

int main(int argc, char** argv) {
    string train_src, train_tgt, eval_src, out_hyp;
    string dev_src, dev_tgt;
    int ibm1_iters = 4, ibm2_iters = 4, max_phrase_len = 5, lm_order = 4;
    int beam_size = 16, dist_limit = 4, max_cands = 12, min_count = 1;
    int tune_rounds = 0;
    double tension = 4.0, p0 = 0.08;
    DecoderWeights w;

    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto next = [&]() -> string { return argv[++i]; };
        if (a == "--train_src") train_src = next();
        else if (a == "--train_tgt") train_tgt = next();
        else if (a == "--eval_src") eval_src = next();
        else if (a == "--out_hyp") out_hyp = next();
        else if (a == "--dev_src") dev_src = next();
        else if (a == "--dev_tgt") dev_tgt = next();
        else if (a == "--ibm1_iters") ibm1_iters = stoi(next());
        else if (a == "--ibm2_iters") ibm2_iters = stoi(next());
        else if (a == "--max_phrase_len") max_phrase_len = stoi(next());
        else if (a == "--lm_order") lm_order = stoi(next());
        else if (a == "--beam_size") beam_size = stoi(next());
        else if (a == "--dist_limit") dist_limit = stoi(next());
        else if (a == "--max_cands") max_cands = stoi(next());
        else if (a == "--min_count") min_count = stoi(next());
        else if (a == "--tune_rounds") tune_rounds = stoi(next());
        else if (a == "--tension") tension = stod(next());
        else if (a == "--p0") p0 = stod(next());
        else if (a == "--w_lm") w.w_lm = stod(next());
        else if (a == "--w_pf") w.w_pf = stod(next());
        else if (a == "--w_pb") w.w_pb = stod(next());
        else if (a == "--w_lf") w.w_lf = stod(next());
        else if (a == "--w_lb") w.w_lb = stod(next());
        else if (a == "--w_wp") w.w_wp = stod(next());
        else if (a == "--w_pp") w.w_pp = stod(next());
        else if (a == "--w_dist") w.w_dist = stod(next());
    }

    Vocab src_vocab, tgt_vocab;
    auto tr_s = read_corpus(train_src, src_vocab, true);
    auto tr_t = read_corpus(train_tgt, tgt_vocab, true);
    auto ev_s = read_corpus(eval_src, src_vocab, false);

    cerr << "Loaded train=" << tr_s.size() << " eval=" << ev_s.size()
         << " Vsrc=" << src_vocab.id2str.size() << " Vtgt=" << tgt_vocab.id2str.size() << "\n";

    cerr << "Training forward fast_align EM...\n";
    AlignModel m_fwd;
    m_fwd.train(tr_s, tr_t, ibm1_iters, ibm2_iters, tension, p0);

    cerr << "Training backward fast_align EM...\n";
    AlignModel m_bwd;
    m_bwd.train(tr_t, tr_s, ibm1_iters, ibm2_iters, tension, p0);

    cerr << "Building phrase table...\n";
    PhraseTable pt;
    pt.build(tr_s, tr_t, m_fwd.viterbi, m_bwd.viterbi, m_fwd, m_bwd, max_phrase_len, max_cands, min_count);
    cerr << "Phrase table entries: " << pt.table.size() << "\n";

    cerr << "Training target LM (order " << lm_order << ")...\n";
    NgramLM lm;
    lm.train(tr_t, lm_order);
    cerr << "LM unigrams=" << lm.cnt[1].size() << "\n";

    if (tune_rounds > 0 && !dev_src.empty() && !dev_tgt.empty()) {
        auto dv_s = read_corpus(dev_src, src_vocab, false);
        auto dv_t = read_corpus(dev_tgt, tgt_vocab, false);
        auto eval_w = [&](const DecoderWeights& cand_w) {
            vector<vector<uint32_t>> hyps(dv_s.size());
            for (size_t i = 0; i < dv_s.size(); ++i)
                hyps[i] = decode_segment(dv_s[i], pt, lm, cand_w, min(beam_size, 12), dist_limit);
            return corpus_bleu_tok(hyps, dv_t);
        };
        double best_bleu = eval_w(w);
        cerr << "[tune] init dev BLEU=" << best_bleu << "\n";

        double* ptrs[8] = {&w.w_lm, &w.w_pf, &w.w_pb, &w.w_lf, &w.w_lb, &w.w_wp, &w.w_pp, &w.w_dist};
        const char* names[8] = {"w_lm", "w_pf", "w_pb", "w_lf", "w_lb", "w_wp", "w_pp", "w_dist"};
        double steps[8] = {0.20, 0.20, 0.15, 0.15, 0.15, 0.20, 0.20, 0.10};

        for (int r = 0; r < tune_rounds; ++r) {
            double scale = pow(0.6, r);
            for (int k = 0; k < 8; ++k) {
                double base = *ptrs[k];
                double best_val = base;
                double delta = steps[k] * scale;
                for (double mult : {-2.0, -1.0, 1.0, 2.0}) {
                    *ptrs[k] = base + mult * delta;
                    double b = eval_w(w);
                    if (b > best_bleu + 1e-4) {
                        best_bleu = b;
                        best_val = *ptrs[k];
                    }
                }
                *ptrs[k] = best_val;
            }
            cerr << "[tune] round " << (r + 1) << " dev BLEU=" << best_bleu << " |";
            for (int k = 0; k < 8; ++k) cerr << " " << names[k] << "=" << *ptrs[k];
            cerr << "\n";
        }
    }

    cerr << "Decoding " << ev_s.size() << " eval sentences...\n";
    ofstream out(out_hyp);
    for (size_t i = 0; i < ev_s.size(); ++i) {
        auto d = decode_segment(ev_s[i], pt, lm, w, beam_size, dist_limit);
        for (size_t j = 0; j < d.size(); ++j) {
            if (j) out << ' ';
            if (d[j] == 3u) out << "<unk>";
            else if (d[j] >= 4u) out << tgt_vocab.id2str[d[j]];
        }
        out << '\n';
    }
    cerr << "Done.\n";
    return 0;
}
