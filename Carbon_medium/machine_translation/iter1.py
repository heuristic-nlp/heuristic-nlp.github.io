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

static inline uint64_t pack_pair(uint32_t a, uint32_t b) {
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

// IBM Model 1 EM training: P(tgt | src) with NULL token 0 on src side
static unordered_map<uint64_t, float> train_ibm1(
    const vector<vector<uint32_t>>& src_sents,
    const vector<vector<uint32_t>>& tgt_sents,
    size_t tgt_vocab_size,
    int num_iters
) {
    const size_t N = src_sents.size();
    unordered_map<uint64_t, float> tprob;
    tprob.reserve(4000000);

    uint32_t max_s = 0;
    for (size_t n = 0; n < N; ++n) {
        const auto& s = src_sents[n];
        const auto& t = tgt_sents[n];
        if (s.empty() || t.empty()) continue;
        float init_val = 1.0f / float(tgt_vocab_size);
        for (uint32_t sw : s) if (sw > max_s) max_s = sw;
        for (uint32_t tw : t) {
            tprob[pack_pair(0, tw)] = init_val;
            for (uint32_t sw : s) {
                tprob[pack_pair(sw, tw)] = init_val;
            }
        }
    }

    for (int it = 0; it < num_iters; ++it) {
        unordered_map<uint64_t, double> counts;
        counts.reserve(tprob.size());
        vector<double> total_s(max_s + 2, 0.0);

        int nthreads = omp_get_max_threads();
        vector<unordered_map<uint64_t, double>> local_counts(nthreads);
        vector<vector<double>> local_totals(nthreads, vector<double>(max_s + 2, 0.0));
        for (int th = 0; th < nthreads; ++th) local_counts[th].reserve(tprob.size() / 4 + 1024);

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& lc = local_counts[tid];
            auto& lt = local_totals[tid];

            #pragma omp for schedule(dynamic, 256)
            for (size_t n = 0; n < N; ++n) {
                const auto& s = src_sents[n];
                const auto& t = tgt_sents[n];
                if (s.empty() || t.empty()) continue;
                for (uint32_t tw : t) {
                    double z = 0.0;
                    auto it0 = tprob.find(pack_pair(0, tw));
                    double p0 = (it0 != tprob.end()) ? it0->second : 1e-9;
                    z += p0;
                    for (uint32_t sw : s) {
                        auto its = tprob.find(pack_pair(sw, tw));
                        z += (its != tprob.end()) ? its->second : 1e-9;
                    }
                    if (z <= 0.0) continue;
                    double c0 = p0 / z;
                    lc[pack_pair(0, tw)] += c0;
                    lt[0] += c0;
                    for (uint32_t sw : s) {
                        auto its = tprob.find(pack_pair(sw, tw));
                        double ps = (its != tprob.end()) ? its->second : 1e-9;
                        double cs = ps / z;
                        lc[pack_pair(sw, tw)] += cs;
                        lt[sw] += cs;
                    }
                }
            }
        }

        for (int th = 0; th < nthreads; ++th) {
            for (const auto& kv : local_counts[th]) counts[kv.first] += kv.second;
            for (size_t i = 0; i < total_s.size(); ++i) total_s[i] += local_totals[th][i];
        }

        for (auto& kv : tprob) {
            uint32_t sw = uint32_t(kv.first >> 32);
            auto itc = counts.find(kv.first);
            double c = (itc != counts.end()) ? itc->second : 0.0;
            double denom = total_s[sw];
            kv.second = (denom > 0.0) ? float(max(c / denom, 1e-9)) : 1e-9f;
        }
    }
    return tprob;
}

// Symmetrize alignments via grow-diag-final
static vector<pair<int, int>> grow_diag_final(
    int slen, int tlen,
    const vector<int>& f2e,
    const vector<int>& e2f
) {
    vector<vector<bool>> A(slen, vector<bool>(tlen, false));
    vector<vector<bool>> unionA(slen, vector<bool>(tlen, false));
    vector<bool> s_aligned(slen, false), t_aligned(tlen, false);

    for (int i = 0; i < slen; ++i) {
        if (f2e[i] >= 0) unionA[i][f2e[i]] = true;
    }
    for (int j = 0; j < tlen; ++j) {
        if (e2f[j] >= 0) {
            unionA[e2f[j]][j] = true;
            if (f2e[e2f[j]] == j) {
                A[e2f[j]][j] = true;
                s_aligned[e2f[j]] = true;
                t_aligned[j] = true;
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
                        if ((!s_aligned[ni] || !t_aligned[nj]) && unionA[ni][nj] && !A[ni][nj]) {
                            A[ni][nj] = true;
                            s_aligned[ni] = true;
                            t_aligned[nj] = true;
                            added = true;
                        }
                    }
                }
            }
        }
    }

    for (int i = 0; i < slen; ++i) {
        for (int j = 0; j < tlen; ++j) {
            if ((!s_aligned[i] || !t_aligned[j]) && unionA[i][j] && !A[i][j]) {
                A[i][j] = true;
                s_aligned[i] = true;
                t_aligned[j] = true;
            }
        }
    }

    vector<pair<int, int>> pts;
    for (int i = 0; i < slen; ++i)
        for (int j = 0; j < tlen; ++j)
            if (A[i][j]) pts.push_back({i, j});
    return pts;
}

struct PhraseCand {
    vector<uint32_t> tgt;
    float score;
};

struct VecHash {
    size_t operator()(const vector<uint32_t>& v) const noexcept {
        size_t h = 1469598103934665603ULL;
        for (uint32_t x : v) {
            h ^= size_t(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct PairVecHash {
    size_t operator()(const pair<vector<uint32_t>, vector<uint32_t>>& p) const noexcept {
        VecHash vh;
        size_t h1 = vh(p.first);
        size_t h2 = vh(p.second);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

int main(int argc, char** argv) {
    if (argc < 5) {
        cerr << "Usage: mt_iter1_core train_src train_tgt eval_src out_hyps\n";
        return 1;
    }
    string train_src_path = argv[1];
    string train_tgt_path = argv[2];
    string eval_src_path  = argv[3];
    string out_hyps_path  = argv[4];

    Vocab svoc, tvoc;
    vector<vector<uint32_t>> train_s, train_t;

    {
        ifstream fs(train_src_path), ft(train_tgt_path);
        string ls, lt;
        while (getline(fs, ls) && getline(ft, lt)) {
            auto ws = split_ws(ls);
            auto wt = split_ws(lt);
            if (ws.empty() || wt.empty() || ws.size() > 80 || wt.size() > 80) continue;
            vector<uint32_t> is, it;
            is.reserve(ws.size()); it.reserve(wt.size());
            for (const auto& w : ws) is.push_back(svoc.add(w));
            for (const auto& w : wt) it.push_back(tvoc.add(w));
            train_s.push_back(move(is));
            train_t.push_back(move(it));
        }
    }
    const size_t N = train_s.size();

    // 1. Bidirectional IBM Model 1 (5 EM iters each)
    auto p_t_given_s = train_ibm1(train_s, train_t, tvoc.i2w.size(), 5);
    auto p_s_given_t = train_ibm1(train_t, train_s, svoc.i2w.size(), 5);

    // 2. Build Target Bigram Language Model (Add-k + Jelinek-Mercer interpolation)
    vector<uint64_t> uni_cnt(tvoc.i2w.size(), 0);
    unordered_map<uint64_t, uint32_t> bi_cnt;
    bi_cnt.reserve(2000000);
    uint64_t total_tgt_toks = 0;

    for (const auto& t : train_t) {
        uint32_t prev = 1;
        uni_cnt[1]++;
        for (uint32_t w : t) {
            uni_cnt[w]++;
            total_tgt_toks++;
            bi_cnt[pack_pair(prev, w)]++;
            prev = w;
        }
        uni_cnt[2]++;
        total_tgt_toks++;
        bi_cnt[pack_pair(prev, 2)]++;
    }
    double V_tgt = double(tvoc.i2w.size());
    auto lm_logprob = [&](uint32_t prev, uint32_t cur) -> float {
        double p_uni = (double(uni_cnt[cur]) + 0.1) / (double(total_tgt_toks) + 0.1 * V_tgt);
        auto itb = bi_cnt.find(pack_pair(prev, cur));
        uint32_t bc = (itb != bi_cnt.end()) ? itb->second : 0;
        uint64_t pc = uni_cnt[prev];
        double p_bi = (pc > 0) ? (double(bc) / double(pc)) : 0.0;
        return float(log(0.75 * p_bi + 0.25 * p_uni + 1e-12));
    };

    // 3. Symmetrized alignment & Phrase Extraction (max_len = 4)
    const int MAX_PHRASE = 4;
    unordered_map<pair<vector<uint32_t>, vector<uint32_t>>, uint32_t, PairVecHash> pair_counts;
    unordered_map<vector<uint32_t>, uint32_t, VecHash> src_phrase_counts;
    unordered_map<vector<uint32_t>, uint32_t, VecHash> tgt_phrase_counts;
    pair_counts.reserve(3000000);
    src_phrase_counts.reserve(1500000);
    tgt_phrase_counts.reserve(1500000);

    for (size_t n = 0; n < N; ++n) {
        const auto& s = train_s[n];
        const auto& t = train_t[n];
        int slen = (int)s.size(), tlen = (int)t.size();

        vector<int> f2e(slen, -1);
        for (int i = 0; i < slen; ++i) {
            auto it0 = p_s_given_t.find(pack_pair(0, s[i]));
            float best_p = (it0 != p_s_given_t.end()) ? it0->second * 1.1f : 1e-9f;
            int best_j = -1;
            for (int j = 0; j < tlen; ++j) {
                auto it = p_s_given_t.find(pack_pair(t[j], s[i]));
                float p = (it != p_s_given_t.end()) ? it->second : 1e-9f;
                if (p > best_p) { best_p = p; best_j = j; }
            }
            f2e[i] = best_j;
        }

        vector<int> e2f(tlen, -1);
        for (int j = 0; j < tlen; ++j) {
            auto it0 = p_t_given_s.find(pack_pair(0, t[j]));
            float best_p = (it0 != p_t_given_s.end()) ? it0->second * 1.1f : 1e-9f;
            int best_i = -1;
            for (int i = 0; i < slen; ++i) {
                auto it = p_t_given_s.find(pack_pair(s[i], t[j]));
                float p = (it != p_t_given_s.end()) ? it->second : 1e-9f;
                if (p > best_p) { best_p = p; best_i = i; }
            }
            e2f[j] = best_i;
        }

        auto pts = grow_diag_final(slen, tlen, f2e, e2f);
        if (pts.empty()) continue;

        vector<int> s_min(slen, 1e9), s_max(slen, -1);
        vector<int> t_cnt(tlen, 0);
        for (auto [i, j] : pts) {
            s_min[i] = min(s_min[i], j);
            s_max[i] = max(s_max[i], j);
            t_cnt[j]++;
        }

        vector<vector<int>> align_in_s(slen);
        for (auto [i, j] : pts) align_in_s[i].push_back(j);

        for (int i1 = 0; i1 < slen; ++i1) {
            int j_lo = 1e9, j_hi = -1;
            int max_i2 = min(slen, i1 + MAX_PHRASE);
            for (int i2 = i1; i2 < max_i2; ++i2) {
                if (s_max[i2] >= 0) {
                    j_lo = min(j_lo, s_min[i2]);
                    j_hi = max(j_hi, s_max[i2]);
                }
                if (j_hi < 0 || (j_hi - j_lo + 1) > MAX_PHRASE) continue;

                int inside_pts = 0;
                for (int ii = i1; ii <= i2; ++ii) {
                    for (int jj : align_in_s[ii]) {
                        if (jj >= j_lo && jj <= j_hi) inside_pts++;
                    }
                }
                int total_t_pts = 0;
                for (int jj = j_lo; jj <= j_hi; ++jj) total_t_pts += t_cnt[jj];
                if (inside_pts != total_t_pts || inside_pts == 0) continue;

                for (int e_lo = j_lo; e_lo >= 0 && (j_hi - e_lo + 1) <= MAX_PHRASE; --e_lo) {
                    if (e_lo < j_lo && t_cnt[e_lo] > 0) break;
                    for (int e_hi = j_hi; e_hi < tlen && (e_hi - e_lo + 1) <= MAX_PHRASE; ++e_hi) {
                        if (e_hi > j_hi && t_cnt[e_hi] > 0) break;
                        vector<uint32_t> sp(s.begin() + i1, s.begin() + i2 + 1);
                        vector<uint32_t> tp(t.begin() + e_lo, t.begin() + e_hi + 1);
                        pair_counts[{sp, tp}]++;
                        src_phrase_counts[sp]++;
                        tgt_phrase_counts[tp]++;
                    }
                }
            }
        }
    }

    unordered_map<vector<uint32_t>, vector<PhraseCand>, VecHash> phrase_table;
    phrase_table.reserve(src_phrase_counts.size());

    for (const auto& kv : pair_counts) {
        const auto& sp = kv.first.first;
        const auto& tp = kv.first.second;
        uint32_t c_st = kv.second;
        if (c_st == 1 && (sp.size() > 2 || tp.size() > 2)) continue;
        uint32_t c_s = src_phrase_counts[sp];
        uint32_t c_t = tgt_phrase_counts[tp];
        float log_p_t_s = log((float(c_st) + 0.05f) / (float(c_s) + 0.5f));
        float log_p_s_t = log((float(c_st) + 0.05f) / (float(c_t) + 0.5f));
        float tm_score = 0.65f * log_p_t_s + 0.35f * log_p_s_t;
        phrase_table[sp].push_back({tp, tm_score});
    }

    unordered_map<uint32_t, vector<pair<float, uint32_t>>> word_top;
    for (const auto& kv : p_t_given_s) {
        uint32_t sw = uint32_t(kv.first >> 32);
        uint32_t tw = uint32_t(kv.first & 0xFFFFFFFFULL);
        if (sw == 0 || tw <= 2) continue;
        if (kv.second > 0.01f) {
            word_top[sw].push_back({kv.second, tw});
        }
    }
    for (auto& kv : word_top) {
        uint32_t sw = kv.first;
        vector<uint32_t> sp = {sw};
        if (phrase_table.find(sp) != phrase_table.end()) continue;
        auto& vec = kv.second;
        sort(vec.rbegin(), vec.rend());
        for (size_t k = 0; k < min<size_t>(5, vec.size()); ++k) {
            phrase_table[sp].push_back({{vec[k].second}, float(log(vec[k].first)) - 0.5f});
        }
    }

    for (auto& kv : phrase_table) {
        auto& cands = kv.second;
        sort(cands.begin(), cands.end(), [](const PhraseCand& a, const PhraseCand& b) {
            return a.score > b.score;
        });
        if (cands.size() > 15) cands.resize(15);
    }

    vector<vector<string>> eval_raw;
    {
        ifstream fe(eval_src_path);
        string line;
        while (getline(fe, line)) {
            eval_raw.push_back(split_ws(line));
        }
    }

    vector<string> decoded(eval_raw.size());
    const int BEAM_SIZE = 24;
    const float LM_WEIGHT = 0.38f;
    const float WORD_PEN = 0.35f;
    const float PHRASE_PEN = -0.15f;

    #pragma omp parallel for schedule(dynamic, 32)
    for (size_t idx = 0; idx < eval_raw.size(); ++idx) {
        const auto& ws = eval_raw[idx];
        int L = (int)ws.size();
        if (L == 0) {
            decoded[idx] = "";
            continue;
        }
        vector<int64_t> sids(L);
        for (int i = 0; i < L; ++i) sids[i] = svoc.get(ws[i]);

        struct Hyp {
            float score;
            uint32_t last_w;
            vector<string> out_words;
        };

        vector<vector<Hyp>> chart(L + 1);
        chart[0].push_back({0.0f, 1, {}});

        for (int pos = 0; pos < L; ++pos) {
            if (chart[pos].empty()) continue;
            auto& beam = chart[pos];
            sort(beam.begin(), beam.end(), [](const Hyp& a, const Hyp& b) {
                return a.score > b.score;
            });
            if ((int)beam.size() > BEAM_SIZE) beam.resize(BEAM_SIZE);

            vector<Hyp> recombined;
            recombined.reserve(beam.size());
            unordered_set<uint32_t> seen_last;
            for (auto& h : beam) {
                if (seen_last.insert(h.last_w).second) {
                    recombined.push_back(move(h));
                }
            }

            int max_end = min(L, pos + MAX_PHRASE);
            bool any_phrase_at_pos = false;
            for (int end = pos + 1; end <= max_end; ++end) {
                bool all_known = true;
                vector<uint32_t> sp;
                sp.reserve(end - pos);
                for (int k = pos; k < end; ++k) {
                    if (sids[k] < 0) { all_known = false; break; }
                    sp.push_back((uint32_t)sids[k]);
                }
                if (!all_known) continue;
                auto it = phrase_table.find(sp);
                if (it == phrase_table.end()) continue;
                any_phrase_at_pos = true;

                for (const auto& h : recombined) {
                    for (const auto& cand : it->second) {
                        float sc = h.score + cand.score + PHRASE_PEN + WORD_PEN * float(cand.tgt.size());
                        uint32_t prev_w = h.last_w;
                        for (uint32_t tw : cand.tgt) {
                            sc += LM_WEIGHT * lm_logprob(prev_w, tw);
                            prev_w = tw;
                        }
                        Hyp nh;
                        nh.score = sc;
                        nh.last_w = prev_w;
                        nh.out_words = h.out_words;
                        nh.out_words.reserve(h.out_words.size() + cand.tgt.size());
                        for (uint32_t tw : cand.tgt) nh.out_words.push_back(tvoc.i2w[tw]);
                        chart[end].push_back(move(nh));
                    }
                }
            }

            if (!any_phrase_at_pos || chart[pos + 1].empty()) {
                for (const auto& h : recombined) {
                    Hyp nh;
                    nh.score = h.score - 6.0f;
                    nh.last_w = h.last_w;
                    nh.out_words = h.out_words;
                    nh.out_words.push_back(ws[pos]);
                    chart[pos + 1].push_back(move(nh));
                }
            }
        }

        if (chart[L].empty()) {
            ostringstream oss;
            for (int i = 0; i < L; ++i) {
                if (i) oss << ' ';
                oss << ws[i];
            }
            decoded[idx] = oss.str();
        } else {
            float best_sc = -1e30f;
            int best_k = 0;
            for (int k = 0; k < (int)chart[L].size(); ++k) {
                float sc = chart[L][k].score + LM_WEIGHT * lm_logprob(chart[L][k].last_w, 2);
                if (sc > best_sc) { best_sc = sc; best_k = k; }
            }
            ostringstream oss;
            const auto& ow = chart[L][best_k].out_words;
            for (size_t i = 0; i < ow.size(); ++i) {
                if (i) oss << ' ';
                oss << ow[i];
            }
            decoded[idx] = oss.str();
        }
    }

    ofstream fo(out_hyps_path);
    for (const auto& s : decoded) fo << s << "\n";
    return 0;
}
"""

_FR_APOS_RE = re.compile(
    r"\b([ldjcmtsnqLDJCMTSNQ]|qu|Qu|jusqu|Jusqu|lorsqu|Lorsqu|puisqu|Puisqu)'(?=\w)",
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
            or (lang == "fr" and prev.endswith("'") and len(prev.lstrip()) <= 7)
        ):
            out.append(tok)
        elif tok in attach_left or tok.lower() in en_clitics:
            out.append(tok)
        elif lang == "fr" and tok.lower() in fr_hyph:
            out.append(tok)
        else:
            out.append(" " + tok)
    res = "".join(out).strip()
    if res and res[0].islower():
        res = res[0].upper() + res[1:]
    return res


def ensure_binary():
    bin_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    os.makedirs(bin_dir, exist_ok=True)
    cpp_path = os.path.join(bin_dir, "mt_iter1_core.cpp")
    bin_path = os.path.join(bin_dir, "mt_iter1_core")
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
        return (
            [(r["en"], r["de"]) for r in tr],
            [(r["en"], r["de"]) for r in ev],
            "en",
            "de",
            "test",
        )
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
    t0 = time.time()
    train_pairs, eval_pairs, src_lang, tgt_lang, eval_split = load_mt_dataset(dataset)

    work_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    with tempfile.TemporaryDirectory(dir=work_dir) as tmpd:
        tr_src_f = os.path.join(tmpd, "train.src")
        tr_tgt_f = os.path.join(tmpd, "train.tgt")
        ev_src_f = os.path.join(tmpd, "eval.src")
        out_hyp_f = os.path.join(tmpd, "hyps.txt")

        with open(tr_src_f, "w", encoding="utf-8") as fs, open(tr_tgt_f, "w", encoding="utf-8") as ft:
            for s, t in train_pairs:
                fs.write(tokenize_mt(s, src_lang) + "\n")
                ft.write(tokenize_mt(t, tgt_lang) + "\n")

        with open(ev_src_f, "w", encoding="utf-8") as fe:
            for s, _ in eval_pairs:
                fe.write(tokenize_mt(s, src_lang) + "\n")

        subprocess.run([bin_path, tr_src_f, tr_tgt_f, ev_src_f, out_hyp_f], check=True)

        with open(out_hyp_f, "r", encoding="utf-8") as fo:
            raw_hyps = [line.rstrip("\n") for line in fo]

    hyps = [detokenize_mt(h, tgt_lang) for h in raw_hyps]
    refs = [t for _, t in eval_pairs]

    metrics = common.eval_mt(hyps, refs)
    common.save_result(
        iteration=1,
        category="machine_translation",
        dataset=dataset,
        method="Bidirectional IBM Model 1 EM + Grow-Diag-Final Phrase Table (4-gram) + Bigram LM Monotone Beam Search",
        eval_split=eval_split,
        num_train=len(train_pairs),
        num_eval=len(eval_pairs),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


if __name__ == "__main__":
    bin_path = ensure_binary()
    for ds in ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"]:
        run_mt(ds, bin_path)
