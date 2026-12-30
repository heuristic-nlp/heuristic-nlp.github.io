import math
import sys
import time
from collections import Counter, defaultdict
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from seqeval.metrics import f1_score as seqeval_f1
from common import BENCHMARK_ROOT, load_json, load_jsonl, save_result


def word_shape(w):
    out = []
    for ch in w:
        if ch.isupper():
            out.append("X")
        elif ch.islower():
            out.append("x")
        elif ch.isdigit():
            out.append("d")
        else:
            out.append(ch)
    # compress runs > 2
    res = []
    for c in out:
        if len(res) >= 2 and res[-1] == c and res[-2] == c:
            continue
        res.append(c)
    return "".join(res)


def token_features(toks, i):
    w = toks[i]
    wl = w.lower()
    feats = [
        ("W", w),
        ("WL", wl),
        ("SH", word_shape(w)),
        ("BOS", "1" if i == 0 else "0"),
        ("CAP", "1" if (w and w[0].isupper()) else "0"),
        ("ALLC", "1" if (w.isupper() and len(w) > 1) else "0"),
        ("DIG", "1" if any(c.isdigit() for c in w) else "0"),
        ("HYP", "1" if "-" in w else "0"),
    ]
    if len(wl) >= 2:
        feats.append(("S2", wl[-2:]))
        feats.append(("P2", wl[:2]))
    if len(wl) >= 3:
        feats.append(("S3", wl[-3:]))
        feats.append(("P3", wl[:3]))
    if len(wl) >= 4:
        feats.append(("S4", wl[-4:]))
    if i > 0:
        feats.append(("PW", toks[i - 1].lower()))
    else:
        feats.append(("PW", "<BOS>"))
    if i + 1 < len(toks):
        feats.append(("NW", toks[i + 1].lower()))
    else:
        feats.append(("NW", "<EOS>"))
    return feats


class ContextNBHMM:
    def __init__(self, weights=None, smoothing=0.3):
        self.weights = weights or {
            "W": 1.0, "WL": 0.6, "SH": 0.5, "BOS": 0.1,
            "CAP": 0.35, "ALLC": 0.25, "DIG": 0.25, "HYP": 0.15,
            "S2": 0.25, "S3": 0.45, "S4": 0.45, "P2": 0.15, "P3": 0.25,
            "PW": 0.55, "NW": 0.45,
        }
        self.smoothing = smoothing
        self.tags = []
        self.tag_to_id = {}
        self.trans_logp = []
        self.start_logp = []
        self.end_logp = []
        self.prior_logp = []
        self.feat_counts = {}
        self.feat_totals = {}
        self.valid_trans = []

    def fit(self, sentences, tag_seqs, is_bio=False):
        tag_counts = Counter()
        trans_counts = defaultdict(Counter)
        start_counts = Counter()
        end_counts = Counter()
        fc = defaultdict(lambda: defaultdict(Counter))

        for toks, tags in zip(sentences, tag_seqs):
            if not toks:
                continue
            start_counts[tags[0]] += 1
            end_counts[tags[-1]] += 1
            for i, (w, t) in enumerate(zip(toks, tags)):
                tag_counts[t] += 1
                if i > 0:
                    trans_counts[tags[i - 1]][t] += 1
                for ftype, fval in token_features(toks, i):
                    fc[ftype][fval][t] += 1

        self.tags = sorted(tag_counts.keys())
        self.tag_to_id = {t: i for i, t in enumerate(self.tags)}
        T = len(self.tags)
        total_toks = max(sum(tag_counts.values()), 1)
        alpha = self.smoothing

        self.prior_logp = [math.log((tag_counts[t] + alpha) / (total_toks + alpha * T)) for t in self.tags]
        n_sent = max(sum(start_counts.values()), 1)
        self.start_logp = [math.log((start_counts[t] + alpha) / (n_sent + alpha * T)) for t in self.tags]
        self.end_logp = [math.log((end_counts[t] + alpha) / (tag_counts[t] + alpha * T)) for t in self.tags]

        self.trans_logp = [[0.0] * T for _ in range(T)]
        self.valid_trans = [[True] * T for _ in range(T)]
        for i, t1 in enumerate(self.tags):
            denom = sum(trans_counts[t1].values()) + alpha * T
            for j, t2 in enumerate(self.tags):
                self.trans_logp[i][j] = math.log((trans_counts[t1][t2] + alpha) / denom)
                if is_bio and t2.startswith("I-"):
                    ent = t2[2:]
                    if not (t1 == f"B-{ent}" or t1 == f"I-{ent}"):
                        self.valid_trans[i][j] = False

        # Precompute smoothed log-likelihood ratio per feature value: log P(fval | t) - log P(fval)
        self.feat_ll = {}
        tag_denoms = [float(tag_counts[t]) for t in self.tags]
        for ftype, val_map in fc.items():
            d = {}
            V = max(len(val_map), 1)
            for fval, tcnt in val_map.items():
                tot_fv = sum(tcnt.values())
                if ftype in ("W", "WL", "PW", "NW") and tot_fv < 1:
                    continue
                p_fv = (tot_fv + alpha) / (total_toks + alpha * V)
                row = [0.0] * T
                for ti, t in enumerate(self.tags):
                    c = tcnt.get(t, 0)
                    p_fv_t = (c + alpha) / (tag_denoms[ti] + alpha * V)
                    row[ti] = math.log(p_fv_t / p_fv)
                d[fval] = row
            self.feat_ll[ftype] = d

    def predict_sentence(self, toks, is_bio=False, trans_scale=1.0):
        if not toks:
            return []
        T = len(self.tags)
        L = len(toks)

        def emit_vec(pos):
            sc = list(self.prior_logp)
            for ftype, fval in token_features(toks, pos):
                w = self.weights.get(ftype, 0.0)
                if w == 0.0:
                    continue
                row = self.feat_ll.get(ftype, {}).get(fval)
                if row is not None:
                    for ti in range(T):
                        sc[ti] += w * row[ti]
            return sc

        em = emit_vec(0)
        dp = [self.start_logp[i] * trans_scale + em[i] for i in range(T)]
        if is_bio:
            for i, t in enumerate(self.tags):
                if t.startswith("I-"):
                    dp[i] = -1e18

        bp = []
        for pos in range(1, L):
            em = emit_vec(pos)
            new_dp = [-1e18] * T
            cur_bp = [0] * T
            for j in range(T):
                best_val = -1e18
                best_i = 0
                ej = em[j]
                for i in range(T):
                    if is_bio and not self.valid_trans[i][j]:
                        continue
                    val = dp[i] + trans_scale * self.trans_logp[i][j] + ej
                    if val > best_val:
                        best_val = val
                        best_i = i
                new_dp[j] = best_val
                cur_bp[j] = best_i
            dp = new_dp
            bp.append(cur_bp)

        best_last = max(range(T), key=lambda i: dp[i] + trans_scale * self.end_logp[i])
        seq = [best_last]
        for cur_bp in reversed(bp):
            seq.append(cur_bp[seq[-1]])
        seq.reverse()
        return [self.tags[i] for i in seq]


def load_seq_dataset(ds_name):
    ds_dir = BENCHMARK_ROOT / "sequence_labeling" / ds_name
    meta = load_json(ds_dir / "metadata.json")
    train_rows = load_jsonl(ds_dir / "train.jsonl")
    test_rows = load_jsonl(ds_dir / "test.jsonl")
    if ds_name == "ud_ewt_pos":
        tr_x = [r["tokens"] for r in train_rows if r["tokens"]]
        tr_y = [r["upos"] for r in train_rows if r["tokens"]]
        ev_x = [r["tokens"] for r in test_rows if r["tokens"]]
        ev_y = [r["upos"] for r in test_rows if r["tokens"]]
        is_bio = False
    else:
        names = meta["label_schemas"]["ner_tags"]["names"]
        tr_x = [r["tokens"] for r in train_rows if r["tokens"]]
        tr_y = [[names[i] for i in r["ner_tags"]] for r in train_rows if r["tokens"]]
        ev_x = [r["tokens"] for r in test_rows if r["tokens"]]
        ev_y = [[names[i] for i in r["ner_tags"]] for r in test_rows if r["tokens"]]
        is_bio = True
    return tr_x, tr_y, ev_x, ev_y, is_bio


def main():
    for ds_name in ["conll2003", "ud_ewt_pos", "wnut17"]:
        t0 = time.time()
        tr_x, tr_y, ev_x, ev_y, is_bio = load_seq_dataset(ds_name)

        # Tune trans_scale on internal dev split carved from train.jsonl
        n_dev = max(300, len(tr_x) // 10)
        fit_x, fit_y = tr_x[:-n_dev], tr_y[:-n_dev]
        dev_x, dev_y = tr_x[-n_dev:], tr_y[-n_dev:]
        m_dev = ContextNBHMM(smoothing=0.3)
        m_dev.fit(fit_x, fit_y, is_bio=is_bio)
        best_ts = 1.0
        best_sc = -1.0
        for ts in [0.5, 1.0, 1.5, 2.5, 3.5]:
            ps = [m_dev.predict_sentence(s, is_bio=is_bio, trans_scale=ts) for s in dev_x]
            if is_bio:
                sc = seqeval_f1(dev_y, ps)
            else:
                corr = sum(p == g for a, b in zip(ps, dev_y) for p, g in zip(a, b))
                tot = sum(len(b) for b in dev_y)
                sc = corr / max(tot, 1)
            if sc > best_sc:
                best_sc = sc
                best_ts = ts

        model = ContextNBHMM(smoothing=0.3)
        model.fit(tr_x, tr_y, is_bio=is_bio)
        preds = [model.predict_sentence(s, is_bio=is_bio, trans_scale=best_ts) for s in ev_x]

        correct = sum(p == g for ps, gs in zip(preds, ev_y) for p, g in zip(ps, gs))
        total = sum(len(gs) for gs in ev_y)
        tok_acc = 100.0 * correct / max(total, 1)
        if is_bio:
            ent_f1 = 100.0 * seqeval_f1(ev_y, preds)
            metrics = {"entity_f1": ent_f1, "token_accuracy": tok_acc}
        else:
            metrics = {"token_accuracy": tok_acc}

        save_result(
            iteration=2,
            category="sequence_labeling",
            dataset=ds_name,
            method=f"Rich Context-NB HMM (shape/affix/lr-ctx) + BIO Viterbi (ts={best_ts})",
            eval_split="test",
            num_train=len(tr_x),
            num_eval=len(ev_x),
            metrics=metrics,
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
