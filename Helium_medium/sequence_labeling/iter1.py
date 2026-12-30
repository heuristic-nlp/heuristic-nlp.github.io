import math
import sys
import time
from collections import Counter, defaultdict
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from seqeval.metrics import f1_score as seqeval_f1

from common import BENCHMARK_ROOT, load_json, load_jsonl, save_result


def word_shape_class(w):
    if not w:
        return "EMPTY"
    if all(ch.isdigit() for ch in w):
        return "NUM"
    if any(ch.isdigit() for ch in w):
        return "ALNUM"
    if w.isupper() and len(w) > 1:
        return "ALLCAPS"
    if w[0].isupper():
        return "INITCAP"
    if len(w) >= 3:
        return "SUF3_" + w[-3:].lower()
    return "LOWER"


class FirstOrderHMM:
    def __init__(self, smoothing=0.1, unk_threshold=2):
        self.smoothing = smoothing
        self.unk_threshold = unk_threshold
        self.tags = []
        self.tag_to_id = {}
        self.emit_logp = []
        self.shape_logp = []
        self.trans_logp = []
        self.start_logp = []
        self.end_logp = []
        self.vocab = set()
        self.default_emit = None

    def fit(self, sentences, tag_seqs):
        tag_counts = Counter()
        emit_counts = defaultdict(Counter)
        shape_counts = defaultdict(Counter)
        trans_counts = defaultdict(Counter)
        start_counts = Counter()
        end_counts = Counter()
        word_freq = Counter()

        for toks, tags in zip(sentences, tag_seqs):
            if not toks:
                continue
            for w in toks:
                word_freq[w] += 1

        self.vocab = {w for w, c in word_freq.items() if c >= self.unk_threshold}

        for toks, tags in zip(sentences, tag_seqs):
            if not toks:
                continue
            start_counts[tags[0]] += 1
            end_counts[tags[-1]] += 1
            prev_t = None
            for w, t in zip(toks, tags):
                tag_counts[t] += 1
                if w in self.vocab:
                    emit_counts[t][w] += 1
                else:
                    shape_counts[t][word_shape_class(w)] += 1
                if prev_t is not None:
                    trans_counts[prev_t][t] += 1
                prev_t = t

        self.tags = sorted(tag_counts.keys())
        self.tag_to_id = {t: i for i, t in enumerate(self.tags)}
        T = len(self.tags)
        V = len(self.vocab) + 1
        S_set = set()
        for t in self.tags:
            S_set.update(shape_counts[t].keys())
        S = max(len(S_set), 1)
        alpha = self.smoothing

        n_sent = max(sum(start_counts.values()), 1)
        self.start_logp = [math.log((start_counts[t] + alpha) / (n_sent + alpha * T)) for t in self.tags]
        self.end_logp = [math.log((end_counts[t] + alpha) / (tag_counts[t] + alpha * T)) for t in self.tags]

        self.trans_logp = [[0.0] * T for _ in range(T)]
        for i, t1 in enumerate(self.tags):
            denom = sum(trans_counts[t1].values()) + alpha * T
            for j, t2 in enumerate(self.tags):
                self.trans_logp[i][j] = math.log((trans_counts[t1][t2] + alpha) / denom)

        self.emit_logp = {}
        self.shape_logp = {}
        self.default_emit = [0.0] * T
        for i, t in enumerate(self.tags):
            ec = emit_counts[t]
            denom_e = sum(ec.values()) + alpha * V
            self.default_emit[i] = math.log(alpha / denom_e)
            for w, c in ec.items():
                if w not in self.emit_logp:
                    self.emit_logp[w] = [None] * T
                self.emit_logp[w][i] = math.log((c + alpha) / denom_e)

            sc = shape_counts[t]
            denom_s = sum(sc.values()) + alpha * (S + 1)
            for sh in S_set:
                if sh not in self.shape_logp:
                    self.shape_logp[sh] = [math.log(alpha / denom_s)] * T
                self.shape_logp[sh][i] = math.log((sc[sh] + alpha) / denom_s)

        # Fallback per tag for completely unseen shape
        self.default_shape = [math.log(alpha / (sum(shape_counts[t].values()) + alpha * (S + 1))) for t in self.tags]

    def emit_scores(self, w):
        if w in self.vocab and w in self.emit_logp:
            row = self.emit_logp[w]
            return [row[i] if row[i] is not None else self.default_emit[i] for i in range(len(self.tags))]
        sh = word_shape_class(w)
        if sh in self.shape_logp:
            return self.shape_logp[sh]
        return self.default_shape

    def predict_sentence(self, toks):
        if not toks:
            return []
        T = len(self.tags)
        L = len(toks)
        em = self.emit_scores(toks[0])
        dp = [self.start_logp[i] + em[i] for i in range(T)]
        bp = []
        for pos in range(1, L):
            em = self.emit_scores(toks[pos])
            new_dp = [-1e18] * T
            cur_bp = [0] * T
            for j in range(T):
                best_val = -1e18
                best_i = 0
                ej = em[j]
                for i in range(T):
                    val = dp[i] + self.trans_logp[i][j] + ej
                    if val > best_val:
                        best_val = val
                        best_i = i
                new_dp[j] = best_val
                cur_bp[j] = best_i
            dp = new_dp
            bp.append(cur_bp)
        best_last = max(range(T), key=lambda i: dp[i] + self.end_logp[i])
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
        hmm = FirstOrderHMM(smoothing=0.1, unk_threshold=2)
        hmm.fit(tr_x, tr_y)
        preds = [hmm.predict_sentence(s) for s in ev_x]

        correct = sum(p == g for ps, gs in zip(preds, ev_y) for p, g in zip(ps, gs))
        total = sum(len(gs) for gs in ev_y)
        tok_acc = 100.0 * correct / max(total, 1)

        if is_bio:
            ent_f1 = 100.0 * seqeval_f1(ev_y, preds)
            metrics = {"entity_f1": ent_f1, "token_accuracy": tok_acc}
        else:
            metrics = {"token_accuracy": tok_acc}

        save_result(
            iteration=1,
            category="sequence_labeling",
            dataset=ds_name,
            method="First-order HMM + shape/suffix OOV backoff + Viterbi",
            eval_split="test",
            num_train=len(tr_x),
            num_eval=len(ev_x),
            metrics=metrics,
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
