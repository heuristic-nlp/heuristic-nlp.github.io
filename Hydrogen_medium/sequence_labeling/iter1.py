import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
import numpy as np
from seqeval.metrics import f1_score as seqeval_f1

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter1'

DATASETS = {
    'conll2003': ('train.jsonl', 'test.jsonl', 'test', 'ner_tags', True),
    'ud_ewt_pos': ('train.jsonl', 'test.jsonl', 'test', 'upos', False),
    'wnut17': ('train.jsonl', 'test.jsonl', 'test', 'ner_tags', True),
}

def word_signature(w):
    if not w:
        return '<EMPTY>'
    has_digit = any(c.isdigit() for c in w)
    has_upper = any(c.isupper() for c in w)
    has_lower = any(c.islower() for c in w)
    has_hyph = '-' in w
    if w[0] == '@' and len(w) > 1:
        return '<MENTION>'
    if w.startswith('http://') or w.startswith('https://') or w.startswith('www.'):
        return '<URL>'
    if w[0] == '#' and len(w) > 1:
        return '<HASHTAG>'
    if all(not c.isalnum() for c in w):
        return '<PUNCT>'
    if w.isdigit():
        return f'<NUM:{min(len(w), 4)}>'
    if has_digit and has_upper:
        return '<ALNUM_CAP>'
    if has_digit:
        return '<ALNUM>'
    if w.isupper():
        return '<ALLCAP>'
    if w[0].isupper() and has_lower:
        return '<INITCAP>'
    if has_upper:
        return '<MIXCAP>'
    if has_hyph:
        return '<HYPH>'
    suf = w[-3:] if len(w) >= 3 else w
    return f'<SUF:{suf.lower()}>'

def load_data(path, tag_key, tag_names):
    seqs_tokens, seqs_tags = [], []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            toks = row['tokens']
            if not toks:
                continue
            raw_tags = row[tag_key]
            if tag_names is not None:
                tags = [tag_names[t] for t in raw_tags]
            else:
                tags = list(raw_tags)
            seqs_tokens.append(toks)
            seqs_tags.append(tags)
    return seqs_tokens, seqs_tags

class HMMTagger:
    def __init__(self, trans_smooth=0.1, emit_smooth=0.05):
        self.trans_smooth = trans_smooth
        self.emit_smooth = emit_smooth

    def fit(self, seqs_tokens, seqs_tags):
        tag_counts = Counter()
        start_counts = Counter()
        trans_counts = defaultdict(Counter)
        emit_counts = defaultdict(Counter)
        lower_emit_counts = defaultdict(Counter)
        sig_emit_counts = defaultdict(Counter)
        vocab = set()
        lower_vocab = set()
        sigs = set()

        for toks, tags in zip(seqs_tokens, seqs_tags):
            if not toks:
                continue
            start_counts[tags[0]] += 1
            for i, (w, t) in enumerate(zip(toks, tags)):
                tag_counts[t] += 1
                emit_counts[t][w] += 1
                lw = w.lower()
                lower_emit_counts[t][lw] += 1
                sig = word_signature(w)
                sig_emit_counts[t][sig] += 1
                vocab.add(w)
                lower_vocab.add(lw)
                sigs.add(sig)
                if i > 0:
                    trans_counts[tags[i - 1]][t] += 1

        self.tags = sorted(tag_counts.keys())
        self.tag_to_id = {t: i for i, t in enumerate(self.tags)}
        T = len(self.tags)
        n_sents = len(seqs_tokens)

        self.log_start = np.zeros(T, dtype=np.float64)
        for i, t in enumerate(self.tags):
            self.log_start[i] = math.log((start_counts[t] + self.trans_smooth) / (n_sents + self.trans_smooth * T))

        self.log_trans = np.zeros((T, T), dtype=np.float64)
        for i, t1 in enumerate(self.tags):
            denom = sum(trans_counts[t1].values()) + self.trans_smooth * T
            for j, t2 in enumerate(self.tags):
                self.log_trans[i, j] = math.log((trans_counts[t1][t2] + self.trans_smooth) / denom)

        V = len(vocab) + 1
        LV = len(lower_vocab) + 1
        SV = len(sigs) + 1
        self.vocab = vocab
        self.lower_vocab = lower_vocab

        self.log_emit = {}
        self.log_lower_emit = {}
        self.log_sig_emit = {}
        self.log_oov = np.zeros(T, dtype=np.float64)

        self.default_w = np.array([math.log(self.emit_smooth / (tag_counts[t] + self.emit_smooth * V)) for t in self.tags])
        self.default_lw = np.array([math.log(self.emit_smooth / (tag_counts[t] + self.emit_smooth * LV)) for t in self.tags])
        self.default_sig = np.array([math.log(self.emit_smooth / (tag_counts[t] + self.emit_smooth * SV)) for t in self.tags])
        self.log_oov = self.default_sig.copy()

        for i, t in enumerate(self.tags):
            c_t = tag_counts[t]
            denom_w = c_t + self.emit_smooth * V
            denom_lw = c_t + self.emit_smooth * LV
            denom_sig = c_t + self.emit_smooth * SV
            for w, cnt in emit_counts[t].items():
                if w not in self.log_emit:
                    self.log_emit[w] = self.default_w.copy()
                self.log_emit[w][i] = math.log((cnt + self.emit_smooth) / denom_w)
            for lw, cnt in lower_emit_counts[t].items():
                if lw not in self.log_lower_emit:
                    self.log_lower_emit[lw] = self.default_lw.copy()
                self.log_lower_emit[lw][i] = math.log((cnt + self.emit_smooth) / denom_lw)
            for sig, cnt in sig_emit_counts[t].items():
                if sig not in self.log_sig_emit:
                    self.log_sig_emit[sig] = self.default_sig.copy()
                self.log_sig_emit[sig][i] = math.log((cnt + self.emit_smooth) / denom_sig)

    def _emit_vec(self, w):
        if w in self.log_emit:
            return self.log_emit[w]
        lw = w.lower()
        if lw in self.log_lower_emit:
            return self.log_lower_emit[lw]
        sig = word_signature(w)
        if sig in self.log_sig_emit:
            return self.log_sig_emit[sig]
        return self.log_oov

    def predict_seq(self, toks):
        n = len(toks)
        T = len(self.tags)
        dp = np.empty((n, T), dtype=np.float64)
        bp = np.empty((n, T), dtype=np.int32)
        dp[0] = self.log_start + self._emit_vec(toks[0])
        for i in range(1, n):
            scores = dp[i - 1][:, None] + self.log_trans
            best_prev = np.argmax(scores, axis=0)
            bp[i] = best_prev
            dp[i] = scores[best_prev, np.arange(T)] + self._emit_vec(toks[i])
        path = [0] * n
        path[-1] = int(np.argmax(dp[-1]))
        for i in range(n - 1, 0, -1):
            path[i - 1] = int(bp[i, path[i]])
        return [self.tags[idx] for idx in path]

def run_dataset(dataset):
    train_file, eval_file, eval_split, tag_key, is_ner = DATASETS[dataset]
    d_dir = os.path.join(BENCHMARK_ROOT, 'sequence_labeling', dataset)
    meta = json.load(open(os.path.join(d_dir, 'metadata.json'), 'r', encoding='utf-8'))
    tag_names = meta.get('label_schemas', {}).get(tag_key, {}).get('names', None)

    t0 = time.time()
    train_toks, train_tags = load_data(os.path.join(d_dir, train_file), tag_key, tag_names)
    eval_toks, eval_tags = load_data(os.path.join(d_dir, eval_file), tag_key, tag_names)

    model = HMMTagger(trans_smooth=0.1, emit_smooth=0.05)
    model.fit(train_toks, train_tags)
    preds = [model.predict_seq(toks) for toks in eval_toks]

    correct = sum(p == g for ps, gs in zip(preds, eval_tags) for p, g in zip(ps, gs))
    total = sum(len(gs) for gs in eval_tags)
    tok_acc = float(correct / max(1, total) * 100.0)

    metrics = {'token_accuracy': round(tok_acc, 5)}
    if is_ner:
        ef1 = float(seqeval_f1(eval_tags, preds) * 100.0)
        metrics = {'entity_f1': round(ef1, 5), 'token_accuracy': round(tok_acc, 5)}

    elapsed = time.time() - t0
    res = {
        'iteration': 1,
        'category': 'sequence_labeling',
        'dataset': dataset,
        'method': 'First-order HMM + Viterbi with lowercase & word-signature backoff',
        'eval_split': eval_split,
        'num_train': len(train_toks),
        'num_eval': len(eval_toks),
        'metrics': metrics,
        'elapsed_sec': round(elapsed, 2),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f'sequence_labeling__{dataset}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f'[iter1][sequence_labeling/{dataset}] {metrics} ({elapsed:.2f}s)')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
