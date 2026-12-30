import argparse
import json
import os
import time
from collections import Counter, defaultdict
import numpy as np
from scipy.sparse import lil_matrix, hstack, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import KFold
from seqeval.metrics import f1_score as seqeval_f1

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter3'

DATASETS = {
    'conll2003': ('train.jsonl', 'test.jsonl', 'test', 'ner_tags', True),
    'ud_ewt_pos': ('train.jsonl', 'test.jsonl', 'test', 'upos', False),
    'wnut17': ('train.jsonl', 'test.jsonl', 'test', 'ner_tags', True),
}

def word_shape(w):
    out = []
    for c in w[:12]:
        if c.isupper():
            out.append('X')
        elif c.islower():
            out.append('x')
        elif c.isdigit():
            out.append('d')
        else:
            out.append(c)
    return ''.join(out)

def word_shape_short(w):
    s = word_shape(w)
    if not s:
        return ''
    res = [s[0]]
    for ch in s[1:]:
        if ch != res[-1]:
            res.append(ch)
    return ''.join(res)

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

def build_svd_word_vecs(seqs_tokens, n_comp=40):
    # Pure linear-algebra distributional word vectors from train co-occurrence
    wc = Counter(w.lower() for s in seqs_tokens for w in s)
    vocab = [w for w, c in wc.items() if c >= 2][:25000]
    w2id = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    if V < 50:
        return {}, np.zeros(n_comp, dtype=np.float32)
    ctx_wc = [w for w, _ in wc.most_common(4000)]
    c2id = {w: i for i, w in enumerate(ctx_wc)}
    C = len(ctx_wc)
    mat = lil_matrix((V, 2 * C), dtype=np.float32)
    for s in seqs_tokens:
        lows = [w.lower() for w in s]
        for i, lw in enumerate(lows):
            wi = w2id.get(lw)
            if wi is None:
                continue
            if i > 0 and lows[i - 1] in c2id:
                mat[wi, c2id[lows[i - 1]]] += 1.0
            if i + 1 < len(lows) and lows[i + 1] in c2id:
                mat[wi, C + c2id[lows[i + 1]]] += 1.0
    mat_csr = mat.tocsr()
    mat_csr.data = np.log1p(mat_csr.data)
    svd = TruncatedSVD(n_components=min(n_comp, V - 1, 2 * C - 1), random_state=42)
    vecs = svd.fit_transform(mat_csr)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    vecs = (vecs / norms).astype(np.float32)
    return {w: vecs[i] for w, i in w2id.items()}, np.zeros(vecs.shape[1], dtype=np.float32)

def build_lexicon(seqs_tokens, seqs_tags):
    uni_tags = defaultdict(Counter)
    bi_tags = defaultdict(Counter)
    for toks, tags in zip(seqs_tokens, seqs_tags):
        lows = [w.lower() for w in toks]
        for i, (lw, t) in enumerate(zip(lows, tags)):
            uni_tags[lw][t] += 1
            if i + 1 < len(lows):
                bi_tags[(lw, lows[i + 1])][(t, tags[i + 1])] += 1
    uni_lex = {}
    for lw, cnts in uni_tags.items():
        tot = sum(cnts.values())
        top_t, top_c = cnts.most_common(1)[0]
        if tot >= 3 and top_c / tot >= 0.6 and top_t != 'O':
            uni_lex[lw] = top_t
    bi_lex = {}
    for bg, cnts in bi_tags.items():
        tot = sum(cnts.values())
        (t1, t2), top_c = cnts.most_common(1)[0]
        if tot >= 3 and top_c / tot >= 0.6 and (t1 != 'O' or t2 != 'O'):
            bi_lex[bg] = (t1, t2)
    return uni_lex, bi_lex

def extract_sent_features(toks, uni_lex, bi_lex):
    n = len(toks)
    lows = [w.lower() for w in toks]
    shapes = [word_shape(w) for w in toks]
    sshapes = [word_shape_short(w) for w in toks]
    cap_sent_ratio = sum(1 for w in toks if w and w[0].isupper()) / max(1, n)
    all_cap_sent = 1.0 if cap_sent_ratio > 0.7 and n >= 3 else 0.0
    feats = []
    for i in range(n):
        w = toks[i]
        lw = lows[i]
        d = {
            'bias': 1.0,
            'w0': w,
            'lw0': lw,
            'sh0': shapes[i],
            'ssh0': sshapes[i],
            'pos_first': 1.0 if i == 0 else 0.0,
            'pos_last': 1.0 if i == n - 1 else 0.0,
            'all_cap_sent': all_cap_sent,
            'initcap0': 1.0 if (w and w[0].isupper()) else 0.0,
            'allcap0': 1.0 if (w.isupper() and any(c.isalpha() for c in w)) else 0.0,
            'hasdig0': 1.0 if any(c.isdigit() for c in w) else 0.0,
            'isdigit0': 1.0 if w.isdigit() else 0.0,
            'hyph0': 1.0 if '-' in w else 0.0,
            'mention0': 1.0 if (w.startswith('@') and len(w) > 1) else 0.0,
            'url0': 1.0 if (lw.startswith('http') or lw.startswith('www.')) else 0.0,
            'hash0': 1.0 if (w.startswith('#') and len(w) > 1) else 0.0,
        }
        for k in range(1, min(6, len(lw) + 1)):
            d[f'pre{k}'] = lw[:k]
            d[f'suf{k}'] = lw[-k:]
        if i > 0:
            w_m1, lw_m1 = toks[i - 1], lows[i - 1]
            d['lw-1'] = lw_m1
            d['w-1'] = w_m1
            d['ssh-1'] = sshapes[i - 1]
            d['initcap-1'] = 1.0 if (w_m1 and w_m1[0].isupper()) else 0.0
            d['bg-1_0'] = lw_m1 + '_' + lw
            d['wbg-1_0'] = w_m1 + '_' + w
            if len(lw_m1) >= 3:
                d['suf3-1'] = lw_m1[-3:]
        else:
            d['BOS'] = 1.0
        if i > 1:
            d['lw-2'] = lows[i - 2]
            d['ssh-2'] = sshapes[i - 2]
            d['tg-2_-1_0'] = lows[i - 2] + '_' + lows[i - 1] + '_' + lw
        if i + 1 < n:
            w_p1, lw_p1 = toks[i + 1], lows[i + 1]
            d['lw+1'] = lw_p1
            d['w+1'] = w_p1
            d['ssh+1'] = sshapes[i + 1]
            d['initcap+1'] = 1.0 if (w_p1 and w_p1[0].isupper()) else 0.0
            d['bg0_+1'] = lw + '_' + lw_p1
            d['wbg0_+1'] = w + '_' + w_p1
            if len(lw_p1) >= 3:
                d['suf3+1'] = lw_p1[-3:]
        else:
            d['EOS'] = 1.0
        if i + 2 < n:
            d['lw+2'] = lows[i + 2]
            d['ssh+2'] = sshapes[i + 2]
        if 0 < i < n - 1:
            d['bg-1_+1'] = lows[i - 1] + '_' + lows[i + 1]

        if lw in uni_lex:
            d['lex0=' + uni_lex[lw]] = 1.0
        if i > 0 and (lows[i - 1], lw) in bi_lex:
            d['bilexR=' + bi_lex[(lows[i - 1], lw)][1]] = 1.0
        if i + 1 < n and (lw, lows[i + 1]) in bi_lex:
            d['bilexL=' + bi_lex[(lw, lows[i + 1])][0]] = 1.0
        feats.append(d)
    return feats

def compute_transitions(seqs_tags, tags_list, is_ner):
    T = len(tags_list)
    tag_to_id = {t: i for i, t in enumerate(tags_list)}
    start_c = np.full(T, 0.1, dtype=np.float64)
    trans_c = np.full((T, T), 0.1, dtype=np.float64)
    for tags in seqs_tags:
        start_c[tag_to_id[tags[0]]] += 1.0
        for i in range(1, len(tags)):
            trans_c[tag_to_id[tags[i - 1]], tag_to_id[tags[i]]] += 1.0
    log_start = np.log(start_c / start_c.sum())
    log_trans = np.log(trans_c / trans_c.sum(axis=1, keepdims=True))
    if is_ner:
        for i, t1 in enumerate(tags_list):
            if t1.startswith('I-'):
                log_start[i] = -1e9
            for j, t2 in enumerate(tags_list):
                if t2.startswith('I-'):
                    ent2 = t2[2:]
                    if t1 == 'O' or (t1[2:] != ent2):
                        log_trans[i, j] = -1e9
    return log_start, log_trans

def viterbi_decode(emit_scores, log_start, log_trans, trans_w, tags_list):
    n, T = emit_scores.shape
    dp = np.empty((n, T), dtype=np.float64)
    bp = np.empty((n, T), dtype=np.int32)
    dp[0] = emit_scores[0] + trans_w * log_start
    scaled_trans = trans_w * log_trans
    for i in range(1, n):
        scores = dp[i - 1][:, None] + scaled_trans
        best_prev = np.argmax(scores, axis=0)
        bp[i] = best_prev
        dp[i] = scores[best_prev, np.arange(T)] + emit_scores[i]
    path = [0] * n
    path[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 1, 0, -1):
        path[i - 1] = int(bp[i, path[i]])
    return [tags_list[idx] for idx in path]

def build_matrix(seqs_tokens, seqs_tags, svd_map, svd_zero, hasher, uni_lex=None, bi_lex=None, is_train=False):
    if is_train:
        all_dicts = [None] * len(seqs_tokens)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        idx_arr = np.arange(len(seqs_tokens))
        for tr_i, va_i in kf.split(idx_arr):
            u_lex, b_lex = build_lexicon([seqs_tokens[k] for k in tr_i], [seqs_tags[k] for k in tr_i])
            for k in va_i:
                all_dicts[k] = extract_sent_features(seqs_tokens[k], u_lex, b_lex)
        flat_dicts = [d for s in all_dicts for d in s]
    else:
        flat_dicts = []
        for toks in seqs_tokens:
            flat_dicts.extend(extract_sent_features(toks, uni_lex, bi_lex))
    X_sparse = hasher.transform(flat_dicts)
    svd_rows = [svd_map.get(w.lower(), svd_zero) for toks in seqs_tokens for w in toks]
    X_svd = csr_matrix(np.vstack(svd_rows) * 0.5)
    return hstack([X_sparse, X_svd]).tocsr()

def run_dataset(dataset):
    train_file, eval_file, eval_split, tag_key, is_ner = DATASETS[dataset]
    d_dir = os.path.join(BENCHMARK_ROOT, 'sequence_labeling', dataset)
    meta = json.load(open(os.path.join(d_dir, 'metadata.json'), 'r', encoding='utf-8'))
    tag_names = meta.get('label_schemas', {}).get(tag_key, {}).get('names', None)

    t0 = time.time()
    train_toks, train_tags = load_data(os.path.join(d_dir, train_file), tag_key, tag_names)
    eval_toks, eval_tags = load_data(os.path.join(d_dir, eval_file), tag_key, tag_names)

    svd_map, svd_zero = build_svd_word_vecs(train_toks, n_comp=40)
    uni_lex, bi_lex = build_lexicon(train_toks, train_tags)
    hasher = FeatureHasher(n_features=2**18, input_type='dict')

    X_tr = build_matrix(train_toks, train_tags, svd_map, svd_zero, hasher, is_train=True)
    X_ev = build_matrix(eval_toks, None, svd_map, svd_zero, hasher, uni_lex=uni_lex, bi_lex=bi_lex, is_train=False)

    y_tr_flat = np.array([t for s in train_tags for t in s])
    tags_list = sorted(set(y_tr_flat))
    tag_to_id = {t: i for i, t in enumerate(tags_list)}
    y_tr_ids = np.array([tag_to_id[t] for t in y_tr_flat], dtype=np.int32)

    rng = np.random.RandomState(42)
    perm = rng.permutation(len(train_toks))
    n_dev = max(1, int(0.1 * len(train_toks)))
    dev_s_idx = set(perm[:n_dev].tolist())

    tr_tok_mask = []
    dev_local_slices = []
    cur = 0
    for s_i, toks in enumerate(train_toks):
        L = len(toks)
        if s_i in dev_s_idx:
            tr_tok_mask.extend([False] * L)
            dev_local_slices.append((cur, cur + L, train_tags[s_i]))
            cur += L
        else:
            tr_tok_mask.extend([True] * L)
    tr_tok_mask = np.array(tr_tok_mask, dtype=bool)
    dev_tok_mask = ~tr_tok_mask

    tr_sub_tags = [train_tags[i] for i in range(len(train_toks)) if i not in dev_s_idx]
    log_start_sub, log_trans_sub = compute_transitions(tr_sub_tags, tags_list, is_ner)

    X_tr_sub, y_tr_sub = X_tr[tr_tok_mask], y_tr_ids[tr_tok_mask]
    X_dev_sub = X_tr[dev_tok_mask]

    best_score = -1.0
    best_cfg = (0.5, 1.0, 0.2)
    for c_svc, alpha_r in [(0.05, 4.0), (0.15, 2.0), (0.5, 1.0), (1.0, 0.5)]:
        svc = LinearSVC(C=c_svc, dual=True, max_iter=1500, random_state=42).fit(X_tr_sub, y_tr_sub)
        ridge = RidgeClassifier(alpha=alpha_r, solver='lsqr', tol=1e-2, max_iter=60).fit(X_tr_sub, y_tr_sub)
        s_svc = svc.decision_function(X_dev_sub)
        s_rid = ridge.decision_function(X_dev_sub)
        if s_svc.ndim == 1:
            s_svc = np.column_stack([-s_svc, s_svc])
            s_rid = np.column_stack([-s_rid, s_rid])
        scores_dev = 0.7 * s_svc + 0.3 * s_rid
        for tw in [0.0, 0.15, 0.35]:
            preds_dev = [viterbi_decode(scores_dev[a:b], log_start_sub, log_trans_sub, tw, tags_list) for a, b, _ in dev_local_slices]
            golds_dev = [gs for _, _, gs in dev_local_slices]
            if is_ner:
                sc = seqeval_f1(golds_dev, preds_dev)
            else:
                sc = sum(p == g for ps, gs in zip(preds_dev, golds_dev) for p, g in zip(ps, gs)) / sum(len(gs) for gs in golds_dev)
            if sc > best_score:
                best_score = sc
                best_cfg = (c_svc, alpha_r, tw)

    c_opt, a_opt, tw_opt = best_cfg
    log_start_full, log_trans_full = compute_transitions(train_tags, tags_list, is_ner)
    svc_full = LinearSVC(C=c_opt, dual=True, max_iter=1500, random_state=42).fit(X_tr, y_tr_ids)
    ridge_full = RidgeClassifier(alpha=a_opt, solver='lsqr', tol=1e-2, max_iter=80).fit(X_tr, y_tr_ids)
    s_svc_ev = svc_full.decision_function(X_ev)
    s_rid_ev = ridge_full.decision_function(X_ev)
    if s_svc_ev.ndim == 1:
        s_svc_ev = np.column_stack([-s_svc_ev, s_svc_ev])
        s_rid_ev = np.column_stack([-s_rid_ev, s_rid_ev])
    scores_ev = 0.7 * s_svc_ev + 0.3 * s_rid_ev

    preds = []
    cur = 0
    for toks in eval_toks:
        L = len(toks)
        preds.append(viterbi_decode(scores_ev[cur:cur + L], log_start_full, log_trans_full, tw_opt, tags_list))
        cur += L

    correct = sum(p == g for ps, gs in zip(preds, eval_tags) for p, g in zip(ps, gs))
    total = sum(len(gs) for gs in eval_tags)
    tok_acc = float(correct / max(1, total) * 100.0)
    metrics = {'token_accuracy': round(tok_acc, 5)}
    if is_ner:
        ef1 = float(seqeval_f1(eval_tags, preds) * 100.0)
        metrics = {'entity_f1': round(ef1, 5), 'token_accuracy': round(tok_acc, 5)}

    elapsed = time.time() - t0
    res = {
        'iteration': 3,
        'category': 'sequence_labeling',
        'dataset': dataset,
        'method': f'Co-occurrence SVD(40) + Context-window + OOF-lexicon + LinearSVC/Ridge ensemble + BIO-Viterbi (C={c_opt}, tw={tw_opt})',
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
    print(f'[iter3][sequence_labeling/{dataset}] {metrics} (dev={best_score*100:.2f}, cfg={best_cfg}, {elapsed:.2f}s)', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
