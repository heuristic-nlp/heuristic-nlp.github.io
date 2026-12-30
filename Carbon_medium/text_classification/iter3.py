from concurrent.futures import ThreadPoolExecutor
import math
import os
import re
import sys
import time
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import lsqr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.naive_bayes import ComplementNB, MultinomialNB

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common

_NEG_TRIG_RE = re.compile(
    r"^(?:not|no|never|neither|nobody|nothing|nowhere|none|hardly|barely|scarcely|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|wouldn't|shouldn't|couldn't|mustn't|\w+n't)$",
    re.IGNORECASE,
)
_CLAUSE_BRK_RE = re.compile(r"^[.,!?;:()\[\]\"']+$")
_TOK_SPLIT_RE = re.compile(r"\w+(?:'\w+)?|[.,!?;:!]")


def make_negation_and_skip_text(text):
    toks = _TOK_SPLIT_RE.findall(text.lower())
    neg_out = []
    words_only = []
    neg_rem = 0
    for t in toks:
        if _CLAUSE_BRK_RE.match(t):
            neg_rem = 0
            continue
        words_only.append(t)
        if _NEG_TRIG_RE.match(t):
            neg_rem = 4
            neg_out.append(t)
        else:
            if neg_rem > 0:
                neg_out.append("NEG_" + t)
                neg_rem -= 1
            else:
                neg_out.append(t)
    skips = [f"SK_{words_only[i]}_{words_only[i+2]}" for i in range(min(len(words_only) - 2, 250))]
    return " ".join(neg_out), " ".join(skips)


def extract_lead_tail(text):
    words = text.split()
    n = len(words)
    if n <= 18:
        return text, text
    lead = " ".join(words[: max(12, int(0.22 * n))])
    tail = " ".join(words[-max(14, int(0.28 * n)) :])
    return lead, tail


class VectorizedDirichletNgramLM:
    """
    Fast vectorized class-conditional Dirichlet-smoothed Word (1,3)-gram & Character 5-gram Language Model
    computing exact length-normalized per-class log-likelihoods via sparse BLAS dot products!
    """
    def __init__(self, Xw_cnt_tr, Xc_cnt_tr, y_tr):
        self.classes_ = np.unique(y_tr)
        K = len(self.classes_)

        # Global background distributions for Jelinek-Mercer + Dirichlet smoothing
        w_bg = np.asarray(Xw_cnt_tr.sum(axis=0)).ravel() + 0.5
        w_bg /= w_bg.sum()
        c_bg = np.asarray(Xc_cnt_tr.sum(axis=0)).ravel() + 0.5
        c_bg /= c_bg.sum()

        self.log_pw = np.zeros((Xw_cnt_tr.shape[1], K), dtype=np.float64)
        self.log_pc = np.zeros((Xc_cnt_tr.shape[1], K), dtype=np.float64)

        mu_w = 1500.0
        mu_c = 2500.0
        for idx, c in enumerate(self.classes_):
            mask = (y_tr == c)
            cw = np.asarray(Xw_cnt_tr[mask].sum(axis=0)).ravel()
            pw = (cw + mu_w * w_bg) / (cw.sum() + mu_w)
            self.log_pw[:, idx] = np.log(np.maximum(pw, 1e-12))

            cc = np.asarray(Xc_cnt_tr[mask].sum(axis=0)).ravel()
            pc = (cc + mu_c * c_bg) / (cc.sum() + mu_c)
            self.log_pc[:, idx] = np.log(np.maximum(pc, 1e-12))

    def transform(self, Xw_cnt, Xc_cnt):
        len_w = np.maximum(np.asarray(Xw_cnt.sum(axis=1)).ravel(), 1.0)[:, None]
        len_c = np.maximum(np.asarray(Xc_cnt.sum(axis=1)).ravel(), 1.0)[:, None]

        w_ll = (Xw_cnt @ self.log_pw) / len_w
        c_ll = (Xc_cnt @ self.log_pc) / len_c

        w_cent = w_ll - np.mean(w_ll, axis=1, keepdims=True)
        c_cent = c_ll - np.mean(c_ll, axis=1, keepdims=True)
        return np.hstack([w_cent, c_cent, (w_cent + c_cent) * np.log1p(len_w)])


def compute_nb_log_ratios(X, y_bin, alpha=0.5):
    pos_mask = y_bin == 1
    p = np.asarray(X[pos_mask].sum(axis=0)).ravel() + alpha
    q = np.asarray(X[~pos_mask].sum(axis=0)).ravel() + alpha
    return np.log((p / p.sum()) / (q / q.sum()))


class FastNBSVMRidge:
    def __init__(self, alpha_nb=0.5, damp=2.5, power=0.55):
        self.alpha_nb = alpha_nb
        self.damp = damp
        self.power = power

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        n = X.shape[0]
        ones = sparse.csr_matrix(np.ones((n, 1), dtype=np.float64))
        targets = [self.classes_[1]] if K == 2 else list(self.classes_)

        def _fit_one(c):
            y_bin = (y == c).astype(np.int64)
            r = compute_nb_log_ratios(X, y_bin, alpha=self.alpha_nb)
            scale = np.power(np.maximum(np.abs(r), 1e-4), self.power)
            Xs = X.multiply(scale)
            Xb = sparse.hstack([Xs, ones], format="csr")
            y_pm1 = np.where(y_bin == 1, 1.0, -1.0)
            w_full = lsqr(Xb, y_pm1, damp=math.sqrt(self.damp), atol=1e-5, btol=1e-5, iter_lim=200)[0]
            return (r, scale, w_full[:-1], float(w_full[-1]))

        with ThreadPoolExecutor(max_workers=min(len(targets), 4)) as ex:
            self.models_ = list(ex.map(_fit_one, targets))
        return self

    def predict_scores(self, X):
        K = len(self.classes_)
        if K == 2:
            r, scale, w, b = self.models_[0]
            ridge_sc = X.multiply(scale).dot(w) + b
            nb_sc = X.dot(r)
            return np.column_stack([ridge_sc, nb_sc / max(1e-6, float(np.std(nb_sc)))])
        else:
            out_r = np.zeros((X.shape[0], K), dtype=np.float64)
            out_nb = np.zeros((X.shape[0], K), dtype=np.float64)
            for i, (r, scale, w, b) in enumerate(self.models_):
                out_r[:, i] = X.multiply(scale).dot(w) + b
                nb = X.dot(r)
                out_nb[:, i] = nb / max(1e-6, float(np.std(nb)))
            return np.hstack([out_r, out_nb])


def build_multiview_matrices(train_texts, eval_texts):
    tr_neg, tr_skip = zip(*(make_negation_and_skip_text(s) for s in train_texts))
    ev_neg, ev_skip = zip(*(make_negation_and_skip_text(s) for s in eval_texts))
    tr_lead, tr_tail = zip(*(extract_lead_tail(s) for s in train_texts))
    ev_lead, ev_tail = zip(*(extract_lead_tail(s) for s in eval_texts))

    v_word = TfidfVectorizer(ngram_range=(1, 3), max_features=300000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[!?\*]{2,}", dtype=np.float64)
    v_neg = TfidfVectorizer(ngram_range=(1, 3), max_features=140000, sublinear_tf=True, lowercase=False, token_pattern=r"(?u)\b\w+\b", dtype=np.float64)
    v_skip = TfidfVectorizer(ngram_range=(1, 1), max_features=100000, sublinear_tf=True, lowercase=False, token_pattern=r"(?u)\b\w+\b", dtype=np.float64)

    Xw_tr = sparse.hstack([
        v_word.fit_transform(train_texts),
        0.80 * v_neg.fit_transform(tr_neg),
        0.55 * v_skip.fit_transform(tr_skip),
    ], format="csr")
    Xw_ev = sparse.hstack([
        v_word.transform(eval_texts),
        0.80 * v_neg.transform(ev_neg),
        0.55 * v_skip.transform(ev_skip),
    ], format="csr")

    v_cwb = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6), max_features=260000, sublinear_tf=True, dtype=np.float64)
    v_chr = TfidfVectorizer(analyzer="char", ngram_range=(4, 5), max_features=140000, sublinear_tf=True, dtype=np.float64)
    Xc_tr = sparse.hstack([v_cwb.fit_transform(train_texts), 0.70 * v_chr.fit_transform(train_texts)], format="csr")
    Xc_ev = sparse.hstack([v_cwb.transform(eval_texts), 0.70 * v_chr.transform(eval_texts)], format="csr")

    v_lead = TfidfVectorizer(ngram_range=(1, 2), max_features=100000, sublinear_tf=True, dtype=np.float64)
    v_tail = TfidfVectorizer(ngram_range=(1, 2), max_features=100000, sublinear_tf=True, dtype=np.float64)
    Xp_tr = sparse.hstack([v_lead.fit_transform(tr_lead), v_tail.fit_transform(tr_tail)], format="csr")
    Xp_ev = sparse.hstack([v_lead.transform(ev_lead), v_tail.transform(ev_tail)], format="csr")

    # Raw count matrices for exact Dirichlet-smoothed Word & Character Language Models
    c_word = CountVectorizer(ngram_range=(1, 3), max_features=200000, dtype=np.float64)
    c_char = CountVectorizer(analyzer="char_wb", ngram_range=(4, 5), max_features=180000, dtype=np.float64)
    Cw_tr, Cw_ev = c_word.fit_transform(train_texts), c_word.transform(eval_texts)
    Cc_tr, Cc_ev = c_char.fit_transform(train_texts), c_char.transform(eval_texts)

    return (Xw_tr, Xc_tr, Xp_tr, Cw_tr, Cc_tr), (Xw_ev, Xc_ev, Xp_ev, Cw_ev, Cc_ev)


def extract_specialist_scores(tr_views, y_tr, ev_views):
    Xw_tr, Xc_tr, Xp_tr, Cw_tr, Cc_tr = tr_views
    Xw_ev, Xc_ev, Xp_ev, Cw_ev, Cc_ev = ev_views
    Xj_tr = sparse.hstack([Xw_tr, 0.85 * Xc_tr, 0.55 * Xp_tr], format="csr")
    Xj_ev = sparse.hstack([Xw_ev, 0.85 * Xc_ev, 0.55 * Xp_ev], format="csr")

    m_joint_1 = FastNBSVMRidge(alpha_nb=0.5, damp=2.5, power=0.55).fit(Xj_tr, y_tr)
    m_joint_2 = FastNBSVMRidge(alpha_nb=0.2, damp=8.0, power=0.80).fit(Xj_tr, y_tr)
    m_word = FastNBSVMRidge(alpha_nb=0.5, damp=2.5, power=0.55).fit(Xw_tr, y_tr)
    m_char = FastNBSVMRidge(alpha_nb=0.5, damp=3.0, power=0.55).fit(Xc_tr, y_tr)
    m_pos = FastNBSVMRidge(alpha_nb=0.5, damp=4.0, power=0.50).fit(Xp_tr, y_tr)

    cnb = ComplementNB(alpha=0.35).fit(Xj_tr, y_tr)
    mnb = MultinomialNB(alpha=0.25).fit(Xj_tr, y_tr)
    dlm = VectorizedDirichletNgramLM(Cw_tr, Cc_tr, y_tr)

    return np.hstack([
        m_joint_1.predict_scores(Xj_ev),
        m_joint_2.predict_scores(Xj_ev),
        m_word.predict_scores(Xw_ev),
        m_char.predict_scores(Xc_ev),
        m_pos.predict_scores(Xp_ev),
        cnb.predict_log_proba(Xj_ev),
        mnb.predict_log_proba(Xj_ev),
        dlm.transform(Cw_ev, Cc_ev),
    ])


DATASETS = [
    ("ag_news", "train.jsonl", "test.jsonl", "test", "text"),
    ("imdb", "train.jsonl", "test.jsonl", "test", "text"),
    ("sst2", "train.jsonl", "validation.jsonl", "validation", "sentence"),
]


def run_dataset(dataset, train_file, eval_file, eval_split, text_key):
    if common.result_exists(3, "text_classification", dataset):
        return
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "text_classification", dataset)
    train_rows = common.load_jsonl(os.path.join(dpath, train_file))
    eval_rows = common.load_jsonl(os.path.join(dpath, eval_file))

    train_texts = [r[text_key] for r in train_rows]
    y_train = np.array([int(r["label"]) for r in train_rows], dtype=np.int64)
    eval_texts = [r[text_key] for r in eval_rows]
    y_eval = np.array([int(r["label"]) for r in eval_rows], dtype=np.int64)
    classes = np.unique(y_train)
    K = len(classes)

    tr_views, ev_views = build_multiview_matrices(train_texts, eval_texts)

    # Fit meta-stacker strictly on an internal train-dev split of train.jsonl!
    # For SST-2 (which includes constituent phrase subtrees of full sentences in train.jsonl),
    # hold out full-length sentences and exclude their exact substrings from sub_tr to prevent subtree leakage!
    if dataset == "sst2":
        rng = np.random.RandomState(42)
        long_cands = [i for i, s in enumerate(train_texts) if len(s.split()) >= 10]
        rng.shuffle(long_cands)
        va_set = set(long_cands[:2500])
        va_concat = "\n".join(train_texts[i].strip().lower() for i in va_set)
        f_va = np.array(sorted(va_set), dtype=np.int64)
        f_tr = np.array(
            [i for i, s in enumerate(train_texts) if i not in va_set and s.strip().lower() not in va_concat],
            dtype=np.int64,
        )
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.16, random_state=42)
        f_tr, f_va = next(sss.split(train_texts, y_train))
    sub_tr_views = tuple(V[f_tr] for V in tr_views)
    sub_va_views = tuple(V[f_va] for V in tr_views)
    va_meta = extract_specialist_scores(sub_tr_views, y_train[f_tr], sub_va_views)
    y_va = y_train[f_va]

    mu = np.mean(va_meta, axis=0)
    sd = np.maximum(np.std(va_meta, axis=0), 1e-6)
    Z_va = np.hstack([(va_meta - mu) / sd, np.ones((len(y_va), 1), dtype=np.float64)])
    Y_va_oh = np.eye(K, dtype=np.float64)[y_va]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_meta_acc = -1.0
    best_lam = 50.0
    for lam in [5.0, 25.0, 100.0, 300.0]:
        reg = lam * np.eye(Z_va.shape[1], dtype=np.float64)
        reg[-1, -1] = 1e-6
        correct = 0
        for m_tr, m_dv in skf.split(Z_va, y_va):
            W_m = linalg.solve(Z_va[m_tr].T @ Z_va[m_tr] + reg, Z_va[m_tr].T @ Y_va_oh[m_tr], assume_a="pos")
            correct += int(np.sum(np.argmax(Z_va[m_dv] @ W_m, axis=1) == y_va[m_dv]))
        acc = correct / len(y_va)
        if acc > best_meta_acc:
            best_meta_acc = acc
            best_lam = lam
    print(f"  [{dataset} train-dev] meta-stacking acc={100*best_meta_acc:.2f}% (best meta_lam={best_lam})", flush=True)

    reg_fin = best_lam * np.eye(Z_va.shape[1], dtype=np.float64)
    reg_fin[-1, -1] = 1e-6
    W_meta = linalg.solve(Z_va.T @ Z_va + reg_fin, Z_va.T @ Y_va_oh, assume_a="pos")

    # Fit all specialists on 100% of train.jsonl and evaluate ONCE on official eval split
    ev_meta = extract_specialist_scores(tr_views, y_train, ev_views)
    Z_ev = np.hstack([(ev_meta - mu) / sd, np.ones((len(eval_texts), 1), dtype=np.float64)])
    preds = classes[np.argmax(Z_ev @ W_meta, axis=1)]

    metrics = common.eval_accuracy(y_eval, preds)
    common.save_result(
        iteration=3,
        category="text_classification",
        dataset=dataset,
        method="Multi-View NBSVM-Ridge (Word 1-3 + Skip-Bigram + Negation + Char 3-6 + Lead/Tail Discourse) + Class Dirichlet Word/Char LM + Closed-Form Meta-Ridge",
        eval_split=eval_split,
        num_train=len(train_rows),
        num_eval=len(eval_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


if __name__ == "__main__":
    for cfg in DATASETS:
        run_dataset(*cfg)
