import os
import re
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common

_NEG_TRIG_RE = re.compile(
    r"^(?:not|no|never|neither|nobody|nothing|nowhere|none|hardly|barely|scarcely|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|wouldn't|shouldn't|couldn't|mustn't|\w+n't)$",
    re.IGNORECASE,
)
_CLAUSE_BRK_RE = re.compile(r"^[.,!?;:()\[\]\"']+$")
_TOK_SPLIT_RE = re.compile(r"\w+(?:'\w+)?|[.,!?;:!]")


def make_negation_tagged_text(text):
    toks = _TOK_SPLIT_RE.findall(text.lower())
    out = []
    neg_rem = 0
    for t in toks:
        if _CLAUSE_BRK_RE.match(t):
            neg_rem = 0
            continue
        if _NEG_TRIG_RE.match(t):
            neg_rem = 3
            out.append(t)
        else:
            if neg_rem > 0:
                out.append("NEG_" + t)
                neg_rem -= 1
            else:
                out.append(t)
    return " ".join(out)


def build_features(train_texts, eval_texts):
    w_vec = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=300000,
        sublinear_tf=True,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b|[!?\*]{2,}",
        dtype=np.float64,
    )
    c_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=250000,
        sublinear_tf=True,
        lowercase=True,
        dtype=np.float64,
    )
    n_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=120000,
        sublinear_tf=True,
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float64,
    )

    tr_neg = [make_negation_tagged_text(s) for s in train_texts]
    ev_neg = [make_negation_tagged_text(s) for s in eval_texts]

    Xw_tr = w_vec.fit_transform(train_texts)
    Xw_ev = w_vec.transform(eval_texts)

    Xc_tr = c_vec.fit_transform(train_texts)
    Xc_ev = c_vec.transform(eval_texts)

    Xn_tr = n_vec.fit_transform(tr_neg)
    Xn_ev = n_vec.transform(ev_neg)

    X_tr = sparse.hstack([Xw_tr, 0.85 * Xc_tr, 0.75 * Xn_tr], format="csr")
    X_ev = sparse.hstack([Xw_ev, 0.85 * Xc_ev, 0.75 * Xn_ev], format="csr")
    return X_tr, X_ev


def compute_nb_log_ratios(X, y_bin, alpha=0.5):
    pos_mask = y_bin == 1
    neg_mask = ~pos_mask
    p = np.asarray(X[pos_mask].sum(axis=0)).ravel() + alpha
    q = np.asarray(X[neg_mask].sum(axis=0)).ravel() + alpha
    r = np.log((p / p.sum()) / (q / q.sum()))
    return r


def solve_closed_form_ridge_lsqr(X, y_pm1, damp):
    # Append bias column of 1s (unpenalized / lightly penalized via damp)
    n = X.shape[0]
    ones = sparse.csr_matrix(np.ones((n, 1), dtype=np.float64))
    Xb = sparse.hstack([X, ones], format="csr")
    sol = lsqr(Xb, y_pm1, damp=math.sqrt_damp(damp), atol=1e-7, btol=1e-7, iter_lim=400)
    w_full = sol[0]
    return w_full[:-1], float(w_full[-1])


def math_sqrt(x):
    return float(np.sqrt(x))


class NBSVMRidgeClassifier:
    def __init__(self, alpha_nb=0.5, damp=2.0, beta=0.75):
        self.alpha_nb = alpha_nb
        self.damp = damp
        self.beta = beta

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        n = X.shape[0]
        ones = sparse.csr_matrix(np.ones((n, 1), dtype=np.float64))

        if K == 2:
            y_bin = (y == self.classes_[1]).astype(np.int64)
            r = compute_nb_log_ratios(X, y_bin, alpha=self.alpha_nb)
            abs_r = np.abs(r)
            # Weight columns by |r|^(0.5) so informative NB features receive less L2 shrinkage
            scale = np.sqrt(np.maximum(abs_r, 1e-4))
            Xs = X.multiply(scale)
            Xb = sparse.hstack([Xs, ones], format="csr")
            y_pm1 = np.where(y_bin == 1, 1.0, -1.0)
            w_full = lsqr(Xb, y_pm1, damp=math_sqrt(self.damp), atol=1e-7, btol=1e-7, iter_lim=400)[0]
            self.models_ = [(r, scale, w_full[:-1], float(w_full[-1]))]
        else:
            self.models_ = []
            for c in self.classes_:
                y_bin = (y == c).astype(np.int64)
                r = compute_nb_log_ratios(X, y_bin, alpha=self.alpha_nb)
                abs_r = np.abs(r)
                scale = np.sqrt(np.maximum(abs_r, 1e-4))
                Xs = X.multiply(scale)
                Xb = sparse.hstack([Xs, ones], format="csr")
                y_pm1 = np.where(y_bin == 1, 1.0, -1.0)
                w_full = lsqr(Xb, y_pm1, damp=math_sqrt(self.damp), atol=1e-7, btol=1e-7, iter_lim=400)[0]
                self.models_.append((r, scale, w_full[:-1], float(w_full[-1])))
        return self

    def decision_scores(self, X):
        if len(self.classes_) == 2:
            r, scale, w, b = self.models_[0]
            ridge_sc = X.multiply(scale).dot(w) + b
            nb_sc = X.dot(r)
            # Normalize nb_sc std to match ridge_sc scale cleanly
            nb_norm = nb_sc / max(1e-6, float(np.std(nb_sc)))
            return self.beta * ridge_sc + (1.0 - self.beta) * nb_norm
        else:
            scores = np.zeros((X.shape[0], len(self.classes_)), dtype=np.float64)
            for idx, (r, scale, w, b) in enumerate(self.models_):
                ridge_sc = X.multiply(scale).dot(w) + b
                nb_sc = X.dot(r)
                nb_norm = nb_sc / max(1e-6, float(np.std(nb_sc)))
                scores[:, idx] = self.beta * ridge_sc + (1.0 - self.beta) * nb_norm
            return scores

    def predict(self, X):
        sc = self.decision_scores(X)
        if len(self.classes_) == 2:
            return np.where(sc >= 0.0, self.classes_[1], self.classes_[0])
        return self.classes_[np.argmax(sc, axis=1)]


DATASETS = [
    ("ag_news", "train.jsonl", "test.jsonl", "test", "text"),
    ("imdb", "train.jsonl", "test.jsonl", "test", "text"),
    ("sst2", "train.jsonl", "validation.jsonl", "validation", "sentence"),
]


def run_dataset(dataset, train_file, eval_file, eval_split, text_key):
    if common.result_exists(2, "text_classification", dataset):
        return
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "text_classification", dataset)
    train_rows = common.load_jsonl(os.path.join(dpath, train_file))
    eval_rows = common.load_jsonl(os.path.join(dpath, eval_file))

    train_texts = [r[text_key] for r in train_rows]
    y_train = np.array([int(r["label"]) for r in train_rows], dtype=np.int64)
    eval_texts = [r[text_key] for r in eval_rows]
    y_eval = np.array([int(r["label"]) for r in eval_rows], dtype=np.int64)

    # 1. Tune (damp, beta) strictly on internal 90/10 split of train.jsonl
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
    tr_idx, dv_idx = next(sss.split(train_texts, y_train))
    sub_tr_texts = [train_texts[i] for i in tr_idx]
    sub_dv_texts = [train_texts[i] for i in dv_idx]
    y_sub_tr = y_train[tr_idx]
    y_sub_dv = y_train[dv_idx]

    X_sub_tr, X_sub_dv = build_features(sub_tr_texts, sub_dv_texts)
    best_acc = -1.0
    best_cfg = (2.0, 0.80)
    for damp in [0.8, 2.0, 5.0, 12.0]:
        clf_base = NBSVMRidgeClassifier(alpha_nb=0.5, damp=damp, beta=1.0).fit(X_sub_tr, y_sub_tr)
        for beta in [0.65, 0.80, 0.90, 1.0]:
            clf_base.beta = beta
            acc = float(np.mean(clf_base.predict(X_sub_dv) == y_sub_dv))
            if acc > best_acc:
                best_acc = acc
                best_cfg = (damp, beta)
    print(f"  [{dataset} train-dev] best damp={best_cfg[0]}, beta={best_cfg[1]} (dev acc={100*best_acc:.2f}%)")

    # 2. Refit on 100% of train.jsonl and evaluate once on official eval split
    X_tr, X_ev = build_features(train_texts, eval_texts)
    final_clf = NBSVMRidgeClassifier(alpha_nb=0.5, damp=best_cfg[0], beta=best_cfg[1]).fit(X_tr, y_train)
    preds = final_clf.predict(X_ev)

    metrics = common.eval_accuracy(y_eval, preds)
    common.save_result(
        iteration=2,
        category="text_classification",
        dataset=dataset,
        method="NBSVM-Ridge: NB Log-Count-Ratio Weighted Word (1,3) + Char-WB (3,5) + Negation-Scope TF-IDF + Closed-Form Ridge",
        eval_split=eval_split,
        num_train=len(train_rows),
        num_eval=len(eval_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


if __name__ == "__main__":
    for cfg in DATASETS:
        run_dataset(*cfg)
