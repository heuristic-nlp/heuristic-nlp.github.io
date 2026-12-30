import re
import sys
import time
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import ComplementNB
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from common import BENCHMARK_ROOT, load_jsonl, save_result

HTML_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
NEG_RE = re.compile(r"\b(?:not|no|never|nothing|neither|nowhere|cannot|can't|don't|doesn't|didn't|won't|isn't|aren't|wasn't|weren't|shouldn't|couldn't|wouldn't|n't)\b", re.IGNORECASE)
PUNCT_BREAK = {".", "!", "?", ";", ":", ","}

DATASETS = [
    ("ag_news", "test", "text"),
    ("imdb", "test", "text"),
    ("sst2", "validation", "sentence"),
]


def mark_negation(text):
    toks = text.split()
    out = []
    neg = 0
    for t in toks:
        if any(p in t for p in PUNCT_BREAK):
            out.append(t)
            neg = 0
            continue
        if NEG_RE.search(t):
            out.append(t)
            neg = 3
            continue
        if neg > 0:
            out.append("NEG_" + t)
            neg -= 1
        else:
            out.append(t)
    return " ".join(out)


def preprocess(s, ds_name):
    if ds_name == "imdb":
        s = HTML_RE.sub(" ", s)
        s = mark_negation(s)
    elif ds_name == "sst2":
        s = mark_negation(s)
    return s


def nb_log_ratio(X, y_bin, alpha=1.0):
    pos = np.asarray(X[y_bin == 1].sum(axis=0)).ravel().astype(np.float64) + alpha
    neg = np.asarray(X[y_bin == 0].sum(axis=0)).ravel().astype(np.float64) + alpha
    p = pos / pos.sum()
    q = neg / neg.sum()
    return np.log(p / q).astype(np.float32)


def fit_predict_nbsvm_ridge(X_tr, y_tr, X_ev, classes, alpha=2.0, nb_alpha=1.0):
    n_cls = len(classes)
    if n_cls == 2:
        y_bin = (y_tr == classes[1]).astype(np.float32)
        r = nb_log_ratio(X_tr, y_bin, alpha=nb_alpha)
        reg = Ridge(alpha=alpha, solver="lsqr", tol=1e-2, max_iter=100)
        reg.fit(X_tr.multiply(r), y_bin * 2.0 - 1.0)
        sc = reg.predict(X_ev.multiply(r))
        return np.column_stack([-sc, sc])
    else:
        scores = np.zeros((X_ev.shape[0], n_cls), dtype=np.float64)
        for ci, c in enumerate(classes):
            y_bin = (y_tr == c).astype(np.float32)
            r = nb_log_ratio(X_tr, y_bin, alpha=nb_alpha)
            reg = Ridge(alpha=alpha, solver="lsqr", tol=1e-2, max_iter=100)
            reg.fit(X_tr.multiply(r), y_bin * 2.0 - 1.0)
            scores[:, ci] = reg.predict(X_ev.multiply(r))
        return scores


def main():
    for ds_name, eval_split, text_field in DATASETS:
        t0 = time.time()
        ds_dir = BENCHMARK_ROOT / "text_classification" / ds_name
        train_rows = load_jsonl(ds_dir / "train.jsonl")
        eval_rows = load_jsonl(ds_dir / f"{eval_split}.jsonl")

        X_tr_raw = [preprocess(r[text_field], ds_name) for r in train_rows]
        y_tr_all = np.array([int(r["label"]) for r in train_rows])
        X_ev_raw = [preprocess(r[text_field], ds_name) for r in eval_rows]
        y_ev = np.array([int(r["label"]) for r in eval_rows])
        classes = np.unique(y_tr_all)

        w_vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, max_features=200000, dtype=np.float32)
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=200000, dtype=np.float32)
        X_tr = hstack([w_vec.fit_transform(X_tr_raw), c_vec.fit_transform(X_tr_raw)]).tocsr()

        rng = np.random.default_rng(42)
        idx = rng.permutation(len(train_rows))
        n_dev = min(4000, max(1000, len(train_rows) // 10))
        dev_idx, fit_idx = idx[:n_dev], idx[n_dev:]

        cnb_dev = ComplementNB(alpha=0.5)
        cnb_dev.fit(X_tr[fit_idx], y_tr_all[fit_idx])
        cnb_sc_dev = cnb_dev.predict_log_proba(X_tr[dev_idx])
        cnb_sc_dev = (cnb_sc_dev - cnb_sc_dev.mean(axis=0)) / (cnb_sc_dev.std(axis=0) + 1e-6)

        best_cfg = (2.0, 0.0)
        best_dev = -1.0
        for alpha in [1.0, 2.0, 4.0]:
            nb_sc_dev = fit_predict_nbsvm_ridge(X_tr[fit_idx], y_tr_all[fit_idx], X_tr[dev_idx], classes, alpha=alpha, nb_alpha=1.0)
            nb_sc_dev = (nb_sc_dev - nb_sc_dev.mean(axis=0)) / (nb_sc_dev.std(axis=0) + 1e-6)
            for lam in [0.0, 0.15, 0.30]:
                blend = (1.0 - lam) * nb_sc_dev + lam * cnb_sc_dev
                preds_d = classes[np.argmax(blend, axis=1)]
                acc_d = accuracy_score(y_tr_all[dev_idx], preds_d)
                if acc_d > best_dev:
                    best_dev = acc_d
                    best_cfg = (alpha, lam)

        best_alpha, best_lam = best_cfg
        X_ev = hstack([w_vec.transform(X_ev_raw), c_vec.transform(X_ev_raw)]).tocsr()

        nb_sc_ev = fit_predict_nbsvm_ridge(X_tr, y_tr_all, X_ev, classes, alpha=best_alpha, nb_alpha=1.0)
        nb_sc_ev = (nb_sc_ev - nb_sc_ev.mean(axis=0)) / (nb_sc_ev.std(axis=0) + 1e-6)
        if best_lam > 0.0:
            cnb = ComplementNB(alpha=0.5)
            cnb.fit(X_tr, y_tr_all)
            cnb_sc_ev = cnb.predict_log_proba(X_ev)
            cnb_sc_ev = (cnb_sc_ev - cnb_sc_ev.mean(axis=0)) / (cnb_sc_ev.std(axis=0) + 1e-6)
            final_sc = (1.0 - best_lam) * nb_sc_ev + best_lam * cnb_sc_ev
        else:
            final_sc = nb_sc_ev

        preds = classes[np.argmax(final_sc, axis=1)]
        acc = accuracy_score(y_ev, preds) * 100.0
        save_result(
            iteration=3,
            category="text_classification",
            dataset=ds_name,
            method=f"NB-weighted Word(1-3g)+CharWB(3-5g) + neg-mark + closed-form Ridge(lsqr, a={best_alpha}) + CNB(l={best_lam})",
            eval_split=eval_split,
            num_train=len(train_rows),
            num_eval=len(eval_rows),
            metrics={"accuracy": acc, "internal_dev_acc": best_dev * 100.0},
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
