import re
import sys
import time
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from common import BENCHMARK_ROOT, load_jsonl, save_result

HTML_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
DATASETS = [
    ("ag_news", "test", "text"),
    ("imdb", "test", "text"),
    ("sst2", "validation", "sentence"),
]


def clean_text(s, ds_name):
    if ds_name == "imdb":
        s = HTML_RE.sub(" ", s)
    return s


def main():
    for ds_name, eval_split, text_field in DATASETS:
        t0 = time.time()
        ds_dir = BENCHMARK_ROOT / "text_classification" / ds_name
        train_rows = load_jsonl(ds_dir / "train.jsonl")
        eval_rows = load_jsonl(ds_dir / f"{eval_split}.jsonl")

        X_tr_raw = [clean_text(r[text_field], ds_name) for r in train_rows]
        y_tr_all = np.array([int(r["label"]) for r in train_rows])
        X_ev_raw = [clean_text(r[text_field], ds_name) for r in eval_rows]
        y_ev = np.array([int(r["label"]) for r in eval_rows])

        rng = np.random.default_rng(42)
        idx = rng.permutation(len(train_rows))
        n_dev = min(4000, max(1000, len(train_rows) // 10))
        dev_idx, fit_idx = idx[:n_dev], idx[n_dev:]

        w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=150000, dtype=np.float32)
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=150000, dtype=np.float32)

        X_tr = hstack([w_vec.fit_transform(X_tr_raw), c_vec.fit_transform(X_tr_raw)]).tocsr()

        best_alpha = 1.0
        best_dev = -1.0
        for alpha in [0.5, 1.0, 2.0, 4.0]:
            clf = RidgeClassifier(alpha=alpha, solver="lsqr", tol=1e-2, max_iter=100)
            clf.fit(X_tr[fit_idx], y_tr_all[fit_idx])
            acc_d = accuracy_score(y_tr_all[dev_idx], clf.predict(X_tr[dev_idx]))
            if acc_d > best_dev:
                best_dev = acc_d
                best_alpha = alpha

        X_ev = hstack([w_vec.transform(X_ev_raw), c_vec.transform(X_ev_raw)]).tocsr()
        clf = RidgeClassifier(alpha=best_alpha, solver="lsqr", tol=1e-2, max_iter=100)
        clf.fit(X_tr, y_tr_all)
        preds = clf.predict(X_ev)
        acc = accuracy_score(y_ev, preds) * 100.0

        save_result(
            iteration=2,
            category="text_classification",
            dataset=ds_name,
            method=f"Word(1-2g)+CharWB(3-5g) TF-IDF + closed-form Ridge(lsqr, alpha={best_alpha})",
            eval_split=eval_split,
            num_train=len(train_rows),
            num_eval=len(eval_rows),
            metrics={"accuracy": acc, "internal_dev_acc": best_dev * 100.0},
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
