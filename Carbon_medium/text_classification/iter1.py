import os
import sys
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common


DATASETS = [
    ("ag_news", "train.jsonl", "test.jsonl", "test", "text"),
    ("imdb", "train.jsonl", "test.jsonl", "test", "text"),
    ("sst2", "train.jsonl", "validation.jsonl", "validation", "sentence"),
]


def run_dataset(dataset, train_file, eval_file, eval_split, text_key):
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "text_classification", dataset)
    train_rows = common.load_jsonl(os.path.join(dpath, train_file))
    eval_rows = common.load_jsonl(os.path.join(dpath, eval_file))

    X_train_text = [r[text_key] for r in train_rows]
    y_train = np.array([int(r["label"]) for r in train_rows], dtype=np.int64)
    X_eval_text = [r[text_key] for r in eval_rows]
    y_eval = np.array([int(r["label"]) for r in eval_rows], dtype=np.int64)

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=100000,
        sublinear_tf=True,
        lowercase=True,
    )
    X_tr = vec.fit_transform(X_train_text)
    X_ev = vec.transform(X_eval_text)

    clf = MultinomialNB(alpha=0.5)
    clf.fit(X_tr, y_train)
    preds = clf.predict(X_ev)

    metrics = common.eval_accuracy(y_eval, preds)
    elapsed = time.time() - t0
    common.save_result(
        iteration=1,
        category="text_classification",
        dataset=dataset,
        method="Word (1,2)-gram sublinear TF-IDF + Multinomial Naive Bayes (alpha=0.5)",
        eval_split=eval_split,
        num_train=len(train_rows),
        num_eval=len(eval_rows),
        metrics=metrics,
        elapsed_sec=elapsed,
    )


if __name__ == "__main__":
    for cfg in DATASETS:
        run_dataset(*cfg)
