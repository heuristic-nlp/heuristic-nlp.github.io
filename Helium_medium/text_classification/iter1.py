import sys
import time
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

from common import BENCHMARK_ROOT, load_jsonl, save_result

DATASETS = [
    ("ag_news", "test", "text"),
    ("imdb", "test", "text"),
    ("sst2", "validation", "sentence"),
]


def main():
    for ds_name, eval_split, text_field in DATASETS:
        t0 = time.time()
        ds_dir = BENCHMARK_ROOT / "text_classification" / ds_name
        train_rows = load_jsonl(ds_dir / "train.jsonl")
        eval_rows = load_jsonl(ds_dir / f"{eval_split}.jsonl")

        X_train = [r[text_field] for r in train_rows]
        y_train = [int(r["label"]) for r in train_rows]
        X_eval = [r[text_field] for r in eval_rows]
        y_eval = [int(r["label"]) for r in eval_rows]

        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
        Xtr = vec.fit_transform(X_train)
        Xev = vec.transform(X_eval)

        clf = MultinomialNB(alpha=0.5)
        clf.fit(Xtr, y_train)
        preds = clf.predict(Xev)

        acc = accuracy_score(y_eval, preds) * 100.0
        save_result(
            iteration=1,
            category="text_classification",
            dataset=ds_name,
            method="Word TF-IDF (1-2g) + MultinomialNB(alpha=0.5)",
            eval_split=eval_split,
            num_train=len(train_rows),
            num_eval=len(eval_rows),
            metrics={"accuracy": acc},
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
