import argparse
import json
import os
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter1'

DATASETS = {
    'ag_news': ('train.jsonl', 'test.jsonl', 'test', 'text'),
    'imdb': ('train.jsonl', 'test.jsonl', 'test', 'text'),
    'sst2': ('train.jsonl', 'validation.jsonl', 'validation', 'sentence'),
}

def load_jsonl(path, text_key):
    texts, labels = [], []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            texts.append(row[text_key])
            labels.append(int(row['label']))
    return texts, np.array(labels, dtype=np.int32)

def run_dataset(dataset):
    train_file, eval_file, eval_split, text_key = DATASETS[dataset]
    d_dir = os.path.join(BENCHMARK_ROOT, 'text_classification', dataset)
    t0 = time.time()
    train_texts, y_train = load_jsonl(os.path.join(d_dir, train_file), text_key)
    eval_texts, y_eval = load_jsonl(os.path.join(d_dir, eval_file), text_key)

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_features=200000,
    )
    X_train = vec.fit_transform(train_texts)
    X_eval = vec.transform(eval_texts)

    clf = RidgeClassifier(alpha=1.0, solver='lsqr')
    clf.fit(X_train, y_train)
    preds = clf.predict(X_eval)

    acc = float(accuracy_score(y_eval, preds) * 100.0)
    elapsed = time.time() - t0

    res = {
        'iteration': 1,
        'category': 'text_classification',
        'dataset': dataset,
        'method': 'Word (1,2)-gram sublinear TF-IDF + RidgeClassifier(lsqr)',
        'eval_split': eval_split,
        'num_train': len(train_texts),
        'num_eval': len(eval_texts),
        'metrics': {'accuracy': round(acc, 5)},
        'elapsed_sec': round(elapsed, 2),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f'text_classification__{dataset}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f'[iter1][text_classification/{dataset}] acc={acc:.3f} ({elapsed:.2f}s)')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
