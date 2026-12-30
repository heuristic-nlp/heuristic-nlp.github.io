import collections
import json
import os
import re
import string
import time
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score as sk_f1_score
from seqeval.metrics import f1_score as seqeval_f1_score
import sacrebleu

BENCHMARK_ROOT = "/path/to/heuristic-nlp/benchmark"
WORKSPACE_ROOT = "/path/to/heuristic-nlp/Carbon_medium"


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_metadata(category, dataset):
    path = os.path.join(BENCHMARK_ROOT, category, dataset, "metadata.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def result_path(iteration, category, dataset):
    return os.path.join(WORKSPACE_ROOT, "results", f"iter{iteration}", f"{category}__{dataset}.json")


def result_exists(iteration, category, dataset):
    p = result_path(iteration, category, dataset)
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        return False
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and "metrics" in d and d["metrics"]:
            print(f"[Skip Iter {iteration}] {category}/{dataset} already exists: {d['metrics']}")
            return True
    except Exception:
        return False
    return False


def save_result(iteration, category, dataset, method, eval_split, num_train, num_eval, metrics, elapsed_sec):
    out_dir = os.path.join(WORKSPACE_ROOT, "results", f"iter{iteration}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{category}__{dataset}.json")
    tmp_path = f"{out_path}.{os.getpid()}.tmp"
    payload = {
        "iteration": int(iteration),
        "category": category,
        "dataset": dataset,
        "method": method,
        "eval_split": eval_split,
        "num_train": int(num_train),
        "num_eval": int(num_eval),
        "metrics": {k: round(float(v), 5) for k, v in metrics.items()},
        "elapsed_sec": round(float(elapsed_sec), 3),
    }
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"[Iter {iteration}] {category}/{dataset} ({eval_split}): {payload['metrics']} in {payload['elapsed_sec']}s", flush=True)
    return payload


def eval_accuracy(y_true, y_pred):
    return {"accuracy": 100.0 * float(accuracy_score(y_true, y_pred))}


def eval_mrpc(y_true, y_pred):
    return {
        "accuracy": 100.0 * float(accuracy_score(y_true, y_pred)),
        "f1": 100.0 * float(sk_f1_score(y_true, y_pred, pos_label=1)),
    }


def eval_stsb(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if np.std(y_pred) < 1e-12:
        p, s = 0.0, 0.0
    else:
        p = float(pearsonr(y_true, y_pred)[0])
        s = float(spearmanr(y_true, y_pred)[0])
    return {
        "avg_corr": 100.0 * 0.5 * (p + s),
        "pearson": 100.0 * p,
        "spearman": 100.0 * s,
    }


def eval_seq_ner(true_tag_seqs, pred_tag_seqs):
    total_tok = 0
    correct_tok = 0
    for t_seq, p_seq in zip(true_tag_seqs, pred_tag_seqs):
        for t, p in zip(t_seq, p_seq):
            total_tok += 1
            if t == p:
                correct_tok += 1
    tok_acc = 100.0 * correct_tok / max(1, total_tok)
    ent_f1 = 100.0 * float(seqeval_f1_score(true_tag_seqs, pred_tag_seqs))
    return {
        "entity_f1": ent_f1,
        "token_accuracy": tok_acc,
    }


def eval_seq_pos(true_tag_seqs, pred_tag_seqs):
    total_tok = 0
    correct_tok = 0
    for t_seq, p_seq in zip(true_tag_seqs, pred_tag_seqs):
        if not t_seq:
            continue
        for t, p in zip(t_seq, p_seq):
            total_tok += 1
            if t == p:
                correct_tok += 1
    return {"token_accuracy": 100.0 * correct_tok / max(1, total_tok)}


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNC_SET = set(string.punctuation)


def normalize_squad_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNC_SET)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def _squad_f1_single(gold, pred, is_v2=False):
    g_toks = normalize_squad_answer(gold).split()
    p_toks = normalize_squad_answer(pred).split()
    if is_v2 and (len(g_toks) == 0 or len(p_toks) == 0):
        return float(g_toks == p_toks)
    common_toks = collections.Counter(g_toks) & collections.Counter(p_toks)
    num_same = sum(common_toks.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def _squad_em_single(gold, pred):
    return float(normalize_squad_answer(gold) == normalize_squad_answer(pred))


def eval_squad(gold_answers_list, preds, is_v2=False):
    total_f1 = 0.0
    total_em = 0.0
    n = len(gold_answers_list)
    for golds, pred in zip(gold_answers_list, preds):
        if is_v2:
            valid_golds = [a for a in golds if normalize_squad_answer(a)]
            if not valid_golds:
                valid_golds = [""]
        else:
            valid_golds = golds if golds else [""]
        total_em += max(_squad_em_single(g, pred) for g in valid_golds)
        total_f1 += max(_squad_f1_single(g, pred, is_v2=is_v2) for g in valid_golds)
    return {
        "f1": 100.0 * total_f1 / max(1, n),
        "em": 100.0 * total_em / max(1, n),
    }


def eval_mt(hyps, refs):
    bleu = float(sacrebleu.corpus_bleu(hyps, [refs]).score)
    chrf = float(sacrebleu.corpus_chrf(hyps, [refs]).score)
    return {
        "bleu": bleu,
        "chrf": chrf,
    }
