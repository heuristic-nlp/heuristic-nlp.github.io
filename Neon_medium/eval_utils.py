#!/usr/bin/env python3
"""Shared dataset loader and exact evaluation utilities (identical splits/metrics to NN baselines)."""

import collections
import json
import re
import string
from pathlib import Path

from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score
from seqeval.metrics import f1_score as seqeval_f1
import sacrebleu

BENCH_ROOT = Path("/path/to/heuristic-nlp/benchmark")
NEON_ROOT = Path("/path/to/heuristic-nlp/Neon_medium")


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_task_splits(category: str, name: str):
    """Return (train_rows, eval_rows, eval_split_name, metadata) matching NN baselines exactly."""
    ds_dir = BENCH_ROOT / category / name
    meta = json.loads((ds_dir / "metadata.json").read_text(encoding="utf-8"))

    if category == "text_classification":
        train_rows = load_jsonl(ds_dir / "train.jsonl")
        if name in ("ag_news", "imdb"):
            return train_rows, load_jsonl(ds_dir / "test.jsonl"), "test", meta
        elif name == "sst2":
            return train_rows, load_jsonl(ds_dir / "validation.jsonl"), "validation", meta

    elif category == "sequence_labeling":
        train_rows = [r for r in load_jsonl(ds_dir / "train.jsonl") if len(r["tokens"]) > 0]
        eval_rows = [r for r in load_jsonl(ds_dir / "test.jsonl") if len(r["tokens"]) > 0]
        return train_rows, eval_rows, "test", meta

    elif category == "sentence_pair":
        train_rows = load_jsonl(ds_dir / "train.jsonl")
        if name == "snli":
            train_rows = [r for r in train_rows if r["label"] != -1]
            eval_rows = [r for r in load_jsonl(ds_dir / "test.jsonl") if r["label"] != -1]
            return train_rows, eval_rows, "test", meta
        elif name == "mrpc":
            return train_rows, load_jsonl(ds_dir / "test.jsonl"), "test", meta
        elif name == "stsb":
            return train_rows, load_jsonl(ds_dir / "validation.jsonl"), "validation", meta

    elif category == "extractive_qa":
        train_rows = load_jsonl(ds_dir / "train.jsonl")
        eval_rows = load_jsonl(ds_dir / "validation.jsonl")
        return train_rows, eval_rows, "validation", meta

    elif category == "machine_translation":
        if name in ("multi30k_en_de", "iwslt2017_en_de"):
            return load_jsonl(ds_dir / "train.jsonl"), load_jsonl(ds_dir / "test.jsonl"), "test", meta
        elif name == "opus_books_en_fr":
            all_rows = load_jsonl(ds_dir / "train.jsonl")
            sp = json.loads((ds_dir / "split_indices.json").read_text(encoding="utf-8"))
            train_rows = [all_rows[i] for i in sp["train"]]
            eval_rows = [all_rows[i] for i in sp["test"]]
            return train_rows, eval_rows, "test_5pct_seed42", meta

    raise ValueError(f"Unknown task: {category}/{name}")


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_exact(a_gold: str, a_pred: str) -> int:
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1_qa(a_gold: str, a_pred: str) -> float:
    gold_toks = normalize_answer(a_gold).split()
    pred_toks = normalize_answer(a_pred).split()
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return float(gold_toks == pred_toks)
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return (2 * prec * rec) / (prec + rec)


def evaluate_squad(eval_rows, preds_dict):
    em_total, f1_total = 0.0, 0.0
    for row in eval_rows:
        qid = row["id"]
        gold_answers = row["answers"]["text"] if row["answers"]["text"] else [""]
        pred = preds_dict.get(qid, "")
        em_total += max(compute_exact(a, pred) for a in gold_answers)
        f1_total += max(compute_f1_qa(a, pred) for a in gold_answers)
    n = len(eval_rows)
    return {"em": round(em_total / n, 5), "f1": round(f1_total / n, 5)}


def evaluate_cls(golds, preds, name: str):
    if name == "stsb":
        p = float(pearsonr(golds, preds)[0])
        s = float(spearmanr(golds, preds)[0])
        return {"pearson": round(p, 5), "spearman": round(s, 5), "avg_corr": round((p + s) / 2, 5)}
    elif name == "mrpc":
        return {"accuracy": round(float(accuracy_score(golds, preds)), 5), "f1": round(float(f1_score(golds, preds)), 5)}
    else:
        return {"accuracy": round(float(accuracy_score(golds, preds)), 5)}


def evaluate_seq(gold_seqs, pred_seqs, name: str):
    correct = sum(p == g for ps, gs in zip(pred_seqs, gold_seqs) for p, g in zip(ps, gs))
    total = sum(len(gs) for gs in gold_seqs)
    tok_acc = correct / max(total, 1)
    if name in ("conll2003", "wnut17"):
        ent_f1 = float(seqeval_f1(gold_seqs, pred_seqs))
        return {"entity_f1": round(ent_f1, 5), "token_accuracy": round(tok_acc, 5)}
    return {"token_accuracy": round(tok_acc, 5)}


def evaluate_mt(hyps, refs):
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    return {"bleu": round(float(bleu.score), 3), "chrf": round(float(chrf.score), 3)}


def save_hl_result(iteration: int, category: str, name: str, method: str, eval_split: str,
                   num_train: int, num_eval: int, metrics: dict, elapsed_sec: float, notes: str = ""):
    out_dir = NEON_ROOT / "results" / f"iter{iteration}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{category}__{name}.json"
    payload = {
        "iteration": iteration,
        "category": category,
        "dataset": name,
        "method": method,
        "eval_split": eval_split,
        "num_train": num_train,
        "num_eval": num_eval,
        "metrics": metrics,
        "elapsed_sec": round(elapsed_sec, 2),
        "notes": notes,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ITER {iteration}] {category}/{name:18s} | {metrics} | {elapsed_sec:.1f}s | {method}", flush=True)
