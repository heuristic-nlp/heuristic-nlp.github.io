#!/usr/bin/env python3
"""Aggregate Iter 1, Iter 2, Iter 3 Heuristic Learning results vs Non-LLM NN Baselines."""
import json
from pathlib import Path

NN_PATH = Path("/path/to/heuristic-nlp/baselines/nn_results.json")
HL_ROOT = Path("/path/to/heuristic-nlp/Neon_medium/results")

ORDER = [
    ("text_classification", "ag_news", "accuracy", True),
    ("text_classification", "imdb", "accuracy", True),
    ("text_classification", "sst2", "accuracy", True),
    ("sequence_labeling", "conll2003", "entity_f1", True),
    ("sequence_labeling", "ud_ewt_pos", "token_accuracy", True),
    ("sequence_labeling", "wnut17", "entity_f1", True),
    ("sentence_pair", "snli", "accuracy", True),
    ("sentence_pair", "mrpc", "accuracy", True),
    ("sentence_pair", "stsb", "avg_corr", True),
    ("extractive_qa", "squad_v1", "f1", True),
    ("extractive_qa", "squad_v2", "f1", True),
    ("extractive_qa", "adversarial_qa", "f1", True),
    ("machine_translation", "multi30k_en_de", "bleu", False),
    ("machine_translation", "iwslt2017_en_de", "bleu", False),
    ("machine_translation", "opus_books_en_fr", "bleu", False),
]

nn = json.loads(NN_PATH.read_text(encoding="utf-8"))
summary = []
print(f"{'Dataset':38s} | {'Metric':14s} | {'Iter 1':>8s} | {'Iter 2':>8s} | {'Iter 3':>8s} | {'Best HL':>8s} | {'NN Base':>8s} | {'HL/NN':>6s}")
print("-" * 116)

for cat, ds, metric, pct in ORDER:
    key = f"{cat}/{ds}"
    scale = 100.0 if pct else 1.0
    nn_val = nn[key]["metrics"][metric] * scale
    vals = {}
    for it in (1, 2, 3):
        p = HL_ROOT / f"iter{it}" / f"{cat}__{ds}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            vals[it] = d["metrics"][metric] * scale
        else:
            vals[it] = None
    valid = [v for v in vals.values() if v is not None]
    best_hl = max(valid) if valid else None
    ratio = (best_hl / nn_val * 100.0) if (best_hl is not None and nn_val > 0) else 0.0
    fmt = lambda x: f"{x:8.2f}" if x is not None else "     N/A"
    print(f"{key:38s} | {metric:14s} | {fmt(vals[1])} | {fmt(vals[2])} | {fmt(vals[3])} | {fmt(best_hl)} | {nn_val:8.2f} | {ratio:5.1f}%")
    summary.append({
        "category": cat, "dataset": ds, "metric": metric, "scaled_100": pct,
        "iter1": round(vals[1], 3) if vals[1] is not None else None,
        "iter2": round(vals[2], 3) if vals[2] is not None else None,
        "iter3": round(vals[3], 3) if vals[3] is not None else None,
        "best_hl": round(best_hl, 3) if best_hl is not None else None,
        "nn_baseline": round(nn_val, 3),
        "hl_to_nn_pct": round(ratio, 2),
    })

(HL_ROOT / "hl_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
