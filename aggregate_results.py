#!/usr/bin/env python3
"""Aggregate all completed 3-iteration Heuristic Learning model runs vs Non-LLM NN Baselines."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NN_PATH = ROOT / "baselines" / "nn_results.json"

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


def detect_pct_scale_0_to_1(model_dir: Path) -> bool:
    """Return True if this model stores accuracy/F1 metrics on 0..1 scale (False if already 0..100)."""
    p = model_dir / "results" / "iter1" / "text_classification__ag_news.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return float(d["metrics"]["accuracy"]) <= 1.5


def get_metric(d, metric, pct, is_0_to_1):
    m = d.get("metrics", {})
    val = m.get(metric)
    if val is None and metric == "avg_corr":
        val = (m["pearson"] + m["spearman"]) / 2.0
    val = float(val)
    if pct and is_0_to_1:
        val *= 100.0
    elif metric == "bleu" and val <= 1.0 and m.get("chrf", 100.0) <= 1.0:
        val *= 100.0
    return val


def main():
    nn = json.loads(NN_PATH.read_text(encoding="utf-8"))
    models = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir() or d.name in ("baselines", "benchmark", ".pydeps", "docs"):
            continue
        if all((d / "results" / f"iter{k}").is_dir() and len(list((d / "results" / f"iter{k}").glob("*.json"))) == 15 for k in (1, 2, 3)):
            models.append(d.name)

    nn_avg = sum(nn[f"{c}/{ds}"]["metrics"][m] * (100.0 if p else 1.0) for c, ds, m, p in ORDER) / 15.0
    print(f"Non-LLM NN Baseline Macro Avg: {nn_avg:.2f}\n")
    print(f"{'Model':24s} | {'Iter 1':>7s} | {'Iter 2':>7s} | {'Iter 3':>7s} | {'Best HL':>7s} | {'HL/NN':>7s}")
    print("-" * 74)

    board = []
    for mod in models:
        is_01 = detect_pct_scale_0_to_1(ROOT / mod)
        sums = {1: 0.0, 2: 0.0, 3: 0.0, "best": 0.0, "ret": 0.0}
        for c, ds, m, p in ORDER:
            nn_v = nn[f"{c}/{ds}"]["metrics"][m] * (100.0 if p else 1.0)
            vs = [get_metric(json.loads((ROOT / mod / "results" / f"iter{k}" / f"{c}__{ds}.json").read_text()), m, p, is_01) for k in (1, 2, 3)]
            for k, v in enumerate(vs, 1):
                sums[k] += v
            b = max(vs)
            sums["best"] += b
            sums["ret"] += b / nn_v * 100.0
        board.append((mod, sums[1] / 15, sums[2] / 15, sums[3] / 15, sums["best"] / 15, sums["ret"] / 15))

    board.sort(key=lambda x: x[4], reverse=True)
    for mod, a1, a2, a3, ab, ret in board:
        print(f"{mod:24s} | {a1:7.2f} | {a2:7.2f} | {a3:7.2f} | {ab:7.2f} | {ret:6.1f}%")


if __name__ == "__main__":
    main()
