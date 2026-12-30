import json
import os
import time
from pathlib import Path

BENCHMARK_ROOT = Path("/path/to/heuristic-nlp/benchmark")
WORK_ROOT = Path("/path/to/heuristic-nlp/Helium_medium")
RESULTS_ROOT = WORK_ROOT / "results"


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_result(iteration, category, dataset, method, eval_split, num_train, num_eval, metrics, elapsed_sec):
    out_dir = RESULTS_ROOT / f"iter{iteration}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{category}__{dataset}.json"
    m_round = {k: round(float(v), 5) for k, v in metrics.items()}
    payload = {
        "iteration": int(iteration),
        "category": category,
        "dataset": dataset,
        "method": method,
        "eval_split": eval_split,
        "num_train": int(num_train),
        "num_eval": int(num_eval),
        "metrics": m_round,
        "elapsed_sec": round(float(elapsed_sec), 3),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[iter{iteration}] {category}/{dataset} ({method}) | {m_round} | {elapsed_sec:.2f}s", flush=True)
    return out_path
