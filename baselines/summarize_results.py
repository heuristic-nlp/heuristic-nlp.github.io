#!/usr/bin/env python3
import json
from pathlib import Path

res_dir = Path("/path/to/heuristic-nlp/baselines/results")
files = sorted(res_dir.glob("*.json"))
summary = {}
print(f"Completed: {len(files)}/15\n")
for p in files:
    d = json.loads(p.read_text(encoding="utf-8"))
    key = f"{d['category']}/{d['dataset']}"
    summary[key] = d
    print(f"  {key:40s} | {d['model']:28s} | {d['eval_split']:15s} | {d['metrics']} ({d['elapsed_sec']}s)")

out = res_dir.parent / "nn_results.json"
out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
