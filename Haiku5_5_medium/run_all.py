"""Driver: runs iter1 -> iter2 -> iter3 for all 5 categories (categories in parallel), then writes summary."""
import json
import os
import subprocess
import sys

WS = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("HL_OUT", os.path.join(WS, "results"))
LOGS = os.path.join(WS, "logs")
CATS = ["text_classification", "sequence_labeling", "sentence_pair", "extractive_qa", "machine_translation"]

PRIMARY = {
    "ag_news": ("text_classification", "accuracy"),
    "imdb": ("text_classification", "accuracy"),
    "sst2": ("text_classification", "accuracy"),
    "conll2003": ("sequence_labeling", "entity_f1"),
    "ud_ewt_pos": ("sequence_labeling", "token_accuracy"),
    "wnut17": ("sequence_labeling", "entity_f1"),
    "snli": ("sentence_pair", "accuracy"),
    "mrpc": ("sentence_pair", "accuracy"),
    "stsb": ("sentence_pair", "avg_corr"),
    "squad_v1": ("extractive_qa", "f1"),
    "squad_v2": ("extractive_qa", "f1"),
    "adversarial_qa": ("extractive_qa", "f1"),
    "multi30k_en_de": ("machine_translation", "bleu"),
    "iwslt2017_en_de": ("machine_translation", "bleu"),
    "opus_books_en_fr": ("machine_translation", "bleu"),
}


def run_stage(k):
    os.makedirs(LOGS, exist_ok=True)
    procs = []
    for cat in CATS:
        log = open(os.path.join(LOGS, f"iter{k}__{cat}.log"), "w")
        procs.append((cat, subprocess.Popen([sys.executable, os.path.join(WS, cat, f"iter{k}.py")],
                                            cwd=os.path.join(WS, cat), stdout=log, stderr=subprocess.STDOUT)))
    for cat, p in procs:
        print(f"iter{k} {cat}: exit={p.wait()}", flush=True)


def summarize():
    per_ds, runs = {}, 0
    for ds, (cat, metric) in PRIMARY.items():
        row = {}
        for k in (1, 2, 3):
            path = os.path.join(RESULTS, f"iter{k}", f"{cat}__{ds}.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    row[f"iter{k}"] = json.load(f)["metrics"][metric] * 100
                runs += 1
        row["best_hl"] = max(row.values()) if row else None
        per_ds[ds] = row
    cols = ["iter1", "iter2", "iter3", "best_hl"]
    macro = {}
    for c in cols:
        vals = [per_ds[d][c] for d in PRIMARY if per_ds[d].get(c) is not None]
        macro[c] = sum(vals) / len(vals) if len(vals) == len(PRIMARY) else None
    summary = {
        "primary_metric": {d: PRIMARY[d][1] for d in PRIMARY},
        "scale": "0-100",
        "per_dataset": per_ds,
        "macro_average_15": macro,
        "runs_completed": runs,
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    lines = ["| Dataset | Metric | Iter 1 | Iter 2 | Iter 3 | Best HL |", "|---|---|---|---|---|---|"]
    for d in PRIMARY:
        r = per_ds[d]
        lines.append(f"| {d} | {PRIMARY[d][1]} | {fmt(r.get('iter1'))} | {fmt(r.get('iter2'))} | "
                     f"{fmt(r.get('iter3'))} | {fmt(r.get('best_hl'))} |")
    lines.append(f"| **Macro average (15)** | | {fmt(macro['iter1'])} | {fmt(macro['iter2'])} | "
                 f"{fmt(macro['iter3'])} | {fmt(macro['best_hl'])} |")
    with open(os.path.join(RESULTS, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    for k in (1, 2, 3):
        run_stage(k)
    summarize()


if __name__ == "__main__":
    main()
