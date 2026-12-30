import json
from pathlib import Path

ROOT = Path("/path/to/heuristic-nlp/Helium_medium")
RESULTS = ROOT / "results"

BENCHMARKS = [
    ("text_classification", "ag_news", "accuracy"),
    ("text_classification", "imdb", "accuracy"),
    ("text_classification", "sst2", "accuracy"),
    ("sequence_labeling", "conll2003", "entity_f1"),
    ("sequence_labeling", "ud_ewt_pos", "token_accuracy"),
    ("sequence_labeling", "wnut17", "entity_f1"),
    ("sentence_pair", "snli", "accuracy"),
    ("sentence_pair", "mrpc", "accuracy"),
    ("sentence_pair", "stsb", "avg_corr"),
    ("extractive_qa", "squad_v1", "f1"),
    ("extractive_qa", "squad_v2", "f1"),
    ("extractive_qa", "adversarial_qa", "f1"),
    ("machine_translation", "multi30k_en_de", "bleu"),
    ("machine_translation", "iwslt2017_en_de", "bleu"),
    ("machine_translation", "opus_books_en_fr", "bleu"),
]


def main():
    rows = []
    iters = {1: [], 2: [], 3: [], "best": []}
    for cat, ds, metric in BENCHMARKS:
        entry = {"category": cat, "dataset": ds, "metric": metric}
        vals = []
        for k in (1, 2, 3):
            p = RESULTS / f"iter{k}" / f"{cat}__{ds}.json"
            data = json.loads(p.read_text(encoding="utf-8"))
            v = float(data["metrics"][metric])
            entry[f"iter{k}"] = round(v, 2)
            entry[f"iter{k}_all_metrics"] = data["metrics"]
            entry[f"iter{k}_method"] = data["method"]
            iters[k].append(v)
            vals.append(v)
        best = max(vals)
        entry["best"] = round(best, 2)
        iters["best"].append(best)
        rows.append(entry)

    macro = {k: round(sum(v) / len(v), 2) for k, v in iters.items()}
    summary = {
        "model_dir": "Helium_medium",
        "benchmarks": rows,
        "macro_average": {
            "iter1": macro[1],
            "iter2": macro[2],
            "iter3": macro[3],
            "best": macro["best"],
        },
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("| # | Category | Dataset | Metric | Iter 1 | Iter 2 | Iter 3 | Best HL |")
    print("| :-: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
    for idx, r in enumerate(rows, 1):
        print(f"| {idx} | `{r['category']}` | `{r['dataset']}` | `{r['metric']}` | {r['iter1']:.2f} | {r['iter2']:.2f} | {r['iter3']:.2f} | **{r['best']:.2f}** |")
    print(f"| — | **Macro Average** | **15 benchmarks** | — | **{macro[1]:.2f}** | **{macro[2]:.2f}** | **{macro[3]:.2f}** | **{macro['best']:.2f}** |")


if __name__ == "__main__":
    main()
