import json
import os

ROOT = "/path/to/heuristic-nlp/Carbon_medium"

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
    per_benchmark = []
    it1_vals, it2_vals, it3_vals, best_vals = [], [], [], []

    for cat, ds, metric_key in BENCHMARKS:
        row_entry = {
            "category": cat,
            "dataset": ds,
            "primary_metric": metric_key,
            "iterations": {},
        }
        scores = []
        for it in (1, 2, 3):
            p = os.path.join(ROOT, "results", f"iter{it}", f"{cat}__{ds}.json")
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            val = float(d["metrics"][metric_key])
            scores.append(val)
            row_entry["iterations"][f"iter{it}"] = {
                "primary_score": round(val, 5),
                "metrics": d["metrics"],
                "method": d["method"],
                "eval_split": d["eval_split"],
                "num_train": d["num_train"],
                "num_eval": d["num_eval"],
                "elapsed_sec": d["elapsed_sec"],
            }
        best_sc = max(scores)
        best_it = int(scores.index(best_sc) + 1)
        row_entry["best_hl"] = round(best_sc, 5)
        row_entry["best_iteration"] = best_it
        per_benchmark.append(row_entry)

        it1_vals.append(scores[0])
        it2_vals.append(scores[1])
        it3_vals.append(scores[2])
        best_vals.append(best_sc)

    summary = {
        "model_dir": "Carbon_medium",
        "num_benchmarks": len(BENCHMARKS),
        "macro_averages": {
            "iter1": round(sum(it1_vals) / len(it1_vals), 5),
            "iter2": round(sum(it2_vals) / len(it2_vals), 5),
            "iter3": round(sum(it3_vals) / len(it3_vals), 5),
            "best_hl": round(sum(best_vals) / len(best_vals), 5),
        },
        "benchmarks": per_benchmark,
    }

    out_path = os.path.join(ROOT, "results", "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Wrote summary.json:", json.dumps(summary["macro_averages"], indent=2))


if __name__ == "__main__":
    main()
