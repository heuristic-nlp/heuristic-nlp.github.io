#!/usr/bin/env python3
"""Download all 15 NLP Heuristic Learning Benchmark datasets (5 categories x 3 datasets)
into ./benchmark/<category>/<dataset>/ as UTF-8 JSONL + metadata.json.
"""

import json
import random
import re
import sys
import time
import zipfile
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent / "benchmark"

HF_BENCHMARKS = [
    # 1. Text Classification
    ("text_classification", "ag_news", "fancyzhx/ag_news", None, ["train", "test"], "accuracy", False),
    ("text_classification", "imdb", "stanfordnlp/imdb", None, ["train", "test"], "accuracy", False),
    ("text_classification", "sst2", "stanfordnlp/sst2", None, ["train", "validation", "test"], "accuracy", False),
    # 2. Sequence Labeling
    ("sequence_labeling", "conll2003", "eriktks/conll2003", None, ["train", "validation", "test"], "entity_f1", True),
    ("sequence_labeling", "ud_ewt_pos", "universal-dependencies/universal_dependencies", "en_ewt", ["train", "dev", "test"], "token_accuracy", True),
    ("sequence_labeling", "wnut17", "leondz/wnut_17", None, ["train", "validation", "test"], "entity_f1", True),
    # 3. Sentence Pair Inference & Similarity
    ("sentence_pair", "snli", "stanfordnlp/snli", None, ["train", "validation", "test"], "accuracy", False),
    ("sentence_pair", "mrpc", "nyu-mll/glue", "mrpc", ["train", "validation", "test"], "accuracy_and_f1", False),
    ("sentence_pair", "stsb", "nyu-mll/glue", "stsb", ["train", "validation", "test"], "pearson_spearman", False),
    # 4. Extractive QA
    ("extractive_qa", "squad_v1", "rajpurkar/squad", None, ["train", "validation"], "em_and_f1", False),
    ("extractive_qa", "squad_v2", "rajpurkar/squad_v2", None, ["train", "validation"], "em_and_f1", False),
    ("extractive_qa", "adversarial_qa", "UCLNLP/adversarial_qa", "adversarialQA", ["train", "validation", "test"], "em_and_f1", False),
    # 5. Machine Translation (iwslt2017_en_de handled separately via docid-aligned zip)
    ("machine_translation", "multi30k_en_de", "bentrevett/multi30k", None, ["train", "validation", "test"], "bleu", False),
    ("machine_translation", "opus_books_en_fr", "Helsinki-NLP/opus_books", "en-fr", ["train"], "bleu", False),
]


def dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def save_split_jsonl(ds_split, out_path: Path):
    with out_path.open("w", encoding="utf-8") as f:
        for row in ds_split:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def download_iwslt2017_en_de():
    out_dir = ROOT / "machine_translation" / "iwslt2017_en_de"
    meta_path = out_dir / "metadata.json"
    if meta_path.exists():
        print("[SKIP] machine_translation/iwslt2017_en_de already exists.", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    zip_path = hf_hub_download("IWSLT/iwslt2017", "data/2017-01-trnted/texts/en/de/en-de.zip", repo_type="dataset")

    def parse_docs(text):
        docs, cur_id = {}, None
        for line in text.splitlines():
            s = line.strip()
            m = re.match(r'<doc\b[^>]*docid="([^"]+)"', s)
            if m:
                cur_id = m.group(1)
                docs[cur_id] = []
                continue
            if s == "</doc>":
                cur_id = None
                continue
            if cur_id is not None and s and not (s.startswith("<") and s.endswith(">")):
                docs[cur_id].append(s)
        return docs

    def parse_xml(text):
        segs = []
        for line in text.splitlines():
            m = re.match(r"^\s*<seg\b[^>]*>(.*)</seg>\s*$", line)
            if m:
                segs.append(m.group(1).strip())
        return segs

    with zipfile.ZipFile(zip_path) as z:
        en_docs = parse_docs(z.read("en-de/train.tags.en-de.en").decode("utf-8"))
        de_docs = parse_docs(z.read("en-de/train.tags.en-de.de").decode("utf-8"))
        tr_pairs = []
        for k in en_docs:
            if k in de_docs and len(en_docs[k]) == len(de_docs[k]):
                tr_pairs.extend(zip(en_docs[k], de_docs[k]))

        va_en = parse_xml(z.read("en-de/IWSLT17.TED.dev2010.en-de.en.xml").decode("utf-8"))
        va_de = parse_xml(z.read("en-de/IWSLT17.TED.dev2010.en-de.de.xml").decode("utf-8"))
        te_pairs = []
        for yr in range(2010, 2016):
            e = parse_xml(z.read(f"en-de/IWSLT17.TED.tst{yr}.en-de.en.xml").decode("utf-8"))
            d = parse_xml(z.read(f"en-de/IWSLT17.TED.tst{yr}.en-de.de.xml").decode("utf-8"))
            te_pairs.extend(zip(e, d))

    splits_data = {"train": tr_pairs, "validation": list(zip(va_en, va_de)), "test": te_pairs}
    split_info = {}
    for sp, pairs in splits_data.items():
        out_file = out_dir / f"{sp}.jsonl"
        with out_file.open("w", encoding="utf-8") as f:
            for en, de in pairs:
                f.write(json.dumps({"translation": {"en": en, "de": de}}, ensure_ascii=False) + "\n")
        split_info[sp] = {"num_examples": len(pairs), "file": out_file.name, "size_bytes": out_file.stat().st_size}

    meta = {
        "category": "machine_translation",
        "name": "iwslt2017_en_de",
        "hf_repo": "IWSLT/iwslt2017",
        "hf_config": "iwslt2017-en-de",
        "metric": "bleu",
        "columns": ["translation"],
        "label_schemas": {},
        "splits": split_info,
        "size_bytes": dir_size_bytes(out_dir),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] machine_translation/iwslt2017_en_de in {time.time()-t0:.1f}s", flush=True)


def ensure_opus_books_split():
    ds_dir = ROOT / "machine_translation" / "opus_books_en_fr"
    sp_file = ds_dir / "split_indices.json"
    train_file = ds_dir / "train.jsonl"
    if sp_file.exists() or not train_file.exists():
        return
    n = sum(1 for line in train_file.open("r", encoding="utf-8") if line.strip())
    idx = list(range(n))
    random.Random(42).shuffle(idx)
    n_tr, n_va = int(0.90 * n), int(0.05 * n)
    sp = {"train": idx[:n_tr], "validation": idx[n_tr:n_tr + n_va], "test": idx[n_tr + n_va:]}
    sp_file.write_text(json.dumps(sp), encoding="utf-8")
    print(f"[OK] Generated deterministic opus_books_en_fr/split_indices.json (seed=42, n={n})", flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for cat, name, repo, cfg, splits, metric, trust in HF_BENCHMARKS:
        out_dir = ROOT / cat / name
        meta_path = out_dir / "metadata.json"
        if meta_path.exists():
            print(f"[SKIP] {cat}/{name} already exists.", flush=True)
            continue
        t0 = time.time()
        kwargs = {"trust_remote_code": True} if trust else {}
        ds = load_dataset(repo, cfg, **kwargs) if cfg else load_dataset(repo, **kwargs)
        out_dir.mkdir(parents=True, exist_ok=True)
        first_sp = ds[splits[0]]
        features_info = {}
        for col, feat in first_sp.features.items():
            if hasattr(feat, "names") and feat.names is not None:
                features_info[col] = {"type": "ClassLabel", "names": list(feat.names)}
            elif hasattr(feat, "feature") and hasattr(feat.feature, "names") and feat.feature.names is not None:
                features_info[col] = {"type": "Sequence(ClassLabel)", "names": list(feat.feature.names)}
        split_info = {}
        for sp in splits:
            if sp not in ds:
                continue
            dst_sp = "validation" if sp == "dev" else sp
            out_file = out_dir / f"{dst_sp}.jsonl"
            save_split_jsonl(ds[sp], out_file)
            split_info[dst_sp] = {"num_examples": len(ds[sp]), "file": out_file.name, "size_bytes": out_file.stat().st_size}
        meta = {
            "category": cat, "name": name, "hf_repo": repo, "hf_config": cfg, "metric": metric,
            "columns": list(first_sp.column_names), "label_schemas": features_info,
            "splits": split_info, "size_bytes": dir_size_bytes(out_dir),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[OK] {cat}/{name} in {time.time()-t0:.1f}s", flush=True)

    download_iwslt2017_en_de()
    ensure_opus_books_split()

    # Rebuild manifest
    manifest = {"root": str(ROOT), "categories": {}, "total_datasets": 0, "total_bytes": 0}
    for mp in sorted(ROOT.glob("*/*/metadata.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        manifest["categories"].setdefault(m["category"], {})[m["name"]] = m
        manifest["total_datasets"] += 1
        manifest["total_bytes"] += dir_size_bytes(mp.parent)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Done! {manifest['total_datasets']} datasets ({manifest['total_bytes']/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
