#!/usr/bin/env python3
"""Strong Non-LLM Neural Network Baselines for the 15-dataset NLP HL Benchmark.

Models:
  - Text Classification / Sequence Labeling / Sentence Pair / Extractive QA:
      microsoft/deberta-v3-base (184M params, discriminative encoder)
  - Machine Translation:
      Helsinki-NLP/opus-mt-en-de (~74M) / Helsinki-NLP/opus-mt-en-fr (~75M)
"""

import argparse
import collections
import json
import math
import os
import random
import re
import string
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score
from seqeval.metrics import f1_score as seqeval_f1
import sacrebleu

BENCH_ROOT = Path("/path/to/heuristic-nlp/benchmark")
OUT_DIR = Path("/path/to/heuristic-nlp/baselines/results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_result(cat, name, result_dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{cat}__{name}.json"
    out_path.write_text(json.dumps(result_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_path}\n{json.dumps(result_dict, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
# 1. Text Classification & 3. Sentence Pair
# ---------------------------------------------------------------------------
class TextClsDataset(Dataset):
    def __init__(self, texts_a, texts_b, labels):
        self.texts_a = texts_a
        self.texts_b = texts_b
        self.labels = labels

    def __len__(self):
        return len(self.texts_a)

    def __getitem__(self, idx):
        item = {"a": self.texts_a[idx], "label": self.labels[idx]}
        if self.texts_b is not None:
            item["b"] = self.texts_b[idx]
        return item


def run_seq_classification(cat, name, model_name="microsoft/deberta-v3-base"):
    t0 = time.time()
    set_seed(42)
    ds_dir = BENCH_ROOT / cat / name
    train_rows = load_jsonl(ds_dir / "train.jsonl")

    if name in ("ag_news", "imdb"):
        eval_split = "test"
        eval_rows = load_jsonl(ds_dir / "test.jsonl")
        get_pair = lambda r: (r["text"], None)
        is_reg = False
        num_labels = 4 if name == "ag_news" else 2
        max_len = 192 if name == "ag_news" else 512
        bs = 64 if name == "ag_news" else 32
        epochs = 3
        lr = 2e-5
    elif name == "sst2":
        eval_split = "validation"
        eval_rows = load_jsonl(ds_dir / "validation.jsonl")
        get_pair = lambda r: (r["sentence"], None)
        is_reg = False
        num_labels = 2
        max_len = 128
        bs = 32
        epochs = 4
        lr = 2e-5
    elif name == "snli":
        eval_split = "test"
        train_rows = [r for r in train_rows if r["label"] != -1]
        eval_rows = [r for r in load_jsonl(ds_dir / "test.jsonl") if r["label"] != -1]
        get_pair = lambda r: (r["premise"], r["hypothesis"])
        is_reg = False
        num_labels = 3
        max_len = 160
        bs = 64
        epochs = 3
        lr = 2e-5
    elif name == "mrpc":
        eval_split = "test"
        eval_rows = load_jsonl(ds_dir / "test.jsonl")
        get_pair = lambda r: (r["sentence1"], r["sentence2"])
        is_reg = False
        num_labels = 2
        max_len = 256
        bs = 16
        epochs = 5
        lr = 2e-5
    elif name == "stsb":
        eval_split = "validation"
        eval_rows = load_jsonl(ds_dir / "validation.jsonl")
        get_pair = lambda r: (r["sentence1"], r["sentence2"])
        is_reg = True
        num_labels = 1
        max_len = 256
        bs = 16
        epochs = 5
        lr = 2e-5
    else:
        raise ValueError(f"Unknown seq classification dataset: {cat}/{name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels).to(DEVICE)

    def make_ds(rows):
        a = [get_pair(r)[0] for r in rows]
        b = [get_pair(r)[1] for r in rows] if get_pair(rows[0])[1] is not None else None
        y = [float(r["label"]) if is_reg else int(r["label"]) for r in rows]
        return TextClsDataset(a, b, y)

    def collate_fn(batch):
        a = [x["a"] for x in batch]
        if "b" in batch[0]:
            b = [x["b"] for x in batch]
            enc = tokenizer(a, b, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        else:
            enc = tokenizer(a, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([x["label"] for x in batch], dtype=torch.float if is_reg else torch.long)
        return enc

    train_loader = DataLoader(make_ds(train_rows), batch_size=bs, shuffle=True, num_workers=2, collate_fn=collate_fn, pin_memory=True)
    eval_loader = DataLoader(make_ds(eval_rows), batch_size=bs * 2, shuffle=False, num_workers=2, collate_fn=collate_fn, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)

    print(f"=== {cat}/{name} | model={model_name} | train={len(train_rows)} eval({eval_split})={len(eval_rows)} | epochs={epochs} ===", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        print(f"  epoch {ep}/{epochs} | train_loss={total_loss/len(train_loader):.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    # Evaluate
    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for batch in eval_loader:
            labels = batch.pop("labels").numpy()
            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits
            if is_reg:
                preds.extend(logits.squeeze(-1).float().cpu().numpy().tolist())
            else:
                preds.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
            golds.extend(labels.tolist())

    if is_reg:
        p = float(pearsonr(golds, preds)[0])
        s = float(spearmanr(golds, preds)[0])
        metrics = {"pearson": round(p, 5), "spearman": round(s, 5), "avg_corr": round((p + s) / 2, 5)}
    elif name == "mrpc":
        acc = float(accuracy_score(golds, preds))
        f1 = float(f1_score(golds, preds))
        metrics = {"accuracy": round(acc, 5), "f1": round(f1, 5)}
    else:
        acc = float(accuracy_score(golds, preds))
        metrics = {"accuracy": round(acc, 5)}

    save_result(cat, name, {
        "category": cat,
        "dataset": name,
        "model": model_name,
        "eval_split": eval_split,
        "num_train": len(train_rows),
        "num_eval": len(eval_rows),
        "metrics": metrics,
        "elapsed_sec": round(time.time() - t0, 1),
    })


# ---------------------------------------------------------------------------
# 2. Sequence Labeling
# ---------------------------------------------------------------------------
class TokenClsDataset(Dataset):
    def __init__(self, tokens_list, tags_list):
        self.tokens_list = tokens_list
        self.tags_list = tags_list

    def __len__(self):
        return len(self.tokens_list)

    def __getitem__(self, idx):
        return {"tokens": self.tokens_list[idx], "tags": self.tags_list[idx]}


def run_sequence_labeling(name, model_name="microsoft/deberta-v3-base"):
    t0 = time.time()
    set_seed(42)
    cat = "sequence_labeling"
    ds_dir = BENCH_ROOT / cat / name
    meta = json.loads((ds_dir / "metadata.json").read_text(encoding="utf-8"))
    train_rows = load_jsonl(ds_dir / "train.jsonl")
    eval_split = "test"
    eval_rows = load_jsonl(ds_dir / "test.jsonl")

    if name in ("conll2003", "wnut17"):
        tag_col = "ner_tags"
        id2label = {i: lbl for i, lbl in enumerate(meta["label_schemas"]["ner_tags"]["names"])}
        label2id = {lbl: i for i, lbl in id2label.items()}
        extract = lambda rows: ([r["tokens"] for r in rows], [r[tag_col] for r in rows])
        epochs = 5 if name == "conll2003" else 6
    elif name == "ud_ewt_pos":
        tag_col = "upos"
        # Check if tags are strings or ints
        sample_tag = train_rows[0][tag_col][0]
        if isinstance(sample_tag, str):
            all_tags = sorted({t for r in train_rows for t in r[tag_col]})
            label2id = {lbl: i for i, lbl in enumerate(all_tags)}
            id2label = {i: lbl for lbl, i in label2id.items()}
            extract = lambda rows: ([r["tokens"] for r in rows], [[label2id.get(t, 0) for t in r[tag_col]] for r in rows])
        else:
            all_tags = sorted({t for r in train_rows for t in r[tag_col]})
            id2label = {int(t): str(t) for t in all_tags}
            label2id = {str(t): int(t) for t in all_tags}
            extract = lambda rows: ([r["tokens"] for r in rows], [r[tag_col] for r in rows])
        epochs = 5
    else:
        raise ValueError(f"Unknown sequence labeling dataset: {name}")

    # Filter empty sentences if any
    train_toks, train_tags = extract([r for r in train_rows if len(r["tokens"]) > 0])
    eval_toks, eval_tags = extract([r for r in eval_rows if len(r["tokens"]) > 0])

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(id2label), id2label=id2label, label2id=label2id
    ).to(DEVICE)

    max_len = 256
    bs = 32
    lr = 3e-5

    def collate_fn(batch):
        tokens = [x["tokens"] for x in batch]
        tags = [x["tags"] for x in batch]
        enc = tokenizer(tokens, is_split_into_words=True, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        aligned_labels = []
        for i in range(len(batch)):
            word_ids = enc.word_ids(batch_index=i)
            prev_wid = None
            lbl_ids = []
            for wid in word_ids:
                if wid is None or wid == prev_wid:
                    lbl_ids.append(-100)
                else:
                    lbl_ids.append(tags[i][wid])
                prev_wid = wid
            aligned_labels.append(lbl_ids)
        enc["labels"] = torch.tensor(aligned_labels, dtype=torch.long)
        return enc

    train_loader = DataLoader(TokenClsDataset(train_toks, train_tags), batch_size=bs, shuffle=True, num_workers=2, collate_fn=collate_fn, pin_memory=True)
    eval_loader = DataLoader(TokenClsDataset(eval_toks, eval_tags), batch_size=bs * 2, shuffle=False, num_workers=2, collate_fn=collate_fn, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)

    print(f"=== {cat}/{name} | model={model_name} | train={len(train_toks)} eval({eval_split})={len(eval_toks)} | labels={len(id2label)} ===", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        print(f"  epoch {ep}/{epochs} | train_loss={total_loss/len(train_loader):.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    model.eval()
    pred_seqs, gold_seqs = [], []
    correct_toks, total_toks = 0, 0
    with torch.no_grad():
        for batch in eval_loader:
            labels = batch.pop("labels").numpy()
            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = model(**batch).logits.argmax(dim=-1).cpu().numpy()
            for p_row, g_row in zip(preds, labels):
                p_seq, g_seq = [], []
                for p, g in zip(p_row, g_row):
                    if g != -100:
                        p_seq.append(id2label[int(p)])
                        g_seq.append(id2label[int(g)])
                        correct_toks += int(p == g)
                        total_toks += 1
                pred_seqs.append(p_seq)
                gold_seqs.append(g_seq)

    tok_acc = correct_toks / max(total_toks, 1)
    if name in ("conll2003", "wnut17"):
        ent_f1 = float(seqeval_f1(gold_seqs, pred_seqs))
        metrics = {"entity_f1": round(ent_f1, 5), "token_accuracy": round(tok_acc, 5)}
    else:
        metrics = {"token_accuracy": round(tok_acc, 5)}

    save_result(cat, name, {
        "category": cat,
        "dataset": name,
        "model": model_name,
        "eval_split": eval_split,
        "num_train": len(train_toks),
        "num_eval": len(eval_toks),
        "metrics": metrics,
        "elapsed_sec": round(time.time() - t0, 1),
    })


# ---------------------------------------------------------------------------
# 4. Extractive QA (Official SQuAD v1 / v2 EM & F1)
# ---------------------------------------------------------------------------
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_exact(a_gold, a_pred):
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1_qa(a_gold, a_pred):
    gold_toks = normalize_answer(a_gold).split()
    pred_toks = normalize_answer(a_pred).split()
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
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
    return em_total / n, f1_total / n


class SimpleTensorDataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]


def run_extractive_qa(name, model_name="microsoft/deberta-v3-base"):
    t0 = time.time()
    set_seed(42)
    cat = "extractive_qa"
    ds_dir = BENCH_ROOT / cat / name
    train_rows = load_jsonl(ds_dir / "train.jsonl")
    eval_split = "validation"
    eval_rows = load_jsonl(ds_dir / "validation.jsonl")
    has_unanswerable = (name == "squad_v2")

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    max_len = 384
    doc_stride = 128

    print(f"=== {cat}/{name} | tokenizing train={len(train_rows)}, eval={len(eval_rows)} ===", flush=True)

    # Prepare train features in batches
    def build_train_features(rows):
        feats = []
        chunk = 4096
        for start in range(0, len(rows), chunk):
            sub = rows[start:start + chunk]
            qs = [r["question"].strip() for r in sub]
            cs = [r["context"] for r in sub]
            enc = tokenizer(
                qs, cs,
                truncation="only_second",
                max_length=max_len,
                stride=doc_stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding="max_length",
            )
            sample_map = enc.pop("overflow_to_sample_mapping")
            offsets = enc.pop("offset_mapping")
            for i in range(len(enc["input_ids"])):
                input_ids = enc["input_ids"][i]
                cls_index = input_ids.index(tokenizer.cls_token_id)
                seq_ids = enc.sequence_ids(i)
                sample_idx = sample_map[i]
                answers = sub[sample_idx]["answers"]
                if len(answers["answer_start"]) == 0:
                    start_pos, end_pos = cls_index, cls_index
                else:
                    start_char = answers["answer_start"][0]
                    end_char = start_char + len(answers["text"][0])
                    tok_start = 0
                    while tok_start < len(seq_ids) and seq_ids[tok_start] != 1:
                        tok_start += 1
                    tok_end = len(input_ids) - 1
                    while tok_end >= 0 and seq_ids[tok_end] != 1:
                        tok_end -= 1
                    if not (offsets[i][tok_start][0] <= start_char and offsets[i][tok_end][1] >= end_char):
                        start_pos, end_pos = cls_index, cls_index
                    else:
                        while tok_start < len(offsets[i]) and offsets[i][tok_start][0] <= start_char:
                            tok_start += 1
                        start_pos = tok_start - 1
                        while offsets[i][tok_end][1] >= end_char:
                            tok_end -= 1
                        end_pos = tok_end + 1
                item = {
                    "input_ids": input_ids,
                    "attention_mask": enc["attention_mask"][i],
                    "start_positions": start_pos,
                    "end_positions": end_pos,
                }
                if "token_type_ids" in enc:
                    item["token_type_ids"] = enc["token_type_ids"][i]
                feats.append(item)
        return feats

    def build_eval_features(rows):
        feats = []
        meta_feats = []
        chunk = 4096
        for start in range(0, len(rows), chunk):
            sub = rows[start:start + chunk]
            qs = [r["question"].strip() for r in sub]
            cs = [r["context"] for r in sub]
            enc = tokenizer(
                qs, cs,
                truncation="only_second",
                max_length=max_len,
                stride=doc_stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding="max_length",
            )
            sample_map = enc.pop("overflow_to_sample_mapping")
            offsets = enc.pop("offset_mapping")
            for i in range(len(enc["input_ids"])):
                seq_ids = enc.sequence_ids(i)
                ctx_offsets = [o if seq_ids[k] == 1 else None for k, o in enumerate(offsets[i])]
                sample_idx = sample_map[i]
                item = {
                    "input_ids": enc["input_ids"][i],
                    "attention_mask": enc["attention_mask"][i],
                }
                if "token_type_ids" in enc:
                    item["token_type_ids"] = enc["token_type_ids"][i]
                feats.append(item)
                meta_feats.append({
                    "example_id": sub[sample_idx]["id"],
                    "context": sub[sample_idx]["context"],
                    "offsets": ctx_offsets,
                    "cls_index": enc["input_ids"][i].index(tokenizer.cls_token_id),
                })
        return feats, meta_feats

    train_feats = build_train_features(train_rows)
    eval_feats, eval_meta = build_eval_features(eval_rows)

    def collate_dict(batch):
        return {k: torch.tensor([x[k] for x in batch], dtype=torch.long) for k in batch[0]}

    bs = 32
    epochs = 3
    lr = 3e-5
    train_loader = DataLoader(SimpleTensorDataset(train_feats), batch_size=bs, shuffle=True, num_workers=2, collate_fn=collate_dict, pin_memory=True)
    eval_loader = DataLoader(SimpleTensorDataset(eval_feats), batch_size=bs * 2, shuffle=False, num_workers=2, collate_fn=collate_dict, pin_memory=True)

    model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)

    print(f"  train_feats={len(train_feats)} eval_feats={len(eval_feats)} | epochs={epochs}", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        print(f"  epoch {ep}/{epochs} | train_loss={total_loss/len(train_loader):.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    model.eval()
    all_start, all_end = [], []
    with torch.no_grad():
        for batch in eval_loader:
            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
            all_start.append(out.start_logits.float().cpu().numpy())
            all_end.append(out.end_logits.float().cpu().numpy())
    all_start = np.concatenate(all_start, axis=0)
    all_end = np.concatenate(all_end, axis=0)

    # Group features by example_id
    ex_to_feats = collections.defaultdict(list)
    for idx, mf in enumerate(eval_meta):
        ex_to_feats[mf["example_id"]].append(idx)

    preds_dict = {}
    n_best = 20
    max_ans_len = 30
    for row in eval_rows:
        qid = row["id"]
        context = row["context"]
        min_null_score = None
        valid_answers = []
        for f_idx in ex_to_feats[qid]:
            s_log = all_start[f_idx]
            e_log = all_end[f_idx]
            offsets = eval_meta[f_idx]["offsets"]
            cls_i = eval_meta[f_idx]["cls_index"]
            null_score = float(s_log[cls_i] + e_log[cls_i])
            if min_null_score is None or null_score < min_null_score:
                min_null_score = null_score
            start_indices = np.argsort(s_log)[-n_best:][::-1]
            end_indices = np.argsort(e_log)[-n_best:][::-1]
            for si in start_indices:
                if offsets[si] is None:
                    continue
                for ei in end_indices:
                    if ei < si or (ei - si + 1) > max_ans_len or offsets[ei] is None:
                        continue
                    valid_answers.append({
                        "score": float(s_log[si] + e_log[ei]),
                        "text": context[offsets[si][0]:offsets[ei][1]],
                    })
        if valid_answers:
            best = max(valid_answers, key=lambda x: x["score"])
            if has_unanswerable and min_null_score is not None and min_null_score > best["score"]:
                preds_dict[qid] = ""
            else:
                preds_dict[qid] = best["text"]
        else:
            preds_dict[qid] = ""

    em, f1 = evaluate_squad(eval_rows, preds_dict)
    save_result(cat, name, {
        "category": cat,
        "dataset": name,
        "model": model_name,
        "eval_split": eval_split,
        "num_train": len(train_rows),
        "num_eval": len(eval_rows),
        "metrics": {"em": round(em, 5), "f1": round(f1, 5)},
        "elapsed_sec": round(time.time() - t0, 1),
    })


# ---------------------------------------------------------------------------
# 5. Machine Translation (MarianMT Encoder-Decoder)
# ---------------------------------------------------------------------------
class MTDataset(Dataset):
    def __init__(self, srcs, tgts):
        self.srcs = srcs
        self.tgts = tgts

    def __len__(self):
        return len(self.srcs)

    def __getitem__(self, idx):
        return {"src": self.srcs[idx], "tgt": self.tgts[idx]}


def run_machine_translation(name):
    t0 = time.time()
    set_seed(42)
    cat = "machine_translation"
    ds_dir = BENCH_ROOT / cat / name

    if name == "multi30k_en_de":
        model_name = "Helsinki-NLP/opus-mt-en-de"
        train_rows = load_jsonl(ds_dir / "train.jsonl")
        eval_split = "test"
        eval_rows = load_jsonl(ds_dir / "test.jsonl")
        get_pair = lambda r: (r["en"], r["de"])
        epochs = 5
        bs = 64
    elif name == "iwslt2017_en_de":
        model_name = "Helsinki-NLP/opus-mt-en-de"
        train_rows = load_jsonl(ds_dir / "train.jsonl")
        eval_split = "test"
        eval_rows = load_jsonl(ds_dir / "test.jsonl")
        get_pair = lambda r: (r["translation"]["en"], r["translation"]["de"])
        epochs = 3
        bs = 64
    elif name == "opus_books_en_fr":
        model_name = "Helsinki-NLP/opus-mt-en-fr"
        all_rows = load_jsonl(ds_dir / "train.jsonl")
        # Deterministic 90/5/5 split saved for reuse by HL agents
        split_file = ds_dir / "split_indices.json"
        if split_file.exists():
            sp = json.loads(split_file.read_text(encoding="utf-8"))
        else:
            idx = list(range(len(all_rows)))
            rng = random.Random(42)
            rng.shuffle(idx)
            n = len(idx)
            n_tr = int(0.90 * n)
            n_va = int(0.05 * n)
            sp = {"train": idx[:n_tr], "validation": idx[n_tr:n_tr + n_va], "test": idx[n_tr + n_va:]}
            split_file.write_text(json.dumps(sp), encoding="utf-8")
        train_rows = [all_rows[i] for i in sp["train"]]
        eval_split = "test_5pct_seed42"
        eval_rows = [all_rows[i] for i in sp["test"]]
        get_pair = lambda r: (r["translation"]["en"], r["translation"]["fr"])
        epochs = 3
        bs = 64
    else:
        raise ValueError(f"Unknown MT dataset: {name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(DEVICE)
    max_len = 128
    lr = 3e-5

    tr_src = [get_pair(r)[0] for r in train_rows]
    tr_tgt = [get_pair(r)[1] for r in train_rows]
    ev_src = [get_pair(r)[0] for r in eval_rows]
    ev_tgt = [get_pair(r)[1] for r in eval_rows]

    def collate_fn(batch):
        srcs = [x["src"] for x in batch]
        tgts = [x["tgt"] for x in batch]
        enc = tokenizer(srcs, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        labels = tokenizer(text_target=tgts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        enc["labels"] = labels
        return enc

    train_loader = DataLoader(MTDataset(tr_src, tr_tgt), batch_size=bs, shuffle=True, num_workers=2, collate_fn=collate_fn, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)

    print(f"=== {cat}/{name} | model={model_name} | train={len(tr_src)} eval({eval_split})={len(ev_src)} | epochs={epochs} ===", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        print(f"  epoch {ep}/{epochs} | train_loss={total_loss/len(train_loader):.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    # Generate translations with beam search
    model.eval()
    hyps = []
    gen_bs = 64
    with torch.no_grad():
        for i in range(0, len(ev_src), gen_bs):
            sub = ev_src[i:i + gen_bs]
            enc = tokenizer(sub, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_ids = model.generate(**enc, max_new_tokens=128, num_beams=4)
            hyps.extend(tokenizer.batch_decode(gen_ids, skip_special_tokens=True))

    bleu = sacrebleu.corpus_bleu(hyps, [ev_tgt])
    chrf = sacrebleu.corpus_chrf(hyps, [ev_tgt])
    save_result(cat, name, {
        "category": cat,
        "dataset": name,
        "model": model_name,
        "eval_split": eval_split,
        "num_train": len(tr_src),
        "num_eval": len(ev_src),
        "metrics": {"bleu": round(float(bleu.score), 3), "chrf": round(float(chrf.score), 3)},
        "elapsed_sec": round(time.time() - t0, 1),
    })


CATEGORIES = {
    "text_classification": ["ag_news", "imdb", "sst2"],
    "sequence_labeling": ["conll2003", "ud_ewt_pos", "wnut17"],
    "sentence_pair": ["mrpc", "stsb", "snli"],
    "extractive_qa": ["adversarial_qa", "squad_v1", "squad_v2"],
    "machine_translation": ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"],
}


def run_one(cat, name):
    out_path = OUT_DIR / f"{cat}__{name}.json"
    if out_path.exists():
        print(f"[SKIP] {cat}/{name} already exists at {out_path}", flush=True)
        return
    if cat in ("text_classification", "sentence_pair"):
        run_seq_classification(cat, name)
    elif cat == "sequence_labeling":
        run_sequence_labeling(name)
    elif cat == "extractive_qa":
        run_extractive_qa(name)
    elif cat == "machine_translation":
        run_machine_translation(name)
    else:
        raise ValueError(cat)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", choices=list(CATEGORIES.keys()))
    parser.add_argument("--dataset", help="Optional single dataset name within category")
    args = parser.parse_args()

    if args.category:
        names = [args.dataset] if args.dataset else CATEGORIES[args.category]
        for n in names:
            run_one(args.category, n)
    else:
        for cat, names in CATEGORIES.items():
            for n in names:
                run_one(cat, n)


if __name__ == "__main__":
    main()
