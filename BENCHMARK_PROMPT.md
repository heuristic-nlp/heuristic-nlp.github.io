# NLP Heuristic Learning Benchmark — Evaluation Prompt

You are participating in an **NLP Heuristic Learning Benchmark** (inspired by *"Beating Neural Nets with Code"*). Your goal is to write **pure, non-neural code** from scratch to solve **15 classic NLP benchmarks** across **5 task categories**, improving your solutions over **3 explicit iterations (`iter1`, `iter2`, `iter3`)**.

---

## 1. Strict Isolation & Anti-Contamination Rules (MANDATORY)

To guarantee a completely fair, uncontaminated comparison across different AI models, you **MUST** obey the following sandbox rules:

1. **Allowed Read Paths ONLY**:
   - You may **ONLY** read data inside `/path/to/heuristic-nlp/benchmark/`.
   - You may read and write inside your own dedicated workspace folder: `/path/to/heuristic-nlp/<YOUR_MODEL_DIR>/` (replace `<YOUR_MODEL_DIR>` with the folder name assigned to you, e.g., `Claude_Opus`, `GPT5`, etc.).
2. **Strictly Forbidden Paths**:
   - **DO NOT** list, read, inspect, grep, or reference any other folder or file under `/path/to/heuristic-nlp/` — including `baselines/`, `Neon_medium/`, any other model's directory, any `.tex` / `.pdf` / `.png` / `.json` result tables, or any other agent's scripts/logs.
   - Treat this task as a blind, clean-room benchmark run.

---

## 2. Hard Algorithmic Constraints (No Neural Networks)

Every solution you write (`iter1`, `iter2`, `iter3`) must strictly satisfy:
- **NO Neural Networks**: Do not use PyTorch/TensorFlow/JAX neural layers, MLPs, CNNs, RNNs, Transformers, attention layers, or neural embeddings.
- **NO Gradient Descent / Backpropagation**: Do not use SGD, Adam, L-BFGS on neural weights, or iterative gradient-based optimization for training. (Closed-form linear algebra / linear least squares, exact probabilistic counting / EM, combinatorial search, dynamic programming, Viterbi, decision/rule systems, n-gram/compression models, string/graph algorithms, etc. are allowed.)
- **NO Pretrained Weights or External Knowledge**: Do not load pretrained models, pretrained word embeddings (Word2Vec/GloVe/FastText), pretrained taggers/parsers (spaCy/Stanza/NLTK pretrained models), or external hand-built lexicons (e.g., WordNet, external sentiment dictionaries). Everything must be learned or computed strictly from each dataset's own training split.
- **ZERO LLM Tokens at Runtime**: Your submitted programs must run standalone on CPU (pure Python / NumPy / SciPy / scikit-learn non-neural utilities / C++).

---

## 3. Strict Data & Evaluation Hygiene (Zero Leakage)

- **Train-only fitting**: All vocabularies, IDF/TF-IDF statistics, gazetteers, alignments, phrase tables, language models, feature scalers, and model parameters **MUST** be fitted exclusively on `train.jsonl` (or the designated training indices for `opus_books_en_fr`).
- **No eval-set peeking or tuning**: Never inspect individual evaluation examples to craft rules, and never tune hyperparameters or decision thresholds on the evaluation split. If you tune hyperparameters, regularization strengths, or thresholds (e.g., null-answer threshold for SQuAD v2, decoding weights for MT, transition weights for sequence labeling), you **MUST** carve an internal validation split strictly from `train.jsonl`, select parameters there, and only evaluate on the held-out evaluation split once per iteration.

---

## 4. The 15 Benchmarks, Splits, and Exact Metrics

All datasets are stored as UTF-8 JSONL files with `metadata.json` under `/path/to/heuristic-nlp/benchmark/<category>/<dataset>/`.

| # | Category (`<category>`) | Dataset (`<dataset>`) | Train Split | Official Eval Split | Primary Metric (Scale) | Exact Evaluation Rule |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `text_classification` | `ag_news` | `train.jsonl` (120,000) | `test.jsonl` (7,600) | `accuracy` (0–100) | `sklearn.metrics.accuracy_score` on `label` (`text` field) |
| 2 | `text_classification` | `imdb` | `train.jsonl` (25,000) | `test.jsonl` (25,000) | `accuracy` (0–100) | `sklearn.metrics.accuracy_score` on `label` (`text` field) |
| 3 | `text_classification` | `sst2` | `train.jsonl` (67,349) | `validation.jsonl` (872) | `accuracy` (0–100) | `sklearn.metrics.accuracy_score` on `label` (`sentence` field; `test.jsonl` is unlabeled) |
| 4 | `sequence_labeling` | `conll2003` | `train.jsonl` (14,041) | `test.jsonl` (3,453) | `entity_f1` (0–100) | `seqeval.metrics.f1_score` on BIO string tags mapped from `ner_tags` via `metadata.json` (also log `token_accuracy`) |
| 5 | `sequence_labeling` | `ud_ewt_pos` | `train.jsonl` (12,544) | `test.jsonl` (2,077) | `token_accuracy` (0–100) | Token-level accuracy on `upos` (filter empty token sequences if any) |
| 6 | `sequence_labeling` | `wnut17` | `train.jsonl` (3,394) | `test.jsonl` (1,287) | `entity_f1` (0–100) | `seqeval.metrics.f1_score` on BIO string tags mapped from `ner_tags` via `metadata.json` (also log `token_accuracy`) |
| 7 | `sentence_pair` | `snli` | `train.jsonl` (`label != -1`) | `test.jsonl` (`label != -1`, 9,824) | `accuracy` (0–100) | Filter out rows with `label == -1` in both train & test; `accuracy_score` on (`premise`, `hypothesis`) |
| 8 | `sentence_pair` | `mrpc` | `train.jsonl` (3,668) | `test.jsonl` (1,725) | `accuracy` (0–100) | `accuracy_score` (also log binary `f1`) on (`sentence1`, `sentence2`) |
| 9 | `sentence_pair` | `stsb` | `train.jsonl` (5,749) | `validation.jsonl` (1,500) | `avg_corr` (0–100) | Mean of `scipy.stats.pearsonr` and `spearmanr` on continuous `label` in `[0, 5]` (`test.jsonl` is unlabeled) |
| 10 | `extractive_qa` | `squad_v1` | `train.jsonl` (87,599) | `validation.jsonl` (10,570) | `f1` (0–100) | Official SQuAD normalization (lowercase, strip punctuation, remove articles `a/an/the`, fix whitespace); max F1 & EM over gold `answers["text"]` |
| 11 | `extractive_qa` | `squad_v2` | `train.jsonl` (130,319) | `validation.jsonl` (11,873) | `f1` (0–100) | Official SQuAD v2 F1 & EM; unanswerable questions have empty `answers["text"]` (gold = `""`) |
| 12 | `extractive_qa` | `adversarial_qa` | `train.jsonl` (30,000) | `validation.jsonl` (3,000) | `f1` (0–100) | Official SQuAD F1 & EM (`test.jsonl` has empty answers) |
| 13 | `machine_translation` | `multi30k_en_de` | `train.jsonl` (29,000) | `test.jsonl` (1,000) | `bleu` (0–100) | `sacrebleu.corpus_bleu(hyps, [refs]).score` (case-sensitive, default tokenizer; fields `en` -> `de`; also log `chrf`) |
| 14 | `machine_translation` | `iwslt2017_en_de` | `train.jsonl` (205,977) | `test.jsonl` (8,079) | `bleu` (0–100) | `sacrebleu.corpus_bleu(hyps, [refs]).score` (`translation["en"]` -> `translation["de"]`; also log `chrf`) |
| 15 | `machine_translation` | `opus_books_en_fr` | `train.jsonl` indexed by `split_indices.json["train"]` | `train.jsonl` indexed by `split_indices.json["test"]` (6,355) | `bleu` (0–100) | **MUST** use `benchmark/machine_translation/opus_books_en_fr/split_indices.json` (`train` vs `test`, 90%/5%/5% seed=42); `sacrebleu.corpus_bleu` (`translation["en"]` -> `translation["fr"]`) |

> **Python Environment**: `python3` with `PYTHONPATH=/path/to/heuristic-nlp/.pydeps` already has `numpy`, `scipy`, `scikit-learn`, `seqeval`, and `sacrebleu` installed.

---

## 5. Required 3-Iteration Protocol & Deliverables

Create your workspace at `/path/to/heuristic-nlp/<YOUR_MODEL_DIR>/` with the following exact structure:

```text
<YOUR_MODEL_DIR>/
├── text_classification/   (iter1.py, iter2.py, iter3.py)
├── sequence_labeling/     (iter1.py, iter2.py, iter3.py)
├── sentence_pair/         (iter1.py, iter2.py, iter3.py)
├── extractive_qa/         (iter1.py, iter2.py, iter3.py)
├── machine_translation/   (iter1.py, iter2.py, iter3.py)
└── results/
    ├── iter1/<category>__<dataset>.json   (15 files)
    ├── iter2/<category>__<dataset>.json   (15 files)
    ├── iter3/<category>__<dataset>.json   (15 files)
    └── summary.json
```

### Iteration Workflow
1. **Iteration 1 (`iter1.py`)**: Build a clean, working non-neural baseline for each of the 5 categories and run all 15 datasets.
2. **Iteration 2 (`iter2.py`)**: Diagnose bottlenecks from Iteration 1 (strictly from aggregate scores and training-set error analysis — never peeking at eval samples) and design a meaningfully stronger non-neural algorithm for each category. Run all 15 datasets.
3. **Iteration 3 (`iter3.py`)**: Perform a second round of algorithmic refinement (with internal-dev validation carved from `train.jsonl` for any hyperparameters/thresholds) and run all 15 datasets.

### Required Result JSON Schema
Each `results/iter{k}/<category>__<dataset>.json` must contain:
```json
{
  "iteration": 1,
  "category": "text_classification",
  "dataset": "ag_news",
  "method": "Short description of your non-neural algorithm",
  "eval_split": "test",
  "num_train": 120000,
  "num_eval": 7600,
  "metrics": { "accuracy": 0.00000 },
  "elapsed_sec": 12.3
}
```
After completing all 3 iterations (45 total runs), generate `results/summary.json` and report a single final Markdown table showing **Iter 1**, **Iter 2**, **Iter 3**, **Best HL**, and the **15-benchmark Macro Average** for every column (all metrics scaled to 0–100).
