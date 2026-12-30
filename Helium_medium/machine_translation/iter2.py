import os
import re
import subprocess
import sys
import tempfile
import time
import sacrebleu
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from common import BENCHMARK_ROOT, WORK_ROOT, load_json, load_jsonl, save_result

TOK_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SMT_BIN = WORK_ROOT / "machine_translation" / "smt_engine"


def tok(s):
    return " ".join(TOK_RE.findall(s))


def detok(line):
    toks = line.strip().split()
    if not toks:
        return ""
    out = toks[0]
    for t in toks[1:]:
        if t in {".", ",", "!", "?", ";", ":", ")", "]", "}", "%"}:
            out += t
        elif out.endswith(("(", "[", "{")):
            out += t
        else:
            out += " " + t
    return out


def load_mt(ds_name):
    ds_dir = BENCHMARK_ROOT / "machine_translation" / ds_name
    if ds_name == "multi30k_en_de":
        tr = load_jsonl(ds_dir / "train.jsonl")
        ev = load_jsonl(ds_dir / "test.jsonl")
        return [(r["en"], r["de"]) for r in tr], [(r["en"], r["de"]) for r in ev], "test"
    elif ds_name == "iwslt2017_en_de":
        tr = load_jsonl(ds_dir / "train.jsonl")
        ev = load_jsonl(ds_dir / "test.jsonl")
        return [(r["translation"]["en"], r["translation"]["de"]) for r in tr], [(r["translation"]["en"], r["translation"]["de"]) for r in ev], "test"
    elif ds_name == "opus_books_en_fr":
        rows = load_jsonl(ds_dir / "train.jsonl")
        idx = load_json(ds_dir / "split_indices.json")
        tr = [(rows[i]["translation"]["en"], rows[i]["translation"]["fr"]) for i in idx["train"]]
        ev = [(rows[i]["translation"]["en"], rows[i]["translation"]["fr"]) for i in idx["test"]]
        return tr, ev, "test"
    raise ValueError(ds_name)


def main():
    for ds_name in ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"]:
        t0 = time.time()
        tr, ev, eval_split = load_mt(ds_name)

        with tempfile.TemporaryDirectory(prefix=f"smt2_{ds_name}_") as td:
            tr_s = os.path.join(td, "train.src")
            tr_t = os.path.join(td, "train.tgt")
            ev_s = os.path.join(td, "eval.src")
            out_h = os.path.join(td, "eval.hyp")

            with open(tr_s, "w", encoding="utf-8") as fs, open(tr_t, "w", encoding="utf-8") as ft:
                for s, t in tr:
                    st = tok(s)
                    tt = tok(t)
                    if st and tt:
                        fs.write(st + "\n")
                        ft.write(tt + "\n")
            with open(ev_s, "w", encoding="utf-8") as fs:
                for s, _ in ev:
                    fs.write(tok(s) + "\n")

            min_cnt = 1 if ds_name == "multi30k_en_de" else 2
            cmd = [
                str(SMT_BIN),
                "--train_src", tr_s,
                "--train_tgt", tr_t,
                "--eval_src", ev_s,
                "--out_hyp", out_h,
                "--ibm1_iters", "4",
                "--ibm2_iters", "4",
                "--max_phrase_len", "5",
                "--lm_order", "4",
                "--beam_size", "16",
                "--dist_limit", "4",
                "--max_cands", "12",
                "--min_count", str(min_cnt),
                "--w_lm", "0.55",
                "--w_pf", "0.40",
                "--w_pb", "0.25",
                "--w_lf", "0.20",
                "--w_lb", "0.15",
                "--w_wp", "-0.15",
                "--w_pp", "0.0",
                "--w_dist", "-0.10",
            ]
            subprocess.run(cmd, check=True)

            with open(out_h, "r", encoding="utf-8") as f:
                hyps = [detok(line) for line in f]
            refs = [ref for _, ref in ev]

        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
        save_result(
            iteration=2,
            category="machine_translation",
            dataset=ds_name,
            method="C++ PBSMT: fast_align EM + gdfa + phrase(len5) + 4-gram KN-LM + beam decoder",
            eval_split=eval_split,
            num_train=len(tr),
            num_eval=len(ev),
            metrics={"bleu": bleu, "chrf": chrf},
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
