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


def detok(line, ds_name):
    toks = line.strip().split()
    if not toks:
        return ""
    out = toks[0]
    for t in toks[1:]:
        if t in {".", ",", "!", "?", ";", ":", ")", "]", "}", "%"}:
            out += t
        elif out.endswith(("(", "[", "{")):
            out += t
        elif (t == "'" or out.endswith("'")) and ds_name == "opus_books_en_fr":
            out += t
        elif t == "-" or out.endswith("-"):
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
        dev_n = 250 if ds_name == "multi30k_en_de" else 200
        tr_fit = tr[:-dev_n]
        tr_dev = tr[-dev_n:]

        with tempfile.TemporaryDirectory(prefix=f"smt3_{ds_name}_") as td:
            tr_s = os.path.join(td, "train.src")
            tr_t = os.path.join(td, "train.tgt")
            dv_s = os.path.join(td, "dev.src")
            dv_t = os.path.join(td, "dev.tgt")
            ev_s = os.path.join(td, "eval.src")
            out_h = os.path.join(td, "eval.hyp")

            with open(tr_s, "w", encoding="utf-8") as fs, open(tr_t, "w", encoding="utf-8") as ft:
                for s, t in tr_fit:
                    st, tt = tok(s), tok(t)
                    if st and tt:
                        fs.write(st + "\n")
                        ft.write(tt + "\n")
            with open(dv_s, "w", encoding="utf-8") as fs, open(dv_t, "w", encoding="utf-8") as ft:
                for s, t in tr_dev:
                    st, tt = tok(s), tok(t)
                    if st and tt:
                        fs.write(st + "\n")
                        ft.write(tt + "\n")
            with open(ev_s, "w", encoding="utf-8") as fs:
                for s, _ in ev:
                    fs.write(tok(s) + "\n")

            if ds_name == "multi30k_en_de":
                min_cnt, max_pl, lm_ord, ibm1, ibm2, beam, dl, mc, trnd = 1, 6, 4, 5, 5, 24, 5, 18, 2
            else:
                min_cnt, max_pl, lm_ord, ibm1, ibm2, beam, dl, mc, trnd = 2, 5, 5, 4, 4, 18, 4, 14, 1

            cmd = [
                str(SMT_BIN),
                "--train_src", tr_s, "--train_tgt", tr_t,
                "--dev_src", dv_s, "--dev_tgt", dv_t,
                "--eval_src", ev_s, "--out_hyp", out_h,
                "--ibm1_iters", str(ibm1), "--ibm2_iters", str(ibm2),
                "--max_phrase_len", str(max_pl), "--lm_order", str(lm_ord),
                "--beam_size", str(beam), "--dist_limit", str(dl),
                "--max_cands", str(mc), "--min_count", str(min_cnt),
                "--tune_rounds", str(trnd),
                "--w_lm", "0.55", "--w_pf", "0.40", "--w_pb", "0.25",
                "--w_lf", "0.20", "--w_lb", "0.15", "--w_wp", "-0.15",
                "--w_pp", "0.0", "--w_dist", "-0.10",
            ]
            subprocess.run(cmd, check=True)
            with open(out_h, "r", encoding="utf-8") as f:
                hyps = [detok(line, ds_name) for line in f]
            refs = [ref for _, ref in ev]

        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
        save_result(
            iteration=3,
            category="machine_translation",
            dataset=ds_name,
            method=f"C++ PBSMT: fast_align({ibm1}+{ibm2}) + phrase(len{max_pl}) + {lm_ord}-gram KN-LM + dev BLEU coord-ascent tuned beam({beam})",
            eval_split=eval_split,
            num_train=len(tr),
            num_eval=len(ev),
            metrics={"bleu": bleu, "chrf": chrf},
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
