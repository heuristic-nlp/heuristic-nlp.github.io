#!/bin/bash
set -e
ROOT=/path/to/heuristic-nlp/Helium_medium
PY=python3
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export OMP_NUM_THREADS=4
OUT="$ROOT/results/iter3/extractive_qa__adversarial_qa.json"
if [ -f "$OUT" ]; then
  echo "SKIP: $OUT already exists"
  exit 0
fi
$PY -c "
import sys
sys.path.insert(0, \"$ROOT/extractive_qa\")
import iter3
orig = iter3.main
def run_only(ds_target):
    import time, numpy as np
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from common import BENCHMARK_ROOT, load_jsonl, save_result
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / \"extractive_qa\" / ds_target
    tr = load_jsonl(ds_dir / \"train.jsonl\")
    ev = load_jsonl(ds_dir / \"validation.jsonl\")
    idf = iter3.fit_idf(tr)
    X_sp, y_sp, _, _ = iter3.build_training_data(tr, idf, max_q=14000)
    sc_sp = StandardScaler()
    reg_ridge = Ridge(alpha=15.0, solver=\"lsqr\").fit(sc_sp.fit_transform(X_sp), y_sp)
    reg_et = ExtraTreesRegressor(n_estimators=80, max_depth=18, min_samples_leaf=8, random_state=42, n_jobs=4).fit(X_sp, y_sp)
    preds = []
    for r in ev:
        cands, _, _, _, _ = iter3.generate_candidates(r[\"context\"], r[\"question\"], idf, top_k_sents=3, max_cands=28)
        F = np.asarray([c[1] for c in cands], dtype=np.float32)
        scores = 0.35 * reg_ridge.predict(sc_sp.transform(F)) + 0.65 * reg_et.predict(F)
        preds.append(cands[int(np.argmax(scores))][0])
    f1, em = iter3.eval_qa(ev, preds)
    save_result(3, \"extractive_qa\", ds_target, \"BM25 top-3 + rich span gen(32f) + Ridge(lsqr)+ExtraTrees reranker\", \"validation\", len(tr), len(ev), {\"f1\": f1, \"em\": em}, time.time() - t0)
run_only(\"adversarial_qa\")
"
