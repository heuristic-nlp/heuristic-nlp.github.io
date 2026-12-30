# gpt_61_sol_extra_high clean-room NLP heuristic benchmark

The category folders contain the required iter1.py, iter2.py and iter3.py entry points. Each takes one dataset name as its argument. Common data loading applies the mandated OPUS split indices and SNLI label filtering. Evaluation records and the three-iteration summary are in results.

Runtime: python3

Set PYTHONPATH=/path/to/heuristic-nlp/.pydeps, then run run_iteration.py 1, run_iteration.py 2, and run_iteration.py 3 in order on an allocated CPU node. Run finalize.py after all 45 results exist. Completed official result files are never overwritten by the runner. To reproduce a run, use a fresh isolated copy of this model workspace and adjust common.OWN through its script location.

All vocabulary fitting uses the designated training data. Internal validation uses training rows and is documented in the corresponding result JSON. The final iteration uses stronger internal isolation for sentence fragments, entity names and duplicate translation sources.

Training uses non-neural counts, tree partitions, dynamic programming, expectation maximization and linear algebra. LSQR solves penalized linear least-squares systems through Golub-Kahan bidiagonalization. Kernel ridge uses a Cholesky linear solve. Neither method uses gradient-descent training. No pretrained model or external lexicon is loaded.

All official evaluations are performed after parameter selection. The logs expose aggregate scores only. The source manifests in audit record each iteration before execution, and finalize.py verifies the frozen entry points against those hashes.
