This workspace is a clean-room run for gpt_61_sol_extra_high.
Only BENCHMARK_PROMPT.md, benchmark datasets, and this model workspace are inspected remotely.
The index-0 OPUS schema example was confirmed to belong to split_indices.train.
No official evaluation examples or predictions are displayed or used for rule construction.
Official evaluation data is loaded only after fitting and all internal parameter selection.
Each successful dataset/iteration writes one result and refuses to overwrite it.
All fitted vocabularies, frequencies, priors, model parameters and retrieval stores use only that dataset's designated training rows.
All algorithms use counts, dynamic programming, trees, or linear system solvers. No neural models, external corpora, pretrained weights, gradient descent, or runtime LLM calls are used.
Each iteration's scripts are frozen and hashed before its official run.
Internal holdouts use a fixed seed of 42 and are drawn only from training rows.
