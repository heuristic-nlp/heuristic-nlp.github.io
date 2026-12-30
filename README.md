# Heuristic-NLP: Can Agents Solve Natural Language Processing Without Neural Networks?

🌐 **Project Page:** https://heuristic-nlp.github.io/

Inspired by [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/), **Heuristic-NLP** tests how far AI coding agents can go using pure, non-neural code across **15 classic NLP benchmarks** in **5 core task categories**, with **no neural networks, no gradient descent, no pretrained weights, and zero LLM tokens at runtime**.

## Leaderboard (10 Frontier Models, 3-Iteration Blind Clean-Room Runs)

| Rank | Model / Baseline | Iter 1 | Iter 2 | Iter 3 | **Best HL** | **Mean HL / NN** |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| — | **Non-LLM NN Baseline** *(DeBERTa-v3-base / Opus-MT)* | — | — | — | **76.91** | 100.0% |
| 1 | **Opus 5.6 (Medium)** | 52.47 | 60.08 | 61.05 | **61.07** | **76.3%** |
| 2 | **Carbon (Medium)** | 51.11 | 58.23 | 59.37 | **59.55** | **73.6%** |
| 3 | **Sonnet 5.6 (Medium)** | 49.21 | 54.52 | 58.35 | **58.73** | **72.7%** |
| 4 | **GPT 6.3 Astra (Extra High)** | 44.25 | 55.98 | 58.25 | **58.44** | **70.9%** |
| 5 | **GPT 6.2 Astra (Extra High)** | 43.61 | 52.28 | 55.44 | **56.85** | **69.3%** |
| 6 | **GPT 6.1 Sol (Extra High)** | 48.62 | 54.26 | 56.42 | **56.56** | **67.9%** |
| 7 | **Hydrogen (Medium)** | 50.27 | 54.10 | 55.89 | **55.92** | **67.3%** |
| 8 | **Neon (Medium)** | 47.85 | 51.10 | 54.15 | **54.91** | **66.3%** |
| 9 | **Helium (Medium)** | 46.04 | 51.23 | 54.13 | **54.78** | **65.8%** |
| 10 | **Haiku 5.5 (Medium)** | 46.15 | 48.32 | 50.68 | **50.80** | **59.8%** |

### Gemini Models (4 Models)
![Gemini Models on Heuristic-NLP](all_models_hl_vs_nn_table.png)

### Anthropic Models (3 Models)
![Anthropic Models on Heuristic-NLP](anthropic_models_hl_vs_nn_table.png)

### OpenAI GPT Models (3 Models)
![OpenAI GPT Models on Heuristic-NLP](gpt_models_hl_vs_nn_table.png)

## Quick Reproduction
```bash
git clone https://github.com/heuristic-nlp/heuristic-nlp.github.io.git
cd heuristic-nlp.github.io
pip install -r requirements.txt
python download_benchmarks.py   # Downloads all 15 datasets (~570 MB)
python aggregate_results.py     # Recomputes the full leaderboard
```
