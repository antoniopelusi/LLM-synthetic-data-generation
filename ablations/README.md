# Prompt-information ablations

Standalone code for the prompt-side ablations of "Categorical Prior Lock-in:
What Demonstration-Based Prompts Cannot Learn" (Section 3, "Prompt-information
ablations"; Section 6, "Prompt design choices").

Self-contained: the paper's prompt templates, validation rules and generation
parameters are embedded in `prompts_data.py`, and the datasets are downloaded
automatically (Credit and Adult from the Hugging Face Hub, Bank from Kaggle
via kagglehub — needs `KAGGLE_USERNAME`/`KAGGLE_KEY`).

- `run_expA_freq.py` — Experiment A: state empirical value frequencies of the
  high-cardinality features in the prompt
- `run_expB_vocab.py` — Experiment B: list the full vocabularies of the
  features with 20 or more values
- `run_expC_fraudrate.py` — Experiment C: vary the stated fraud rate
  (supports `--top-p`/`--temperature` overrides for the sampling ablation)
- `common.py` — shared infrastructure (dataset download/caching, prompt
  building, batched generation, TVD evaluation, cluster-safe outputs)
- `launch_all.sh` — LSF submission script for the full suite

Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
Run:  `.venv/bin/python run_expA_freq.py --dataset credit --model qwen7b --demos 10 100`
`--dry-run` prints the patched prompt without loading a model;
`--include-base` runs the unmodified prompt as a within-pipeline control.

Outputs land in `outputs/` (one JSON per run), per-run records in
`outputs/results/` (merge with `common.merge_results()`). Datasets are cached
in `data/`. Generation requires a CUDA GPU.
