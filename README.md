# implicit-hate-labels

*Working name. Results go at the top of this README once there are any.*

Three experiments on implicit hate speech:

1. **Predicting disagreement.** Can a classifier predict when human raters will split? Point-mass,
   soft-label, beta-binomial and probit heads on Measuring Hate Speech.
2. **LLM labels in place of human ones.** ModernBERT-large trained on human labels, on an LLM's labels,
   and on LLM labels after relabeling rounds, all scored against human labels on Latent Hatred.
3. **Robustness.** Recall and false-positive changes under misspelling, paraphrase and coded
   substitution.

## Setup

```bash
uv sync                      # add --extra llm for experiment 2
uv run python scripts/check_gpu.py --encoder
uv run pytest
```

On Linux, torch installs from PyTorch's CUDA 13.0 index; elsewhere from PyPI. Experiments use the GPU
when one is available and the CPU otherwise. Set `IHL_DEVICE=cpu` to force the CPU.

## Data rules

- **Latent Hatred** (ElSherief et al., 2021) is distributed by its authors after a survey:
  https://github.com/SALT-NLP/implicit-hate. This repository does not redistribute it. Request access,
  then set `LATENT_HATRED_DIR` in `.env`.
- **Measuring Hate Speech** (Kennedy et al., 2020; CC-BY-4.0) downloads from Hugging Face.
- No post text, and no generated or perturbed text, is committed: not in results, logs or test fixtures.
  Results are aggregates.

## License

MIT
