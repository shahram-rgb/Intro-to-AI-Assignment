# Task C2 Dataset: XSum (Extreme Summarisation)

- **Dataset Name:** XSum (BBC News Single-Sentence Abstractive Summarisation)
- **Source:** Hugging Face Datasets (`EdinburghNLP/xsum`)
- **Official URL:** https://huggingface.co/datasets/EdinburghNLP/xsum
- **Citation:** Narayan, S., Cohen, S. B., & Lapata, M. (2018). *Don't give me the details, just the summary! Topic-aware convolutional neural networks for extreme summarization*. EMNLP 2018, 1797–1807.
- **License:** MIT / Research use (BBC news articles)

## How to Download / Load

`C2_notebook.ipynb` loads the official train/validation/test splits via Hugging Face `datasets` and draws deterministic subsets (`20,000` train / `1,000` validation / `1,000` test, `seed=42`):

```python
from datasets import load_dataset
xsum = load_dataset("EdinburghNLP/xsum")
```

## Preprocessing Summary
- Articles truncated to 400 tokens and summaries to 40 tokens for Model 1 (BiGRU + Attention) and `t5-small` fine-tuning.
- Hardware note: Fine-tuning `t5-small` for 2–3 epochs on 20,000 articles of length 400 requires a CUDA GPU (e.g., Google Colab / Kaggle T4 GPU; benchmarked at ~12.3 hours/epoch on local 4-core CPU).
