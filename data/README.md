# Task C1 Dataset: OPUS-100 English–Urdu Parallel Corpus

- **Dataset Name:** OPUS-100 (`en-ur` configuration)
- **Source:** Hugging Face Datasets (`Helsinki-NLP/opus-100`, config `en-ur`)
- **Official URL:** https://huggingface.co/datasets/Helsinki-NLP/opus-100
- **Pretrained Comparison Model:** `Helsinki-NLP/opus-mt-en-ur` (https://huggingface.co/Helsinki-NLP/opus-mt-en-ur)
- **Citation:** Zhang, B., Williams, P., Titov, I., & Sennrich, R. (2020). *Improving massively multilingual neural machine translation and zero-shot translation*. ACL 2020, 1628–1639.
- **License:** CC0 / OPUS open parallel corpus compilation

## How to Download / Load

`C1_notebook.ipynb` loads the dataset directly via Hugging Face `datasets` (no authentication required):

```python
from datasets import load_dataset
en_ur = load_dataset("Helsinki-NLP/opus-100", "en-ur")
```

## Preprocessing Summary
- Official splits: 753,913 training pairs, 2,000 validation pairs, 2,000 test pairs.
- Cleaning pipeline applied to training pairs (and diagnostics reported per filter): remove empty pairs, deduplicate pairs, remove length ratios $> 3$, remove sentences $> 30$ tokens, and drop targets lacking Urdu Unicode script (`\u0600–\u06FF`).
- Cleaned training subset (50,000 pairs sampled with `seed=42`) tokenized via SentencePiece BPE (8,000 merges) fitted on the training split only.
