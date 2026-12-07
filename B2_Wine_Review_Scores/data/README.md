# Task B2 Dataset: Wine Reviews (WineEnthusiast)

- **Dataset Name:** Wine Reviews (`winemag-data-130k-v2.csv`)
- **Source:** Kaggle (`zynicide/wine-reviews`)
- **Official URL:** https://www.kaggle.com/datasets/zynicide/wine-reviews
- **Citation:** Thoutt, Z. (2017). *Wine Reviews (WineEnthusiast)* [Dataset]. Kaggle. https://www.kaggle.com/datasets/zynicide/wine-reviews
- **License:** CC BY-NC-SA 4.0

## How to Download / Load

`B2_notebook.ipynb` loads `winemag-data-130k-v2.csv` automatically via `kagglehub.dataset_download("zynicide/wine-reviews")` (or from `data/winemag-data-130k-v2.csv`). Or via Kaggle CLI:

```bash
kaggle datasets download -d zynicide/wine-reviews --unzip -p data/
```

## Preprocessing Summary
- Exact duplicate reviews (matching `description`, `title`, `winery`, `variety`, `points`, `price` / full review duplicates) are removed **before** splitting to eliminate train-test leakage.
- Split 80/10/10 train/validation/test (`random_state=42`) after deduplication.
- Structured metadata: `log(price)` with median imputation + missingness indicator, top-$N$ One-Hot Encoding (rare categories grouped as `"Other"`) for `country`, `province`, `variety`, `winery`, and `taster_name`.
- Text: TF-IDF unigrams/bigrams on `description`.
- All transformations live inside `ColumnTransformer` + `Pipeline` fitted strictly on the training split.
