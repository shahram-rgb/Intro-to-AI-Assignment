# Task A3 Dataset: Dry Bean Dataset

- **Dataset Name:** Dry Bean Dataset
- **Source:** UCI Machine Learning Repository (ID: 602)
- **Official URL:** https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
- **Citation:** Koklu, M., & Ozkan, I. A. (2020). *Multiclass classification of dry beans using computer vision and machine learning techniques*. Computers and Electronics in Agriculture, 174, 105507. UCI Machine Learning Repository, https://doi.org/10.24432/C50S4B
- **License:** CC BY 4.0 (UCI ML Repository)

## How to Download / Load

`A3_notebook.ipynb` fetches the dataset automatically via `ucimlrepo` (no authentication needed) and caches it in `data/dry_bean.csv` (excluded from Git):

```python
from ucimlrepo import fetch_ucirepo
dry_bean = fetch_ucirepo(id=602)
X = dry_bean.data.features
y = dry_bean.data.targets
```

## Preprocessing Summary
- 13,611 dry bean grain instances across 7 varieties (`Barbunya`, `Bombay`, `Cali`, `Dermason`, `Horoz`, `Seker`, `Sira`), described by 16 numeric shape/morphological features (12 dimensional + 4 shape factors).
- Stratified 70/15/15 train/validation/test split (`random_state=42`).
- `StandardScaler` and `PCA` are fitted exclusively on the training split to prevent data leakage.
